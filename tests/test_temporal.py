import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from worldmind.temporal import TemporalDynamics, sequence_windows, fit, compare, holdout
from worldmind.model import Dynamics, load_model, train
from worldmind.planning import CEM
from worldmind.run import run_episode
from worldmind.vision import RGBD_SOURCE
from worldmind.continual import digest


def dataset():
    n=6; length=8; s=np.zeros((n*length,29),np.float32)
    s[:,13]=1; s[:,2]=.16; s[:,26:28]=[.08,1.]; s[:,23:26]=[.15,0,.025]
    steps=np.tile(np.arange(length),n); s[:,10]=steps*.005; s[:,12]=.025
    ns=s.copy(); ns[:,10]+=.005
    a=np.zeros((len(s),4),np.float32)
    return dict(s=s,a=a,ns=ns,unsafe=np.zeros(len(s),bool),episode=np.repeat(np.arange(n),length),step=steps,observation=np.array(RGBD_SOURCE))


def write_base(p):
    m=Dynamics(8,2,RGBD_SOURCE)
    torch.save(dict(version=3,hidden=8,members=2,observation=RGBD_SOURCE,weights=m.state_dict()),p)
    return m


class TemporalTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1); torch.manual_seed(17)
        self.m=TemporalDynamics(8,2,recurrent=8)
        self.d=dataset(); self.s=self.d['s'][:1]; self.a=self.d['a'][:1]

    def test_prefix_and_rollout_boundaries(self):
        d=self.d; d['step'][4:8]=np.arange(4)
        w,p=sequence_windows(d,[0,1],3,4)
        for ix,history in zip(w,p):
            valid=history[history>=0]; self.assertTrue(np.all(valid<ix[0])); self.assertTrue(np.all(d['episode'][valid]==d['episode'][ix[0]]))
            if len(valid): self.assertEqual(d['step'][valid[-1]]+1,d['step'][ix[0]])
            self.assertTrue(np.all(np.diff(d['step'][ix])==1))
        self.assertFalse(np.any(p[w[:,0]==4]>=0))
        self.assertFalse(np.any(p[w[:,0]==8]>=0))

    def test_discontinuity_with_contiguous_step(self):
        d=self.d; d['s'][4,10]+=1
        w,p=sequence_windows(d,[0],2,3)
        self.assertFalse(np.any(w[:,0]==3)); self.assertFalse(np.any(p[w[:,0]==4]>=0))

    def test_zero_residual_matches_base(self):
        base=Dynamics(8,2,RGBD_SOURCE); self.m.load_state_dict(base.state_dict(),strict=False)
        _,_,_,h=self.m.predict_context(self.s,self.a)
        for x,y in zip(base.predict(self.s,self.a),self.m.predict_context(self.s,self.a,h)[:3]): np.testing.assert_allclose(x,y,atol=1e-6)

    def test_context_changes_predictions_and_isolation(self):
        for head in self.m.heads: torch.nn.init.constant_(head.weight,.03)
        _,_,_,h=self.m.predict_context(self.s,self.a); saved=h.clone()
        s=np.repeat(self.s,2,0); a=np.repeat(self.a,2,0); a[1,0]=1
        x,_,_,new=self.m.predict_context(s,a,h)
        self.assertTrue(torch.equal(h,saved)); self.assertFalse(torch.equal(new[:,0],new[:,1]))
        np.testing.assert_allclose(x[0],self.m.predict_context(self.s,self.a,h)[0][0],atol=1e-6)
        self.assertFalse(np.allclose(x[0],self.m.predict(self.s,self.a)[0][0]))
        action=CEM(self.m,2,8,2).plan(self.s[0],'approach',h)
        self.assertTrue(np.isfinite(action).all() and (abs(action)<=1).all()); self.assertTrue(torch.equal(h,saved))

    def test_fit_roundtrip_and_frozen_base(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); base=write_base(p/'base.pt'); np.savez(p/'data.npz',**self.d); (p/'split.json').write_text(json.dumps({'split_episodes':[[0,1,2,3],[4],[5]]}))
            args=dict(base=p/'base.pt',data=p/'data.npz',split=p/'split.json',out=p/'candidate.pt',report=p/'report.json',epochs=1,horizon=2,recurrent=8)
            r=fit(**args); m=load_model(p/'candidate.pt'); self.assertIsInstance(m,TemporalDynamics); self.assertFalse(r['deployment_authorized'])
            for k,v in base.state_dict().items(): self.assertTrue(torch.equal(v,m.state_dict()[k]))
            self.assertTrue(np.isfinite(m.predict(self.s,self.a)[0]).all())
            with self.assertRaises(ValueError): fit(**args)
            with self.assertRaises(ValueError): compare(p/'base.pt',p/'base.pt',p/'report.json',p/'physical.json')
            d={**self.d,'role':np.array('holdout'),'seeds':np.array([210000]),'base_sha256':np.array(digest(p/'base.pt'))}
            np.savez(p/'holdout.npz',**d)
            result=holdout(p/'base.pt',p/'candidate.pt',p/'report.json',p/'holdout.npz',p/'holdout.json')
            self.assertFalse(result['deployment_authorized']); self.assertEqual(result['seeds'],[210000])

    def test_real_attempt_context_reset_mock(self):
        # Synthetic environment checks orchestration, not physics performance.
        class Env:
            task='push'; domain='random'; max_steps=3; mass=.08; friction=1.
            def observe(self): return self.s.copy()
            def step(self,a):
                self.s[10]+=.005
                return self.s.copy(),False,dict(unsafe=False,success=False,failure=False,timeout=False,distance=.1)
        class Spy:
            observation='state'
            def __init__(self): self.real=[]
            def predict_context(self,s,a,context=None):
                self.real.append(context); return s.copy(),np.zeros(len(s)),np.zeros(len(s)),1 if context is None else context+1
        e=Env(); e.s=self.s[0].copy(); m=Spy()
        for _ in range(2): run_episode(e,42,'scripted',m)
        self.assertEqual(m.real,[None,1,2,None,1,2])

    def test_legacy_evolution_warm_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); base=write_base(p/'base.pt'); np.savez(p/'data.npz',**self.d)
            r=train(p/'data.npz',p/'out.pt',epochs=1,horizon=2,warm_start=p/'base.pt',learning_rate=.0005,episode_splits=([0,1,2,3],[4],[5]))
            m=load_model(p/'out.pt'); self.assertEqual(r['split_episodes'],[[0,1,2,3],[4],[5]])
            self.assertTrue(torch.equal(m.scale,base.scale))
