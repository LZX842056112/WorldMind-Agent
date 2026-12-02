import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import torch
from worldmind import continual as c
from worldmind.data import windows
from worldmind.model import Dynamics, load_model
from worldmind.vision import RGBD_SOURCE


def dataset(n=6):
    s=np.zeros((n*5,29),np.float32); s[:,13]=1
    a=np.zeros((n*5,4),np.float32); ns=s.copy(); ns[:,10]=.01
    return dict(s=s,a=a,ns=ns,unsafe=np.zeros(n*5,bool),episode=np.repeat(np.arange(n),5),step=np.tile(np.arange(5),n),observation=np.array(RGBD_SOURCE))


def checkpoint(p):
    m=Dynamics(8,2,RGBD_SOURCE)
    torch.save(dict(version=3,hidden=8,members=2,observation=RGBD_SOURCE,weights=m.state_dict()),p)


class ContinualTests(unittest.TestCase):
    def test_drop_lost_observation(self):
        t=dict(s=[0]*29,a=[0]*4,ns=[0]*29,info={'unsafe':False})
        self.assertEqual(len(c.extract_trace({'trace':[t,{**t,'info':{'vision_lost':True}},t]},4)),1)
    def test_merge_disjoint_episodes(self):
        d=dataset(); a=c.subset(d,[0,1]); b=c.subset(d,[0,1]); m=c.merge(a,b)
        self.assertEqual(len(np.unique(m['episode'])),4)
        self.assertEqual(len(windows(m,np.unique(m['episode']),4)),8)
    def test_priority(self):
        d=dataset(); w=windows(d,np.arange(6),4); e=np.zeros((len(w),4)); e[-1,-1]=1.
        with patch.object(c,'rollout',return_value=(e,e)):
            hard,_=c.priority(None,d,w,.25)
        self.assertIn(len(w)-1,hard); self.assertEqual(len(hard),3)
    def test_gate(self):
        a=dict(rmse_m=[.02,.04],p90_final_m=.08,unsafe_brier=.01)
        b=dict(rmse_m=[.01,.03],p90_final_m=.07,unsafe_brier=.01)
        self.assertTrue(c.gate(a,b)); self.assertFalse(c.gate(a,{**b,'unsafe_brier':.03})); self.assertFalse(c.gate(a,a))
    def test_new_provenance(self):
        d=dataset(); d.update(role=np.array('train'),base_sha256=np.array('hash'),seeds=np.array([100000]))
        c.check_new(d,'train','hash',RGBD_SOURCE)
        with self.assertRaises(ValueError): c.check_new(d,'holdout','hash',RGBD_SOURCE)
    def test_roundtrip_and_overlap(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); checkpoint(p/'base.pt'); np.savez(p/'data.npz',**dataset()); (p/'split.json').write_text(json.dumps({'split_episodes':[[0,1,2,3],[4],[5]]}))
            args=dict(base=p/'base.pt',data=p/'data.npz',split=p/'split.json',out=p/'candidate.pt',report=p/'report.json',epochs=1,horizon=2)
            h=c.digest(p/'base.pt'); r=c.improve(**args); self.assertEqual(c.digest(p/'base.pt'),h); self.assertEqual(r['status'],'KEEP_BASE'); self.assertFalse(r['deployment_authorized']); load_model(p/'candidate.pt')
            with self.assertRaises(ValueError): c.improve(**args)
            for role in ('train','holdout'):
                np.savez(p/f'{role}.npz',**dataset(),role=np.array(role),base_sha256=np.array(h),seeds=np.array([100000]))
            with self.assertRaisesRegex(ValueError,'overlap'): c.improve(**{**args,'out':p/'another.pt','report':p/'another.json','new_train':p/'train.npz','new_test':p/'holdout.npz'})
    def test_collect_compare_mock(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp); checkpoint(p/'base.pt'); d=dataset()
            row=dict(s=d['s'][0].tolist(),a=d['a'][0].tolist(),ns=d['ns'][0].tolist(),info={'unsafe':False})
            def fake(task,domain,seed,*args,**kwargs):
                return dict(task=task,domain=domain,seed=seed,success=True,steps=5,unsafe_steps=0,cube_prediction_error=.01,decision_ms=1.,trace=[row]*5)
            with patch.object(c,'run',side_effect=fake):
                self.assertEqual(c.collect(p/'base.pt',p/'new.npz',100000,2,'train'),40)
                r=c.compare(p/'base.pt',p/'base.pt',p/'compare.json',120000,2)
            self.assertTrue(r['physical_nonregression']); self.assertEqual(len(r['rows']),16); self.assertFalse(r['deployment_authorized'])
