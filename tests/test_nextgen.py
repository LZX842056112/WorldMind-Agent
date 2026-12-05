import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from worldmind.nextgen import runtime,data,models,research,explore,registry,armbench,benchmark
from worldmind.nextgen.fusion import FusionScorer
from worldmind.scene import Node
from worldmind.planning import CEM

ROOT=Path(__file__).resolve().parents[1]
CAND=ROOT/'artifacts/v30_candidates'
COLL=ROOT/'local/v20/validation-20261203-214428-508'

def fake_state():
    return {'positions_m':{'orange':[-.1,-.17,.025],'green':[-.1,.17,.025],'fruit_apple':[-.21,0,.03],'fruit_plum':[-.29,.15,.03]},'hand_m':[-.25,0,.23], 'goals':dict.fromkeys(runtime.SKILLS,False),'destinations_m':{'at orange':[.15,-.17,.025],'stack green orange':[.15,-.17,.075],'sort apple':[.25,.09,.03],'sort plum':[.25,.205,.03]}}

class TestNextgen(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.rows,_=data.split_files([COLL/(x+'.json') for x in ('train','val','holdout')])
    def test_parse(self):
        self.assertEqual(runtime.parse_goals('目标：分拣苹果；到达橙色'),('at orange','sort apple'))
        for bad in ('place green','goal: sort apple; sort apple','goal:'):
            with self.assertRaises(ValueError):runtime.parse_goals(bad)
    def test_plan(self):
        s=fake_state();p=runtime.plan(tuple(runtime.SKILLS),s);self.assertEqual(set(p),set(runtime.SKILLS));self.assertLess(p.index('at orange'),p.index('stack green orange'))
        s['goals']['at orange']=True;self.assertNotIn('at orange',runtime.plan(tuple(runtime.SKILLS),s))
        s['goals']['at orange']=False;s['goals']['stack green orange']=True
        with self.assertRaises(ValueError):runtime.plan(tuple(runtime.SKILLS),s)
    def test_closed_loop_replan_and_close(self):
        from unittest.mock import patch
        s=fake_state(); closed=[];calls=[]
        class Fake:
            def __init__(self,seed,check):self.camera=SimpleNamespace(close=lambda:closed.append(True));self.env=SimpleNamespace(data=SimpleNamespace(time=1.))
            def perform(self,t,n,i):
                g=next(k for k,v in runtime.SKILLS.items() if v.name==t and v.target==n);calls.append(g);s['goals'][g]=True
                return {'success':True,'task':t,'target':n,'steps':1,'trace':[{'info':{'unsafe':False,'extra_contacts':[]}}]}
        with patch.object(runtime,'snapshot',lambda w:s.copy()):r=runtime.run_goals('goal: at orange; stack green orange',factory=Fake)
        self.assertTrue(r['success']);self.assertEqual(calls,['at orange','stack green orange']);self.assertEqual(closed,[True]);self.assertEqual(len(r['planning']),2)
    def test_no_false_success(self):
        from unittest.mock import patch
        s=fake_state()
        class Fake:
            def __init__(self,*a):self.env=SimpleNamespace(data=SimpleNamespace(time=0));self.camera=SimpleNamespace(close=lambda:None)
            def perform(self,*a):return {'success':True,'trace':[]}
        with patch.object(runtime,'snapshot',lambda w:s):r=runtime.run_goals('sort apple',factory=Fake)
        self.assertFalse(r['success']);self.assertEqual(r['stop_reason'],'verification_failed')
    def test_variable_graph(self):
        b=data.batch(self.rows[0][:2]);m=models.GraphModel();p,r=m(b);self.assertEqual(p.shape,b['next'].shape)
        self.assertTrue(torch.equal(p[:,:,3:],b['pos'][:,None,3:].expand_as(p[:,:,3:]))) # obstacle and goals static
        b2={k:v.clone() for k,v in b.items()};n=b['pos'].shape[1]
        for k in ('pos','features','moving','mask','focus'):
            v=b2[k];pad=torch.zeros((len(v),1,*v.shape[2:]),dtype=v.dtype);b2[k]=torch.cat([v,pad],1)
        p2,r2=m(b2);torch.testing.assert_close(p,p2[:,:,:n]);torch.testing.assert_close(r,r2)
        loss=m.loss(b);loss.backward();self.assertTrue(torch.isfinite(loss))
    def test_node_permutation(self):
        m=research.load(CAND/'graph.pt','graph');b=data.batch(self.rows[2][:2]);p,r=m(b);i=torch.tensor([2,0,1,5,4,3]);b2={**b,**{k:b[k][:,i] for k in ('pos','features','moving','mask','focus')}};p2,r2=m(b2);torch.testing.assert_close(p[:,:,i],p2);torch.testing.assert_close(r,r2)
    def test_rssm_prior_and_static(self):
        b=data.batch(self.rows[0][:3]);m=research.load(CAND/'rssm.pt','rssm');p,r=m(b)
        self.assertEqual(p.shape,(3,4,29));torch.testing.assert_close(p[:,:,23:],b['s'][:,None,23:].expand(-1,4,-1));torch.testing.assert_close(p[:,:,13:17].norm(dim=-1),torch.ones(3,4))
        self.assertTrue(torch.isfinite(m.loss(b)));torch.manual_seed(1);x,_=m.imagine(b['s'],b['a'],True);torch.manual_seed(2);y,_=m.imagine(b['s'],b['a'],True);self.assertFalse(torch.equal(x,y))
    def test_jepa_ema(self):
        b=data.batch(self.rows[0][:3]);m=models.FeatureJEPA();m.loss(b).backward();self.assertTrue(all(p.grad is None for p in m.target.parameters()));before=next(m.target.parameters()).clone()
        with torch.no_grad():next(m.encoder.parameters()).add_(1)
        m.ema();self.assertFalse(torch.equal(before,next(m.target.parameters())))
    def test_registry(self):
        with tempfile.TemporaryDirectory() as d:
            r=registry.Registry(Path(d)/'db.json');r.register('candidate',CAND);self.assertEqual(r.verify('candidate')['status'],'research-only')
            with self.assertRaises(ValueError):r.activate('candidate')
            self.assertEqual(r.rollback()['active'],'legacy-gru')
    def test_disjoint(self):
        with self.assertRaises(ValueError):data.split_files([COLL/'train.json',COLL/'train.json',COLL/'holdout.json'])
    def test_fusion_scoring(self):
        row=self.rows[0][0];s=FusionScorer(CAND);nodes=[Node(n,tuple(row['pos'][i]),.025,float(row['pos'][i,2]+.025),'goal' if n.endswith('goal') else 'obstacle' if n=='obstacle' else 'cube') for i,n in enumerate(row['ids']) if n!='hand'];s.bind(nodes,'orange');seq=np.repeat(row['a'][None],4,0);cost=s(row['s'],seq);self.assertEqual(cost.shape,(4,));self.assertTrue(np.isfinite(cost).all());np.testing.assert_allclose(cost,cost[0]);self.assertEqual(s.calls,1)
    def test_cem_cost_hook(self):
        from worldmind.model import load_model
        m=load_model(ROOT/'artifacts/v13_candidate.pt');calls=[];s=self.rows[0][0]['s'];p=CEM(m,2,8,1,sequence_cost=lambda s,a:(calls.append(a.shape) or np.zeros(len(a))));a=p.plan(s,'approach');self.assertEqual(a.shape,(4,));self.assertEqual(calls,[(8,2,4)])
    def test_curriculum(self):
        arms=[('random','lanes','at green'),('ood','lanes','at green')];rows=[{'arm':arms[0],'accepted':True,'uncertainty_m':.001},{'arm':arms[1],'accepted':True,'uncertainty_m':.1}];self.assertEqual(explore.choose(rows,arms),arms[1]);self.assertEqual(explore.choose(rows[:1],arms),arms[1])
    @unittest.skipUnless(__import__("importlib").util.find_spec("mujoco") is not None,"MuJoCo unavailable")
    def test_dual_physics_contract(self):
        r=armbench.run(42,20);self.assertEqual(set(r["final_error_m"]),{"left","right"});self.assertTrue(all(np.isfinite(x) for x in r["final_error_m"].values()))
    def test_dual_xml(self):self.assertEqual(armbench.validate_xml(),(6,6))
    def test_wilson(self):
        a,b=benchmark.wilson(8,8);self.assertGreater(a,.6);self.assertAlmostEqual(b,1)
    def test_evaluation_risk_abstention(self):
        r=research.evaluate(research.load(CAND/'graph.pt','graph'),'graph',self.rows[2]);self.assertFalse(r['risk']['calibration_supported']);self.assertTrue(r['all_object_nonregression'])

if __name__=='__main__':unittest.main()
