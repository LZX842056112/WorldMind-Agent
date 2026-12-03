import unittest, tempfile, json
from pathlib import Path
import numpy as np
import torch
from worldmind import rssm,graphwm,curriculum,skill_learning,v2
from worldmind.hierarchy import State,parse_goal,search
from worldmind.scene import Node

class V2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def test_rssm_shapes_gradient(self):
        m=rssm.RSSM();s=torch.zeros(3,29);a=torch.zeros(3,4,4);ns=torch.zeros(3,4,29);r=torch.zeros(3,4)
        loss=m.loss(s,a,ns,r);loss.backward();self.assertTrue(torch.isfinite(loss));self.assertIsNotNone(m.prior.weight.grad);self.assertIsNotNone(m.posterior.weight.grad);self.assertEqual(m.imagine(s,a)[0].shape,(3,4,3))
    def test_rssm_prior_no_future(self):
        m=rssm.RSSM();s=torch.randn(2,29);a=torch.randn(2,4,4)
        with torch.no_grad():
            p,_=m.imagine(s,a);q,_=m.imagine(s,a);self.assertTrue(torch.equal(p,q));self.assertFalse(torch.equal(m.imagine(s,a,True)[0],m.imagine(s,a,True)[0]))
    def test_rssm_checkpoint(self):
        m=rssm.load_model('artifacts/v17_rssm.pt');self.assertFalse(m.training)
    def test_graph_forward_gradient(self):
        m=graphwm.GraphDynamics();x=torch.randn(3,4,3);a=torch.zeros(3,4);t=torch.tensor([[1.,0.]]*3);p,l=m(x,a,t);self.assertTrue(torch.equal(p[:,3],x[:,3]));self.assertEqual(l.shape,(3,));(p.square().mean()+l.square().mean()).backward();self.assertIsNotNone(m.edge[0].weight.grad)
    def test_graph_fit(self):
        def row(seed):return dict(seed=seed,pos=[[0.,0.,0.]]*4,next=[[.01,0.,0.]]*3+[[0.,0.,0.]],action=[0.]*4,target=[1,0],risk=0)
        with tempfile.TemporaryDirectory() as d:
            m=graphwm.fit([row(1),row(2)],[row(3)],Path(d)/'g.pt',epochs=2);self.assertEqual(graphwm.evaluate(m,[row(4)])['rows'],1);self.assertIsInstance(graphwm.load_model(Path(d)/'g.pt'),graphwm.GraphDynamics)
            with self.assertRaises(ValueError):graphwm.fit([row(1)],[row(1)],Path(d)/'bad.pt',epochs=1)
    def test_curriculum_coverage(self):
        rows=[]
        for i in range(8):
            d,l,g=curriculum.choose(rows);rows.append(dict(domain=d,layout=l,goal=g,accepted=True))
        self.assertEqual(len({(r['domain'],r['layout'],r['goal']) for r in rows}),8)
        rows[0]['accepted']=False;self.assertEqual(curriculum.choose(rows),(rows[0]['domain'],rows[0]['layout'],rows[0]['goal']))
    def test_context_skill(self):
        raw=json.loads(Path('examples/scene_lanes.json').read_text());nodes=tuple(Node(n['id'],tuple(n['position_m']),n['radius_m'],n['top_m'],n['kind']) for n in raw['nodes']);s=State(nodes,tuple(raw['hand_m']));f=skill_learning.features(nodes,s.hand,'green').tolist();r=[dict(skill=['push','green'],features=f,success=True,steps=8,seed=i) for i in range(4)];m=skill_learning.ContextSkillModel(r);self.assertEqual(m.predict(s,('push','green'))[1]['source'],'contextual');self.assertIsNotNone(search(s,parse_goal('at green'),m)['plan'])
        self.assertEqual(skill_learning.ContextSkillModel([r[0]]*4).predict(s,('push','green'))[1]['source'],'heuristic')
    def test_roles(self):
        def c(role,seed):return dict(kind='v2_physical_collection',role=role,model_sha256='x',max_steps=100,missions=[dict(seed=seed)])
        v2.check_sets(c('train',500000),c('val',600000),c('holdout',700000))
        with self.assertRaises(ValueError):v2.check_sets(c('train',500000),c('val',500000))
    def test_graph_extract_and_macro(self):
        g=json.loads(Path('examples/scene_lanes.json').read_text());state=[0.]*29;info=dict(unsafe=False,extra_contacts=[],non_target_drift_m=0.)
        def mission(i):
            return dict(seed=i,domain='random',layout='lanes',instruction='at green; hold green',policy='guarded-mpc',skills=[dict(task=t,target='green',success=True,steps=1,initial_graph=g,trace=[dict(state=state,next_state=state,action=[0.]*4,graph=g,info=info)]) for t in ('push','grasp')])
        missions=[mission(i) for i in range(3)];self.assertEqual(len(graphwm.extract(missions)),6);self.assertEqual(len(skill_learning.learn(missions)['macros']),1)
        with self.assertRaises(ValueError):skill_learning.learn([missions[0]]*2)
    def test_guard_unchanged(self):
        from worldmind.model import load_model
        self.assertTrue(hasattr(load_model('artifacts/v13_candidate.pt'),'predict_context'))
