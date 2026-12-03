import importlib.util
import unittest
from unittest.mock import patch
import numpy as np
from worldmind.scene import Node, graph, parse, segment_distance, guard, corridor_blockers
from worldmind.spec import encode_action,decode_action
from worldmind.multiscene import scene_xml,color_points,MultiEnv,MultiObserver
from worldmind.multi import mission, summarize
import xml.etree.ElementTree as ET

class SceneTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(parse('push orange；push green; grasp green'),[('push','orange'),('push','green'),('grasp','green')])
        self.assertEqual(parse('推动橙色立方体；抓取绿色立方体'),[('push','orange'),('grasp','green')])
        for invalid in ('grasp green; push orange','push blue','push orange;','stack orange','push orange;push green;push orange;push green;push orange'):
            with self.assertRaises(ValueError): parse(invalid)

    def test_relations(self):
        a=Node('a',(0,0,.025),.04,.05); b=Node('b',(.1,.02,.2),.04,.225)
        g=graph([a,b]); self.assertIn('positive_x_of',g['edges'][1]['relations']);self.assertIn('above',g['edges'][1]['relations'])
        with self.assertRaises(ValueError): graph([a,a])

    def test_segment_and_corridor(self):
        obstacle=Node('obstacle',(0,0,.07),.05,.14,'obstacle')
        self.assertAlmostEqual(segment_distance((-1,0),(1,0),(0,.3)),.3)
        self.assertEqual(corridor_blockers([obstacle],'orange',[-.2,0,.025],[.2,0,.025]),['obstacle'])
        self.assertEqual(corridor_blockers([obstacle],'orange',[-.2,.17,.025],[.2,.17,.025]),[])

    def test_guard_lift_and_refusal(self):
        ob=Node('obstacle',(0,0,.07),.05,.14,'obstacle');s=np.zeros(29);s[:3]=[-.25,0,.032]
        a=encode_action([.25,0,.16,.039]);b,mode,_=guard(s,a,[ob],'orange')
        self.assertEqual(mode,'lift_clearance');self.assertAlmostEqual(float(decode_action(b)[2]),.23,places=5)
        a=encode_action([.25,0,.032,.039]);self.assertIsNone(guard(s,a,[ob],'orange')[0])
        s[:3]=[-.25,0,.23];a=encode_action([.25,0,.23,.039]);self.assertEqual(guard(s,a,[ob],'orange')[1],'clear')

    def test_color_backprojection(self):
        rgb=np.zeros((5,5,3),np.uint8);rgb[2,1]=[230,90,30];rgb[2,3]=[30,200,50];depth=np.ones((5,5))
        a=color_points(rgb,depth,np.eye(3),np.array([0,0,2]),45,'orange');b=color_points(rgb,depth,np.eye(3),np.array([0,0,2]),45,'green')
        self.assertEqual(a.shape,(1,3));self.assertEqual(b.shape,(1,3));self.assertLess(a[0,0],b[0,0])
        depth[2,1]=np.nan; self.assertEqual(len(color_points(rgb,depth,np.eye(3),np.array([0,0,2]),45,'orange')),0)

    def test_xml(self):
        root=ET.fromstring(scene_xml());self.assertEqual(len(root.findall('.//freejoint')),2)
        self.assertIsNotNone(root.find(".//geom[@name='obstacle']"));self.assertEqual(len(root.find('actuator')),5)

    def test_mission_uses_selected_target_and_stops(self):
        # Software integration test: mocked simulator and camera, no physics claim.
        class FakeEnv:
            max_steps=2
            def __init__(self,*a): self.targets=[]; self.goals={'orange':np.array([.16,-.17,.025]),'green':np.array([.16,.17,.025])};self.pos={'orange':np.array([-.1,-.17,.025]),'green':np.array([-.1,.17,.025])}
            def reset(self,seed): pass
            def select(self,n,t,p,*,clear_after_push=False): self.targets.append(n); self.target=n;self.task=t; self.goal=self.goals[n]
            def obstacle_node(self): return Node('obstacle',(0,0,.07),.05,.14,'obstacle')
            def step(self,a): return None,True,{'success':True,'failure':False,'unsafe':False,'extra_contacts':[] if self.target=='orange' else ['orange'],'non_target_drift_m':0.}
        class FakeCamera:
            def __init__(self,e):self.e=e
            def observe_all(self):return self.e.pos
            def reset_history(self): pass
            def project(self,p,params):
                s=np.zeros(29,np.float32); s[:3]=[-.25,0,.23];s[10:13]=p[self.e.target];s[23:26]=self.e.goal;s[28]=self.e.task=='grasp';return s
            def close(self):pass
        with patch('worldmind.multi.MultiEnv',FakeEnv),patch('worldmind.multi.MultiObserver',FakeCamera):
            r=mission('push orange; push green; grasp green',policy='scripted')
        self.assertFalse(r['success']);self.assertEqual(r['completed_skills'],1);self.assertEqual(r['skills'][-1]['stop_reason'],'physical_constraint');self.assertEqual(summarize(r)['extra_contact_steps'],1)

    def test_blocked_preflight(self):
        class Env:
            max_steps=1
            def __init__(self,*a): self.goals={'orange':np.array([.16,-.17,.025]),'green':np.array([.16,.17,.025])};self.pos={'orange':np.array([-.1,-.17,.025]),'green':np.array([-.1,.17,.025])}
            def reset(self,seed):pass
            def select(self,n,t,p,*,clear_after_push=False): self.target=n;self.goal=self.goals[n]
            def obstacle_node(self): return Node('obstacle',(0,-.17,.07),.05,.14,'obstacle')
            def step(self,a): raise AssertionError('blocked scene executed')
        class Camera:
            def __init__(self,e):self.e=e
            def observe_all(self):return self.e.pos
            def reset_history(self):pass
            def project(self,p,params):return np.zeros(29,np.float32)
            def close(self):pass
        with patch('worldmind.multi.MultiEnv',Env),patch('worldmind.multi.MultiObserver',Camera):
            r=mission('push orange',policy='guarded-scripted')
        self.assertEqual(r['skills'][0]['stop_reason'],'blocked_push_corridor');self.assertEqual(summarize(r)['steps'],0)

@unittest.skipUnless(importlib.util.find_spec('mujoco'),'MuJoCo unavailable')
class MultiPhysicsTests(unittest.TestCase):
    def test_guarded_target_switch_completes_mission(self):
        result = mission('push orange; push green; grasp green', seed=450000,
                         domain='nominal', policy='guarded-scripted')
        report = summarize(result)
        self.assertTrue(report['success'], report)
        self.assertEqual(report['completed_skills'], 3)
        self.assertEqual(report['unsafe_steps'], 0)
        self.assertEqual(report['extra_contact_steps'], 0)
        self.assertLessEqual(report['max_non_target_drift_m'], .025)

    def test_guarded_mpc_completes_pushes_without_extra_contact(self):
        import torch
        from worldmind.model import load_model

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = load_model('artifacts/v13_candidate.pt')
        multiple_targets = 'push orange; push green; grasp green'
        cases = (
            (multiple_targets, 'random', 'lanes', 910000),
            (multiple_targets, 'nominal', 'lanes', 900000),
            ('push green', 'random', 'blocked', 500010),
        )
        for instruction, domain, layout, seed in cases:
            with self.subTest(domain=domain, layout=layout, seed=seed):
                result = mission(instruction, seed=seed, domain=domain, layout=layout,
                                 policy='guarded-mpc', model=model)
                report = summarize(result)
                self.assertTrue(report['success'], report)
                self.assertEqual(report['unsafe_steps'], 0)
                self.assertEqual(report['extra_contact_steps'], 0)

    def test_reset_switch_and_step(self):
        e=MultiEnv('nominal');s=e.reset(42);self.assertEqual(s.shape,(29,));self.assertEqual(e.model.nq,19)
        a=e.position('orange'); b=e.position('green');self.assertGreater(np.linalg.norm(a-b),.25)
        e.select('green','push');np.testing.assert_allclose(e.observe()[10:13],b)
        ns,done,info=e.step(encode_action([-.25,0,.23,0]));self.assertTrue(np.isfinite(ns).all());self.assertIn('extra_contacts',info)
    def test_rgbd_two_objects(self):
        e=MultiEnv('nominal');e.reset(42);camera=MultiObserver(e)
        try:
            pos=camera.observe_all();self.assertEqual(set(pos),{'orange','green'})
            for n in pos: self.assertLess(np.linalg.norm(pos[n]-e.position(n)),.04)
            e.select('green','push',pos['green']);camera.reset_history();s=camera.project(pos,(.08,1.))
            np.testing.assert_allclose(s[10:13],pos['green']);np.testing.assert_array_equal(s[17:20],np.zeros(3))
        finally: camera.close()
    def test_randomization_and_blocked_layout(self):
        e=MultiEnv('ood','blocked');e.reset(42);self.assertTrue(all(.14<=m<=.20 and .35<=f<=.55 for m,f in e.params.values()));self.assertAlmostEqual(e.obstacle_node().position[1],-.17)
        p=e.position('orange');self.assertEqual(corridor_blockers([e.obstacle_node()],'orange',p,e.goals['orange']),['obstacle'])

if __name__=='__main__': unittest.main()
