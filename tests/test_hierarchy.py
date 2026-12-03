import json
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import numpy as np
from worldmind.hierarchy import Goal, State, Controller, SkillModel, parse_goal, search, fit, run_goal, final_goal_from_trace
from worldmind.scene import Node, graph


def fixture(blocked=False):
    raw=json.loads((Path(__file__).resolve().parents[1]/'examples'/('scene_blocked.json' if blocked else 'scene_lanes.json')).read_text())
    nodes=tuple(Node(n['id'],tuple(n['position_m']),n['radius_m'],n['top_m'],n['kind']) for n in raw['nodes'])
    return State(nodes,tuple(raw['hand_m']))


class HierarchyTests(unittest.TestCase):
    def test_goal_grammar(self):
        self.assertEqual(parse_goal('到达橙色；持有绿色；到达绿色'),Goal(('green','orange'),'green'))
        for text in ('','place orange','at blue','hold orange;hold green','at orange;at orange','at green;'):
            with self.assertRaises(ValueError): parse_goal(text)

    def test_complete_plan(self):
        s=fixture();g=parse_goal('at orange; at green; hold green');m=SkillModel()
        r=search(s,g,m);self.assertEqual(len(r['plan']),3);self.assertEqual(r['plan'][-1],['grasp','green'])
        for a in r['plan']: s,meta=m.predict(s,a)
        self.assertTrue(s.satisfied(g));self.assertEqual(s.node('obstacle'),fixture().node('obstacle'))

    def test_blocked_no_partial_plan(self):
        self.assertIsNone(search(fixture(True),parse_goal('at orange; at green'),SkillModel())['plan'])
        self.assertEqual(search(fixture(True),parse_goal('at green'),SkillModel())['plan'],[['push','green']])

    def test_budget(self):
        self.assertIsNone(search(fixture(),parse_goal('at orange; at green; hold green'),SkillModel(),budget=2)['plan'])
        with self.assertRaises(ValueError): search(fixture(),Goal(('green',)),SkillModel(),beam=0)

    def test_replan_skips_satisfied(self):
        s=fixture();m=SkillModel();s,_=m.predict(s,('push','orange'));c=Controller(parse_goal('at orange; at green; hold green'))
        self.assertEqual(c.choose({},s.nodes,s.hand,[]),('push','green'))
        self.assertEqual(c.logs[0]['plan'],[['push','green'],['grasp','green']])

    def test_terminal_grasp(self):
        s=fixture();m=SkillModel();s,_=m.predict(s,('grasp','green'))
        self.assertIsNone(m.predict(s,('push','orange')))
        self.assertFalse(s.satisfied(parse_goal('at green;hold green')))
        self.assertTrue(s.satisfied(parse_goal('hold green')))

    def test_empirical_fit(self):
        rows=[{'task':'push','target':'orange','seed':i,'domain':'random','policy':'guarded-scripted','success':i!=0,'steps':10+i,'unsafe_steps':0,'extra_contact_steps':0} for i in range(4)]
        stats=fit(rows);self.assertEqual(stats['push:orange']['successes'],3)
        _,meta=SkillModel(stats).predict(fixture(),('push','orange'));self.assertEqual(meta['source'],'empirical');self.assertAlmostEqual(meta['success_estimate'],4/6)
        with self.assertRaises(ValueError):fit(rows+[rows[0]])

    def test_goal_final_verification(self):
        m=SkillModel();s=fixture();s,_=m.predict(s,('push','orange'));s,_=m.predict(s,('push','green'));s,_=m.predict(s,('grasp','green'))
        r={'success':True,'skills':[{'task':'grasp','target':'green','success':True,'trace':[{'graph':graph(s.nodes)}]}]}
        self.assertTrue(final_goal_from_trace(r,parse_goal('at orange; at green; hold green')))
        r['skills'][0]['trace'][0]['graph']=graph(fixture().nodes)
        self.assertFalse(final_goal_from_trace(r,parse_goal('at orange; at green; hold green')))

    def test_integrated_execution(self):
        # Mock physical executor and camera: software orchestration only.
        class Env:
            def __init__(self,*args):
                f=fixture();self.pos={n:np.array(f.node(n).position) for n in ('orange','green')};self.goals={n:np.array(f.node(n+'_goal').position) for n in self.pos};self.data=SimpleNamespace(qpos=np.array(f.hand));self.selected=[]
            def reset(self,seed):pass
            def select(self,n,t,p,*,clear_after_push=False): self.target=n;self.task=t;self.goal=self.goals[n] if t=='push' else np.array([*p[:2],.17]);self.selected.append((t,n))
            def obstacle_node(self):return fixture().node('obstacle')
            def step(self,a):
                self.pos[self.target]=self.goal.copy();return None,True,{'success':True,'failure':False,'unsafe':False,'extra_contacts':[],'non_target_drift_m':0.}
        class Camera:
            def __init__(self,e):self.e=e
            def observe_all(self):return self.e.pos
            def reset_history(self):pass
            def project(self,p,params):
                s=np.zeros(29,np.float32);s[:3]=self.e.data.qpos[:3];s[10:13]=p[self.e.target];s[23:26]=self.e.goal;s[28]=self.e.task=='grasp';return s
            def close(self):pass
        with patch('worldmind.multi.MultiEnv',Env),patch('worldmind.multi.MultiObserver',Camera):
            r=run_goal('at orange;at green;hold green',policy='guarded-scripted')
        self.assertTrue(r['success']);self.assertEqual(r['completed_skills'],3);self.assertEqual(r['goal_stop_reason'],'goal_satisfied');self.assertEqual(len(r['planning']),4)

if __name__=='__main__':unittest.main()
