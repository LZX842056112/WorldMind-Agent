import json
import sqlite3
import unittest
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

from worldmind.adaptive import adaptive_decision
from worldmind.experience import prepare_experience, record_visual_context
from worldmind.evaluation import evaluate_memory
from worldmind.mission import run_mission

CTX = {'geometry': [0.] * 11, 'belief': [.9, .1], 'updates': 5}


class AdaptiveTests(unittest.TestCase):
    def setUp(self):
        self.db = sqlite3.connect(':memory:')
        self.addCleanup(self.db.close)
        self.db.row_factory = sqlite3.Row
        prepare_experience(self.db)

    def add(self, seed, status='timeout', recovery=True, *, ctx=CTX, run_id=None, model='m', settings='s'):
        run_id = run_id or str(seed)
        for n, policy, result in [(1, 'mpc', status)] + ([(2, 'scripted', 'success')] if recovery and status != 'success' else []):
            self.db.execute('INSERT INTO attempts VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)',
                            (run_id,'grasp',n,'random',seed,model,settings,policy,result,5,.1,1.,.01))
        record_visual_context(self.db, run_id, 'grasp', ctx)

    def decide(self, context=CTX):
        return adaptive_decision(self.db, 'grasp', 'm', 's', context, domain='random', seed=99)

    def test_cold_start_and_invalid_context(self):
        self.assertEqual(self.decide()['reason'], 'insufficient_support')
        self.assertEqual(self.decide(None)['reason'], 'insufficient_observations')
        self.assertEqual(self.decide(dict(CTX, belief=[float('nan'), 0]))['policy'], 'mpc')

    def test_positive_support_and_success_counterevidence(self):
        for seed in range(3): self.add(seed)
        self.assertEqual(self.decide()['policy'], 'scripted')
        self.add(4, 'success'); self.add(5, 'success')
        d = self.decide()
        self.assertEqual(d['policy'], 'mpc')
        self.assertEqual(d['failure_rate'], .6)

    def test_duplicates_current_seed_and_incompatible_history(self):
        self.add(0); self.add(0, run_id='duplicate'); self.add(99)
        self.add(2, model='other'); self.add(3, settings='other')
        self.add(4, ctx=dict(CTX, geometry=[1.]*11))
        self.add(5, ctx=dict(CTX, belief=[0.,1.]))
        self.assertEqual(self.decide()['support'], 1)
        self.assertEqual(self.decide()['policy'], 'mpc')

    def test_missing_recovery_counts_against_selection(self):
        self.add(0); self.add(1); self.add(2, recovery=False)
        self.assertEqual(self.decide()['reason'], 'insufficient_recovery_evidence')

    def test_requires_online_mode_and_model_id(self):
        with self.assertRaises(ValueError):
            run_mission(('push',), memory_path='unused', policy='adaptive', model=object(), model_id='m')

    def test_mocked_mission_reverses_failed_adaptive_choice(self):
        class Env:
            domain='random'; mass=.1; friction=1.; substeps=50
            goal=[0.,0.,0.]
            def __init__(self,*args): self.task='push'; self.restores=0
            def reset(self,seed): pass
            def snapshot(self): return 'snapshot'
            def restore(self,state): self.restores+=1
        env=Env()
        ident=SimpleNamespace(checkpoint=lambda: 'belief', restore=lambda x: None)
        def episode(env,seed,policy,*args,**kwargs):
            return dict(policy=policy, success=policy=='mpc', failure=False, steps=1, unsafe_steps=0,
                        cube_prediction_error=.01)
        with TemporaryDirectory() as tmp, patch('worldmind.mission.ArmEnv', return_value=env), \
             patch('worldmind.mission.PhysicalIdentifier', return_value=ident), \
             patch('worldmind.mission.adaptive_decision', return_value={'policy':'scripted'}), \
             patch('worldmind.mission.run_episode', side_effect=episode):
            report=run_mission(('push',), memory_path=Path(tmp)/'test.db', policy='adaptive',
                               model=SimpleNamespace(observation='rgbd-v1'), model_id='m', parameter_mode='online')
        self.assertTrue(report['success'])
        self.assertEqual([a['policy'] for a in report['skills'][0]['attempts']], ['scripted','mpc'])
        self.assertEqual(env.restores,1)

    def test_four_policy_evaluation_uses_frozen_reference(self):
        def simulate(plan, *, memory_path, domain, seed, policy, **kwargs):
            with closing(sqlite3.connect(memory_path)) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS scenes (domain TEXT, seed INTEGER)')
                if policy != 'mpc':
                    self.assertEqual(db.execute('SELECT * FROM scenes ORDER BY rowid').fetchall(), [('random',1),('ood',1)])
                db.execute('INSERT INTO scenes VALUES (?,?)',(domain,seed))
            skill={'task':'push','attempts':[{'policy':policy,'status':'success','steps':3,'unsafe_steps':0}], 'memory_match':None}
            if policy=='adaptive': skill['policy_decision']={'policy':'mpc','reason':'insufficient_support'}
            return {'run_id':f'{domain}/{seed}/{policy}', 'success':True,'skills':[skill]}
        with patch('worldmind.evaluation.run_mission', side_effect=simulate):
            r=evaluate_memory(SimpleNamespace(observation='rgbd-v1'),'m',reference_seeds=[1],test_seeds=[2,3],compare_adaptive=True)
        self.assertEqual(r['summary'][0]['adaptive_decision_reasons'],{'insufficient_support':2})
        self.assertEqual(r['summary'][0]['scripted']['successes'],2)

    def test_duplicate_eval_seeds_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_memory(None,'m',reference_seeds=[1,1],test_seeds=[2])
