import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from worldmind.env import ArmEnv
from worldmind.graphwm import extraction_coverage, per_object_nonregression
from worldmind.studio.availability import physical_available


class AuditTests(unittest.TestCase):
    def env(self):
        env = ArmEnv.__new__(ArmEnv)
        env.substeps = 3
        env.data = SimpleNamespace(ctrl=np.zeros(5), qpos=np.zeros(12), qvel=np.zeros(11))
        env.model = object()
        env.mj = SimpleNamespace(mj_step=Mock())
        env.contacts = Mock(return_value=(False, False))
        return env

    def test_bad_action_rejected_before_physics(self):
        env = self.env()
        for action in ([0, 0, 0], [0, 0, float('nan'), 0], [0, 0, float('inf'), 0]):
            with self.assertRaises(ValueError):
                env._advance(action)
        env.mj.mj_step.assert_not_called()

    def test_nonfinite_physics_stops_placement_path(self):
        env = self.env()
        env.mj.mj_step.side_effect = lambda *_: env.data.qpos.__setitem__(6, np.nan)
        with self.assertRaises(FloatingPointError):
            env._advance([0, 0, 0, 0])
        self.assertEqual(env.mj.mj_step.call_count, 1)

    def test_valid_physics_uses_all_substeps(self):
        env = self.env()
        self.assertFalse(env._advance([0, 0, 0, 0]))
        self.assertEqual(env.mj.mj_step.call_count, 3)

    def test_graph_mean_can_hide_object_regression(self):
        m = {'node_rmse_m': [.058, .017, .022, 0], 'persistence_rmse_m': [.069, .014, .025, 0]}
        self.assertLess(np.mean(m['node_rmse_m'][:3]), np.mean(m['persistence_rmse_m'][:3]))
        self.assertEqual(per_object_nonregression(m), {'hand': True, 'orange': False, 'green': True, 'obstacle': True})

    def test_graph_omitted_terminal_risk_visible(self):
        valid = {'graph': {}, 'next_state': [], 'info': {'unsafe': False, 'extra_contacts': []}}
        terminal = {'info': {'unsafe': True, 'extra_contacts': []}}
        m = [{'skills': [{'initial_graph': {}, 'trace': [valid, terminal]}]}]
        self.assertEqual(extraction_coverage(m), {'transitions': 2, 'risk_positive': 1, 'omitted': 1, 'omitted_risk_positive': 1, 'retained_risk_positive': 0})

    def test_physical_preflight_requires_dependency_and_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch('worldmind.studio.availability.find_spec', return_value=None):
                self.assertFalse(physical_available(root)[0])
            with patch('worldmind.studio.availability.find_spec', return_value=object()):
                self.assertFalse(physical_available(root)[0])
                (root / 'artifacts').mkdir()
                (root / 'artifacts/v13_candidate.pt').touch()
                self.assertTrue(physical_available(root)[0])
