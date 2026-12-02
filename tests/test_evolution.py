import unittest

import numpy as np

from worldmind.data import windows
from worldmind.evolution import difficult_mission, observed_data, selection_reason


class EvolutionTests(unittest.TestCase):
    def test_hard_data_discards_lost_observations_and_stops_rollouts_at_retries(self):
        step = {"s": [0.] * 29, "ns": [0.] * 29, "a": [0.] * 4, "info": {"unsafe": False}}
        lost = {**step, "info": {"unsafe": False, "vision_lost": True}}
        report = {"skills": [{"attempts": [
            {"policy": "mpc", "status": "vision_lost", "trace": [step, step, lost]},
            {"policy": "scripted", "status": "success", "trace": [step, step]},
        ]}]}

        self.assertTrue(difficult_mission(report, .04))
        data = observed_data([(21, report)])
        np.testing.assert_array_equal(data["episode"], [21, 21, 21, 21])
        np.testing.assert_array_equal(windows(data, [21], 2), [[0, 1], [2, 3]])

    def test_checkpoint_requires_prediction_gain_and_no_control_regression(self):
        base = {"successes": 4, "unsafe_steps": 0}
        improved = {"incumbent": base, "candidate": base}
        self.assertEqual(selection_reason([.02, .06], [.02, .05], [improved]), "promoted")
        self.assertEqual(selection_reason([.02, .06], [.02, .07], [improved]), "rollout_rmse_did_not_improve")
        self.assertEqual(selection_reason([.02, .06], [.02, float("nan")], [improved]), "nonfinite_rollout")
        for candidate in ({"successes": 3, "unsafe_steps": 0}, {"successes": 4, "unsafe_steps": 1}):
            with self.subTest(candidate=candidate):
                reason = selection_reason([.02, .06], [.02, .05], [{"incumbent": base, "candidate": candidate}])
                self.assertEqual(reason, "control_regression")
