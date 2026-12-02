from pathlib import Path
import importlib.util
import tempfile
import unittest

import numpy as np

from worldmind.experience import context_similarity
from worldmind.mission import run_mission
from worldmind.run import run
from worldmind.identify import NOMINAL_PARAMETERS


class ObservationMatchTests(unittest.TestCase):
    def test_requires_similar_geometry_and_physical_belief(self):
        observed = {"geometry": [0.] * 11, "belief": [.98, .02], "updates": 5}
        self.assertIsNotNone(context_similarity(observed, observed))
        shifted = observed["geometry"].copy()
        shifted[5] += .03
        self.assertIsNone(context_similarity(observed, {**observed, "geometry": shifted}))
        self.assertIsNone(context_similarity(observed, {**observed, "belief": [.02, .98]}))
        self.assertIsNone(context_similarity(observed, {**observed, "updates": 2}))


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo unavailable")
class OnlineIdentificationTests(unittest.TestCase):
    def test_no_contact_keeps_the_nominal_prior_and_hides_truth(self):
        trial = run("push", "ood", 9100, max_steps=1, parameter_mode="online")
        self.assertEqual(trial["observation"], "rgbd-v1")
        self.assertEqual(trial["parameter_mode"], "online")
        self.assertEqual(trial["parameter_estimate"]["updates"], 0)
        np.testing.assert_allclose(trial["trace"][0]["s"][26:28], NOMINAL_PARAMETERS)
        np.testing.assert_allclose(trial["trace"][0]["ns"][26:28], NOMINAL_PARAMETERS)
        self.assertNotAlmostEqual(trial["mass"], NOMINAL_PARAMETERS[0])

    def test_fixed_nominal_mode_does_not_use_scene_parameters(self):
        trial = run("push", "ood", 9100, max_steps=16, parameter_mode="nominal")
        for row in trial["trace"]:
            np.testing.assert_allclose(row["s"][26:28], NOMINAL_PARAMETERS)
            np.testing.assert_allclose(row["ns"][26:28], NOMINAL_PARAMETERS)

    def test_mission_carries_visual_estimates_to_the_next_skill(self):
        with tempfile.TemporaryDirectory() as temp:
            trial = run_mission(("push","grasp"), memory_path=Path(temp)/"trial.sqlite3",
                                domain="nominal", max_steps=45, parameter_mode="online")
        self.assertTrue(trial["success"])
        push, grasp = [s["attempts"][0] for s in trial["skills"]]
        self.assertGreater(push["parameter_estimate"]["updates"], 0)
        np.testing.assert_allclose(
            grasp["trace"][0]["s"][26:28],
            [push["parameter_estimate"]["mass_kg"], push["parameter_estimate"]["friction"]],
            atol=1e-6,
        )
        self.assertGreaterEqual(grasp["parameter_estimate"]["updates"], push["parameter_estimate"]["updates"])


    def test_online_memory_requires_evidence_in_the_current_scene(self):
        class OffsetVisualModel:
            observation = "rgbd-v1"

            def predict(self, states, actions):
                prediction = states.copy()
                prediction[:, 10] += .20
                return prediction, np.zeros(len(states)), np.zeros(len(states))

        with tempfile.TemporaryDirectory() as temp:
            settings = {"memory_path": Path(temp) / "experience.sqlite3", "domain": "nominal",
                        "parameter_mode": "online", "seed": 42, "max_steps": 45,
                        "model": OffsetVisualModel(), "model_id": "offset-visual",
                        "horizon": 2, "candidates": 8, "iterations": 2}
            first = run_mission(("push", "grasp"), policy="mpc", **settings)
            second = run_mission(("push", "grasp"), policy="auto", **settings)

        self.assertTrue(first["success"] and second["success"])
        push, grasp = second["skills"]
        self.assertIsNone(push["memory_match"])
        self.assertEqual(len(push["attempts"]), 2)
        self.assertIsNotNone(grasp["memory_match"])
        self.assertEqual(grasp["memory_match"]["run_id"], first["run_id"])
        self.assertEqual(grasp["memory_match"]["source"], "rgbd_observation")
        self.assertEqual([row["policy"] for row in grasp["attempts"]], ["scripted"])
        self.assertTrue(first["skills"][1]["attempts"][1]["success"])


if __name__ == "__main__":
    unittest.main()

