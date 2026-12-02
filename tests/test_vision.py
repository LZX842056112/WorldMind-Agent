from contextlib import closing
import importlib.util
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from worldmind.agent import scripted
from worldmind.data import collect, load, windows
from worldmind.env import ArmEnv
from worldmind.mission import run_mission
from worldmind.model import load_model, train
from worldmind.run import run
from worldmind.vision import CubeNotVisible, RGBDObserver, cube_points


class ProjectionTests(unittest.TestCase):
    def test_back_projection_uses_color_and_metric_depth(self):
        rgb = np.zeros((2, 2, 3), np.uint8)
        rgb[0, 1] = [220, 120, 20]
        depth = np.full((2, 2), 2, np.float32)
        cloud = cube_points(rgb, depth, np.eye(3), np.array([1, 2, 3]), 90)
        np.testing.assert_allclose(cloud, [[2, 3, 1]], atol=1e-5)
        depth[0, 1] = np.nan
        self.assertEqual(cube_points(rgb, depth, np.eye(3), np.zeros(3), 90).shape, (0, 3))

    def test_old_checkpoint_keeps_state_observation(self):
        with tempfile.TemporaryDirectory() as temp:
            from worldmind.model import Dynamics
            path = Path(temp) / "old.pt"
            torch.save({"version": 3, "hidden": 8, "members": 1, "weights": Dynamics(8, 1).state_dict()}, path)
            self.assertEqual(load_model(path).observation, "state")


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo unavailable")
class VisionTests(unittest.TestCase):
    def test_initial_rgbd_position_and_visual_feedback(self):
        env = ArmEnv("push", "nominal")
        truth = env.reset(42)
        with closing(RGBDObserver(env)) as camera:
            sensed = camera.observe()
        np.testing.assert_allclose(sensed[10:13], truth[10:13], atol=.012)
        np.testing.assert_array_equal(sensed[13:17], [1., 0., 0., 0.])
        trace = run("grasp", "nominal", 42, policy="scripted", vision=True)
        self.assertTrue(trace["success"])
        self.assertEqual(trace["observation"], "rgbd-v1")
        self.assertLess(trace["localization_rmse_m"], .025)

    def test_invisible_cube_cannot_fall_back_to_simulator_position(self):
        env = ArmEnv("push", "nominal")
        env.reset(42)
        env.model.geom_rgba[env.cg] = [.5, .5, .5, 1.]
        with closing(RGBDObserver(env)) as camera, self.assertRaises(CubeNotVisible):
            camera.observe()

    def test_visual_recovery_keeps_the_camera_and_preserves_the_scene(self):
        class BiasedPrediction:
            observation = "rgbd-v1"

            def predict(self, states, actions):
                next_states = states.copy()
                next_states[:, 10] += .20
                return next_states, np.zeros(len(states)), np.zeros(len(states))

        with tempfile.TemporaryDirectory() as temp:
            report = run_mission(("push", "grasp"), memory_path=Path(temp) / "rgbd.sqlite3",
                                 policy="mpc", model=BiasedPrediction(), model_id="biased",
                                 max_steps=50, horizon=2, candidates=8, iterations=1)
        self.assertTrue(report["success"])
        for skill in report["skills"]:
            failed, recovered = skill["attempts"]
            self.assertEqual(failed["status"], "prediction_error")
            self.assertEqual(recovered["policy"], "scripted")
            self.assertEqual(recovered["observation"], "rgbd-v1")
            np.testing.assert_allclose(failed["trace"][0]["s"], recovered["trace"][0]["s"], atol=1e-6)
        push, grasp = report["skills"]
        estimated_cube = push["attempts"][-1]["trace"][-1]["ns"][10:12]
        self.assertEqual(grasp["attempts"][0]["trace"][0]["s"][23:25], estimated_cube)

    def test_rgbd_checkpoint_preserves_observation_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            collect(root / "data.npz", episodes=6, seed=42, max_steps=25, domain="nominal", vision=True)
            data = load(root / "data.npz")
            self.assertEqual(data["observation"].item(), "rgbd-v1")
            self.assertEqual(set(data["s"][data["episode"] == 0, 28]), {0., 1.})
            for window in windows(data, np.unique(data["episode"]), 3):
                self.assertEqual(len(set(data["s"][window, 28])), 1)
            train(root / "data.npz", root / "visual.pt", epochs=1, hidden=8, members=1, horizon=2)
            model = load_model(root / "visual.pt")
            self.assertEqual(model.observation, "rgbd-v1")
            result = run("push", "nominal", 42, policy="mpc", model=model,
                         max_steps=2, horizon=2, candidates=8, iterations=1)
            self.assertEqual(result["observation"], "rgbd-v1")
            self.assertTrue(np.isfinite(result["cube_prediction_error"]))
            for step in result["trace"]:
                proposal = scripted(np.asarray(step["s"], dtype=np.float32), step["phase"])
                self.assertLessEqual(float(np.max(np.abs(step["a"] - proposal))), .02001)


if __name__ == "__main__":
    unittest.main()

