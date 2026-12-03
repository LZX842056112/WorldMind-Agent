import importlib.util
import unittest

import numpy as np

from worldmind.workcell import run_workcell


@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo unavailable")
class WorkcellTests(unittest.TestCase):
    def test_one_scene_pushes_stacks_and_sorts(self):
        report = run_workcell(seed=42)
        steps = report["skills"]
        self.assertTrue(report["success"], [s["stop_reason"] for s in steps])
        self.assertEqual(
            [(s["task"], s["target"]) for s in steps],
            [("push", "orange"), ("stack", "green"), ("sort", "fruit_apple"), ("sort", "fruit_plum")],
        )
        self.assertEqual([step["bin"] for step in steps[2:]], ["apple", "plum"])
        self.assertLess(report["positions_m"]["fruit_apple"][1], .14)
        self.assertGreater(report["positions_m"]["fruit_plum"][1], .16)
        self.assertTrue(all(before["end_time_s"] == after["start_time_s"]
                            for before, after in zip(steps, steps[1:])))
        orange = np.array(report["positions_m"]["orange"])
        green = np.array(report["positions_m"]["green"])
        self.assertGreater(orange[0], .09)
        self.assertLess(np.linalg.norm(orange[:2] - green[:2]), .02)
        self.assertAlmostEqual(green[2] - orange[2], .05, delta=.006)
        self.assertEqual(report["unsafe_steps"], 0)
        self.assertEqual(report["extra_contact_steps"], 0)


if __name__ == "__main__":
    unittest.main()
