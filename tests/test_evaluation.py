from contextlib import closing
import sqlite3
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from worldmind.evaluation import evaluate_memory


class MemoryEvaluationTests(unittest.TestCase):
    def test_each_auto_trial_starts_from_the_same_reference_database(self):
        reference_scenes = [("random", 3), ("ood", 3)]

        def simulate(plan, *, memory_path, domain, seed, policy, **kwargs):
            self.assertEqual(plan, ("push", "grasp"))
            self.assertEqual(kwargs["parameter_mode"], "online")
            with closing(sqlite3.connect(memory_path)) as db, db:
                db.execute("CREATE TABLE IF NOT EXISTS scenes (domain TEXT, seed INTEGER)")
                if policy == "auto":
                    rows = db.execute("SELECT domain, seed FROM scenes ORDER BY rowid").fetchall()
                    self.assertEqual(rows, reference_scenes)
                db.execute("INSERT INTO scenes VALUES (?, ?)", (domain, seed))
            attempt = {"policy": "mpc", "status": "success", "steps": 12, "unsafe_steps": 0}
            return {"run_id": f"{domain}/{seed}/{policy}", "success": True, "skills": [
                {"task": "push", "attempts": [attempt], "memory_match": None},
                {"task": "grasp", "attempts": [attempt], "memory_match": None},
            ]}

        with patch("worldmind.evaluation.run_mission", side_effect=simulate):
            result = evaluate_memory(SimpleNamespace(observation="rgbd-v1"), "test-checkpoint",
                                     reference_seeds=range(3, 4), test_seeds=range(10, 12))

        self.assertEqual([(row["domain"], row["seed"]) for row in result["trials"]],
                         [("random", 10), ("random", 11), ("ood", 10), ("ood", 11)])
        self.assertEqual(result["summary"][0]["auto"]["successes"], 2)
        self.assertEqual(result["summary"][0]["auto"]["steps"], 48)
