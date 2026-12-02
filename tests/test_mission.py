from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
import importlib.util
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Thread
import unittest

import numpy as np

from worldmind.language import decode_tool_plan, ollama_plan, parse_instruction
from worldmind.mission import run_mission


class LanguageTests(unittest.TestCase):
    def test_ordered_chinese_and_english_tasks(self):
        self.assertEqual(parse_instruction("请先把立方体推到目标区域，再抓取并抬起它。"), ("push", "grasp"))
        self.assertEqual(parse_instruction("Push the cube to the goal, then lift it."), ("push", "grasp"))

    def test_unsupported_instruction_and_order_are_rejected(self):
        for instruction in ("不要推动立方体", "抓取立方体，然后推动立方体", "推动立方体到另一个房间", "推动立方体，再起飞"):
            with self.subTest(instruction=instruction), self.assertRaises(ValueError):
                parse_instruction(instruction)

    def test_ollama_tool_result_must_match_the_skill_registry(self):
        call = {"function": {"name": "plan_manipulation", "arguments": {"steps": ["push", "grasp"]}}}
        self.assertEqual(decode_tool_plan({"message": {"tool_calls": [call]}}), ("push", "grasp"))
        for calls in ([], [call, call], [{"function": {"name": "unknown", "arguments": {}}}],
                      [{"function": {**call["function"], "arguments": {"steps": ["push"], "target": [1, 2, 3]}}}],
                      [{"function": {**call["function"], "arguments": {"steps": ["push", "fly"]}}}]):
            with self.subTest(calls=calls), self.assertRaises(ValueError):
                decode_tool_plan({"message": {"tool_calls": calls}})


    def test_ollama_tool_validation_and_structured_output(self):
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                seen.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
                if "format" in seen[-1][1]:
                    message = {"content": json.dumps({"steps": ["push", "grasp"]})}
                else:
                    message = {"tool_calls": [
                        {"function": {"name": "plan_manipulation", "arguments": {"steps": ["push"]}}}
                    ]}
                content = json.dumps({"message": message}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(content)))
                self.end_headers()
                self.wfile.write(content)

            def log_message(self, *args):
                pass

        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
            worker.start()
            try:
                with self.assertRaisesRegex(ValueError, "omits or changes"):
                    ollama_plan("push the cube, then grasp it", "test-model", port=server.server_port)
                result = ollama_plan("push the cube, then grasp it", "test-model", port=server.server_port,
                                     output_format="json")
                self.assertEqual(result, ("push", "grasp"))
            finally:
                server.shutdown()
                worker.join(3)

        path, request = seen[0]
        self.assertIn("format", seen[1][1])
        self.assertNotIn("tools", seen[1][1])
        self.assertEqual(path, "/api/chat")
        self.assertEqual(request["options"]["num_gpu"], 0)
        self.assertEqual(request["tools"][0]["function"]["name"], "plan_manipulation")



@unittest.skipUnless(importlib.util.find_spec("mujoco"), "MuJoCo unavailable")
class MissionTests(unittest.TestCase):
    def test_grasp_starts_from_the_completed_push_state(self):
        with tempfile.TemporaryDirectory() as temp:
            result = run_mission(("push", "grasp"), memory_path=Path(temp) / "experience.sqlite3")

        self.assertTrue(result["success"])
        push, grasp = result["skills"]
        push_final = push["attempts"][0]["trace"][-1]["ns"]
        grasp_start = grasp["attempts"][0]["trace"][0]["s"]
        np.testing.assert_array_equal(push_final[:23], grasp_start[:23])
        np.testing.assert_allclose(grasp_start[23:25], push_final[10:12])
        self.assertEqual(grasp_start[28], 1)

    def test_lift_retains_contact_in_a_low_friction_scene(self):
        with tempfile.TemporaryDirectory() as temp:
            report = run_mission(("push", "grasp"), memory_path=Path(temp) / "experience.sqlite3",
                                 domain="ood", seed=12502, parameter_mode="online", max_steps=60)

        grasp = report["skills"][1]["attempts"][0]
        self.assertTrue(grasp["success"])
        lift = [row for row in grasp["trace"] if row["phase"] == "lift"]
        self.assertTrue(lift and all(row["info"]["bilateral"] for row in lift))
        self.assertEqual(grasp["unsafe_steps"], 0)

    def test_excess_error_replans_and_memory_guides_a_later_mission(self):
        class OffsetPrediction:
            def predict(self, states, actions):
                prediction = states.copy()
                prediction[:, 10] += .20
                return prediction, np.zeros(len(states)), np.zeros(len(states))

        settings = {"model": OffsetPrediction(), "model_id": "offset-test", "max_steps": 60,
                    "horizon": 2, "candidates": 8, "iterations": 2}
        with tempfile.TemporaryDirectory() as temp:
            database = Path(temp) / "experience.sqlite3"
            first = run_mission(("push",), memory_path=database, policy="mpc", **settings)
            later = run_mission(("push",), memory_path=database, policy="auto", **settings)
            changed_limit = run_mission(("push",), memory_path=database, policy="auto",
                                        prediction_error_limit=.50, recover=False, **settings)
            with closing(sqlite3.connect(database)) as db:
                count = db.execute("SELECT count(*) FROM attempts").fetchone()[0]

        self.assertTrue(first["success"])
        failed, recovered = first["skills"][0]["attempts"]
        self.assertEqual(failed["status"], "prediction_error")
        self.assertEqual(failed["steps"], 2)
        self.assertGreater(failed["reflection"]["error_m"], .04)
        self.assertEqual(recovered["policy"], "scripted")
        self.assertTrue(recovered["success"])
        np.testing.assert_array_equal(failed["trace"][0]["s"], recovered["trace"][0]["s"])
        self.assertEqual(later["skills"][0]["attempts"][0]["policy"], "scripted")
        self.assertEqual(later["skills"][0]["memory_match"]["run_id"], first["run_id"])
        self.assertIsNone(changed_limit["skills"][0]["memory_match"])
        self.assertEqual(changed_limit["skills"][0]["attempts"][0]["policy"], "mpc")
        self.assertEqual(count, 4)

    def test_failed_push_does_not_start_grasp(self):
        with tempfile.TemporaryDirectory() as temp:
            result = run_mission(("push", "grasp"), memory_path=Path(temp) / "experience.sqlite3", max_steps=1)
        self.assertFalse(result["success"])
        self.assertEqual([skill["task"] for skill in result["skills"]], ["push"])
        self.assertEqual(result["skills"][0]["attempts"][0]["status"], "timeout")


if __name__ == "__main__":
    unittest.main()

