"""Regression coverage for session, recording, frame, and snapshot behavior."""

from __future__ import annotations

import contextlib
import io
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma import dashboard
from worldmind.chroma import events
from worldmind.chroma import main
from worldmind.chroma.config import load_config
from worldmind.chroma.errors import ErrCode, fail, ok
from worldmind.chroma.live_frame import FrameStore
from worldmind.chroma.recorder import RecorderHandle, finalize_gif
from worldmind.chroma.stats import SortStats


class TestStartupDependencies(unittest.TestCase):
    def test_missing_mujoco_reports_fatal_dependency_error(self):
        command = """
import runpy
import sys

sys.modules["mujoco"] = None
runpy.run_module("worldmind.chroma.main", run_name="__main__")
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", command],
            cwd=SRC.parents[1],
            capture_output=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            timeout=15,
        )

        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("[FATAL][E_DEPENDENCY_MISSING][1002]", result.stdout)
        self.assertNotIn("Traceback", result.stderr)

    def test_startup_does_not_import_trimesh(self):
        original_import = __import__

        def check_import(name, *args, **kwargs):
            self.assertNotEqual(name, "trimesh")
            return original_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=check_import):
            result = main.precheck_deps()

        self.assertTrue(result.ok, result.message)


class TestSessionFallbacks(unittest.TestCase):
    def setUp(self):
        cfg = load_config().data
        run_dir = self.enterContext(tempfile.TemporaryDirectory())
        cfg.output_path = Path(run_dir)
        self.cfg = cfg
        self.enterContext(patch.object(main, "load_config", return_value=ok(cfg)))
        self.enterContext(patch.object(main, "_versions", return_value={}))
        self.enterContext(patch.object(main.md, "distributions", return_value=[]))
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def _fake_dashboard(self, actions):
        self.enterContext(patch.object(
            dashboard.DashboardServer, "start",
            return_value=ok(SimpleNamespace(port=self.cfg.dashboard.port))))
        self.enterContext(patch.object(dashboard.DashboardServer, "stop",
                                       return_value=ok(None)))
        self.enterContext(patch.object(main, "_make_channel", return_value=None))
        self.enterContext(patch.object(main.time, "sleep"))
        self.enterContext(patch.object(events.ControlQueue, "wait_for_start",
                                       autospec=True, side_effect=actions))

    def test_dashboard_failure_does_not_pass_a_frame_store_to_sort(self):
        with patch.object(dashboard.DashboardServer, "start",
                          return_value=fail(ErrCode.E_RENDER_INIT, "bind failed")):
            with patch.object(main, "run_sort",
                              return_value=ok(SortStats.from_records([]))) as run_sort:
                self.assertEqual(main.main(["--no-record"]), 0)
        self.assertIsNone(run_sort.call_args.kwargs.get("frame_store"))
        self.assertIsNone(run_sort.call_args.kwargs.get("frame_channel"))

    def test_missing_encoder_skips_capture_and_records_degradation(self):
        missing_encoder = ok({"mujoco": True, "imageio": False})
        stats = SortStats.from_records([])
        with patch.object(main, "precheck_deps", return_value=missing_encoder):
            with patch.object(main, "start_recording", wraps=main.start_recording) as start:
                with patch.object(main, "run_sort", return_value=ok(stats)) as run_sort:
                    self.assertEqual(main.main(["--no-dashboard"]), 0)
        start.assert_not_called()
        self.assertIsNone(run_sort.call_args.args[2])
        self.assertTrue(stats.recording["requested"])
        self.assertEqual(stats.recording["status"], "degraded")
        self.assertEqual(stats.recording["code"], ErrCode.E_DEPENDENCY_MISSING)

    def test_failed_sort_closes_the_renderer(self):
        renderer = Mock()
        handle = RecorderHandle(self.cfg.recording, max_frames=1, renderer=renderer)
        with patch.object(main, "start_recording", return_value=ok(handle)):
            with patch.object(main, "run_sort",
                              return_value=fail(ErrCode.E_SCENE_BUILD, "sort failed")):
                self.assertEqual(main.main(["--no-dashboard"]), 2)
        renderer.close.assert_called_once()
        self.assertIsNone(handle.renderer)

    def test_idle_layout_is_saved_only_once(self):
        self._fake_dashboard(["stop"])
        with patch.object(main, "write_json_atomic", wraps=main.write_json_atomic) as write:
            self.assertEqual(main.main(["--no-record"]), 0)
        write.assert_called_once()
        self.assertTrue((self.cfg.output_path / "initial_state.json").is_file())

    def test_preparing_the_next_round_does_not_accept_an_extra_start(self):
        wait_for_start = events.ControlQueue.wait_for_start
        commands = iter(("START", "START", "STOP"))

        def send_and_wait(controls, timeout=None, tick=None):
            accepted = controls.submit(next(commands), controls.token)
            self.assertTrue(accepted.ok, accepted.message)
            return wait_for_start(controls, timeout, tick)

        self._fake_dashboard(send_and_wait)
        run_sort = self.enterContext(patch.object(
            main, "run_sort", side_effect=lambda *args, **kwargs: ok(SortStats.from_records([]))))
        prepare = main._prepare_scene
        extra_start = []

        def try_start_after_preparation(cfg, out_dir, bus, controls, gate, **options):
            result = prepare(cfg, out_dir, bus, controls, gate, **options)
            if run_sort.call_count == 1:
                extra_start.append(controls.submit("START", controls.token))
            return result

        with patch.object(main, "_prepare_scene", side_effect=try_start_after_preparation):
            self.assertEqual(main.main(["--no-record"]), 0)
        self.assertEqual(run_sort.call_count, 2)
        self.assertEqual(len(extra_start), 1)
        self.assertFalse(extra_start[0].ok)

    def test_rejected_move_does_not_reuse_the_finished_scene(self):
        self._fake_dashboard(["start", "layout", "start", "stop"])
        self.enterContext(patch.object(events.ControlQueue, "take_layout",
                                       return_value=("move", "apple-01", 0.0, 0.0)))
        self.enterContext(patch.object(main, "apply_move",
                                       return_value=fail(ErrCode.E_CONFIG_INVALID, "too close")))
        reset_arm = self.enterContext(patch.object(main, "reset_arm"))
        with patch.object(main, "run_sort",
                          side_effect=lambda *args, **kwargs: ok(SortStats.from_records([]))) as run_sort:
            self.assertEqual(main.main(["--no-record"]), 0)
        reset_arm.assert_not_called()
        self.assertEqual(run_sort.call_count, 2)
        first, second = run_sort.call_args_list
        self.assertIsNot(first.args[1], second.args[1])


class TestRecordingCleanup(unittest.TestCase):
    def test_missing_encoder_releases_renderer_in_finalize(self):
        renderer = Mock()
        cfg = load_config().data
        handle = RecorderHandle(cfg.recording, max_frames=1, renderer=renderer)
        with patch.dict(sys.modules, {"imageio": None}):
            result = finalize_gif(handle, Path("unused.gif"))
        self.assertEqual(result.code, ErrCode.E_DEPENDENCY_MISSING)
        renderer.close.assert_called_once()
        self.assertIsNone(handle.renderer)


class TestDashboardSnapshots(unittest.TestCase):
    def test_each_snapshot_field_is_copied_once(self):
        from copy import deepcopy

        bus = events.EventBus()
        bus.publish_attempt({"attempt_no": 1, "ok": True}, {"timing": {"count": 1}})
        copy_field = Mock(wraps=deepcopy)
        with patch.object(events, "copy", SimpleNamespace(deepcopy=copy_field)):
            snapshot = bus.snapshot()
        self.assertEqual(copy_field.call_count, 5)
        snapshot["stats"]["timing"]["count"] = 7
        snapshot["recent_attempts"][0]["ok"] = False
        fresh = bus.snapshot()
        self.assertEqual(fresh["stats"]["timing"]["count"], 1)
        self.assertTrue(fresh["recent_attempts"][0]["ok"])

    def test_frame_bytes_and_sequence_are_read_together(self):
        store = FrameStore()
        store.put(b"one")
        self.assertEqual(store.latest(), (b"one", 1))
        self.assertEqual(store.latest(), (b"one", 1))
        store.put(b"two")
        self.assertEqual(store.latest(), (b"two", 2))
