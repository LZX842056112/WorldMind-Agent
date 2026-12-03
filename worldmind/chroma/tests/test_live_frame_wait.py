"""Worker mailbox waits and model ownership, without a GPU context."""

from __future__ import annotations

import queue
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mujoco
import numpy as np

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma.live_frame import FrameStore, LiveFrameChannel


class TestWorkerMailbox(unittest.TestCase):
    def setUp(self):
        self.renders = queue.Queue()
        self.waits = queue.Queue()
        self.closed = queue.Queue()
        self.manual_wake = False
        original_wait = threading.Condition.wait
        owner = self

        def observe_wait(condition, timeout=None):
            if threading.current_thread().name == "live-frame-renderer":
                owner.waits.put((timeout, owner.store.stats()["frames"]))
                if owner.manual_wake:
                    return original_wait(condition)
            return original_wait(condition, timeout)

        class Renderer:
            def __init__(self, model, **kwargs):
                self.model = model

            def update_scene(self, data, camera):
                self.values = tuple(array.copy() for array in
                                    (data.qpos, data.qvel, data.ctrl, data.eq_active))

            def render(self):
                owner.renders.put((self.model, self.values))
                return np.zeros((2, 2, 3), dtype=np.uint8)

            def close(self):
                owner.closed.put(self.model)

        self.enterContext(patch.object(threading.Condition, "wait", observe_wait))
        self.enterContext(patch.object(mujoco, "Renderer", Renderer))
        self.enterContext(patch.object(mujoco, "MjData", lambda model: self.data()))
        self.enterContext(patch.object(mujoco, "mj_forward", lambda model, data: None))
        self.store = FrameStore()
        self.channel = LiveFrameChannel(self.store)
        self.addCleanup(self.channel.close)

    @staticmethod
    def data():
        return SimpleNamespace(time=0.0, qpos=np.zeros(2), qvel=np.zeros(2),
                               ctrl=np.zeros(1), eq_active=np.zeros(1, dtype=int))

    def sim(self, value=0.0):
        data = self.data()
        data.qpos[:] = value
        return SimpleNamespace(model=object(), data=data)

    def next_wait(self, after_frames=0):
        while True:
            timeout, frames = self.waits.get(timeout=2)
            if frames >= after_frames:
                return timeout

    def test_empty_mailbox_has_no_periodic_wake_and_wakes_on_tick_and_close(self):
        sim = self.sim(1)
        self.channel.tick(sim, force=True)
        self.assertEqual(self.renders.get(timeout=2)[1][0].tolist(), [1, 1])
        self.assertIsNone(self.next_wait(after_frames=1), "an empty mailbox must wait without a timer")
        self.assertTrue(self.waits.empty())

        sim.data.qpos[:] = 2
        self.channel.tick(sim, force=True)
        self.assertEqual(self.renders.get(timeout=2)[1][0].tolist(), [2, 2])
        # After the second render, the worker returns to its indefinite idle wait.
        self.assertIsNone(self.next_wait(after_frames=2))
        thread = self.channel._thread
        self.channel.close()
        self.assertFalse(thread.is_alive())
        self.assertIs(self.closed.get(timeout=2), sim.model)
        self.assertEqual(self.store.stats()["frames"], 2)
        self.assertEqual(self.store.stats()["errors"], 0)
        self.assertTrue(self.renders.empty())

    def test_buffered_work_waits_until_deadline_and_keeps_latest_owned_arrays(self):
        clock = [1000.0]
        self.enterContext(patch("worldmind.chroma.live_frame.time.monotonic", lambda: clock[0]))
        # The fake clock advances only when this test explicitly wakes the worker.
        self.manual_wake = True
        sim = self.sim(1)
        self.channel._ensure_worker(sim.model)
        self.assertIsNone(self.next_wait())
        self.channel._last_render_wall = 1000.0
        self.channel.tick(sim, force=True)
        self.assertAlmostEqual(self.next_wait(), 0.1)
        sim.data.qpos[:] = 2
        sim.data.qvel[:] = 3
        sim.data.ctrl[:] = 4
        sim.data.eq_active[:] = 1
        self.channel.tick(sim, force=True)
        # Replacing buffered work must preserve the original deadline wait.
        self.assertTrue(self.waits.empty())
        for name in ("qpos", "qvel", "ctrl", "eq_active"):
            getattr(sim.data, name)[:] = 9
        self.assertTrue(self.renders.empty())
        clock[0] = 1001.0
        # A spurious wake must recheck the deadline and consume the latest snapshot.
        with self.channel._condition:
            self.channel._condition.notify_all()
        _, arrays = self.renders.get(timeout=2)
        self.assertEqual([a.tolist() for a in arrays], [[2, 2], [3, 3], [4], [1]])
        self.assertIsNone(self.next_wait(after_frames=1))
        self.assertTrue(self.renders.empty())

    def test_model_change_discards_old_buffer_and_preserves_frame_sequence(self):
        old = self.sim(1)
        self.channel.tick(old, force=True)
        self.assertIs(self.renders.get(timeout=2)[0], old.model)
        self.assertIsNone(self.next_wait(after_frames=1))
        self.channel.tick(old, force=True)
        self.assertGreater(self.next_wait(after_frames=1), 0)
        new = self.sim(8)
        self.channel.tick(new, force=True)
        self.assertIs(self.closed.get(timeout=2), old.model)
        model, arrays = self.renders.get(timeout=2)
        self.assertIs(model, new.model)
        self.assertEqual(arrays[0].tolist(), [8, 8])
        self.assertIsNone(self.next_wait(after_frames=2))
        self.assertTrue(self.renders.empty())
        self.assertEqual(self.store.stats()["sequence"], 2)
        self.assertEqual(self.store.stats()["errors"], 0)


if __name__ == "__main__":
    unittest.main()
