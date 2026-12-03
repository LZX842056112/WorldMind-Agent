"""CHG-003 实时 3D 帧通道特征测试（新增；不删任何既有测试）。"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma.live_frame import FrameStore, LiveFrameChannel  # noqa: E402


class _FakeSim:
    """最小仿真替身：tick 只拷贝这些数组，不会触发真实渲染线程。"""

    def __init__(self, t: float = 0.0):
        class _Data:
            pass
        self.data = _Data()
        self.data.time = t
        self.data.qpos = np.zeros(10)
        self.data.qvel = np.zeros(10)
        self.data.ctrl = np.zeros(3)
        self.data.eq_active = np.zeros(3, dtype=int)
        self.model = object()


class TestFrameStore(unittest.TestCase):
    def test_put_get_clear_and_stats(self):
        s = FrameStore()
        self.assertIsNone(s.get())
        payload = b"\xff\xd8fake-jpeg\xff\xd9"
        s.put(payload)
        self.assertEqual(s.get(), payload)
        # bytes 本身不可变；返回同一对象不会造成外部改写（无需深拷贝）
        st = s.stats()
        self.assertEqual(st["frames"], 1)
        self.assertEqual(st["sequence"], 1)
        self.assertTrue(st["has_frame"])
        s.clear()
        self.assertIsNone(s.get())
        self.assertFalse(s.stats()["has_frame"])

    def test_error_counter(self):
        s = FrameStore()
        s.note_error()
        s.note_error()
        self.assertEqual(s.stats()["errors"], 2)


class TestLiveFrameChannel(unittest.TestCase):
    def test_disabled_channel_never_starts_renderer(self):
        """--no-dashboard 传 None store：不得启动渲染线程、不得写帧。"""
        ch = LiveFrameChannel(None)
        self.assertFalse(ch.enabled)
        ch.tick(_FakeSim(0.5))
        self.assertIsNone(ch._thread)
        self.assertIsNone(ch._pending)
        ch.close()
        self.assertIsNone(ch._thread)

    def test_sampling_throttled_by_sim_time(self):
        """按仿真时间 0.1 s 采样：0.00 / 0.05 / 0.11 → 2 次（不启渲染线程）。"""
        store = FrameStore()
        ch = LiveFrameChannel(store, fps=10.0)
        ch._stop.set()        # 阻止真实 GPU 线程；只验证主线程的采样节流
        sim = _FakeSim(0.0)
        for t in (0.0, 0.05, 0.11):
            sim.data.time = t
            ch.tick(sim)
        self.assertAlmostEqual(ch._last_t, 0.11)
        self.assertIsNotNone(ch._pending)
        self.assertEqual(store.stats()["frames"], 0)   # 渲染在后台，不在 tick
        ch.close()

    def test_tick_exception_is_silent_and_counted(self):
        store = FrameStore()
        ch = LiveFrameChannel(store)
        sim = _FakeSim(0.0)

        class BrokenData:
            @property
            def time(self):
                return 0.0

            @property
            def qpos(self):
                raise RuntimeError("copy failed")

        sim.data = BrokenData()
        ch.tick(sim)          # 必须不抛异常
        self.assertEqual(store.stats()["errors"], 1)
        ch.close()

    def test_close_is_idempotent(self):
        ch = LiveFrameChannel(FrameStore())
        ch.close()
        ch.close()
        self.assertFalse(ch.enabled)


class TestForceTick(unittest.TestCase):
    """CHG-005：待机期 `tick(sim, force=True)` 必须绕过节流持续出帧。"""

    def test_force_tick_bypasses_sim_time_throttle(self):
        store = FrameStore()
        ch = LiveFrameChannel(store, fps=10.0)
        ch._stop.set()          # 阻止真实 GPU 线程；只验证主线程采样节流
        sim = _FakeSim(0.0)

        ch.tick(sim)
        self.assertIsNotNone(ch._pending, "首次采样应入队")
        ch._pending = None
        ch.tick(sim)
        self.assertIsNone(ch._pending, "仿真时间未变时按原逻辑节流（不重复采样）")

        ch.tick(sim, force=True)
        self.assertIsNotNone(ch._pending, "force=True 必须绕过节流（待机期出帧）")
        self.assertEqual(store.stats()["frames"], 0, "渲染仍在后台线程，不在 tick 内")
        ch.close()

    def test_force_tick_keeps_advancing_throttle_clock(self):
        ch = LiveFrameChannel(FrameStore(), fps=10.0)
        ch._stop.set()
        sim = _FakeSim(0.0)
        ch.tick(sim, force=True)
        self.assertAlmostEqual(ch._last_t, 0.0)
        ch._pending = None
        sim.data.time = 0.04
        ch.tick(sim)            # 0.04 - 0.0 < 0.1 → 被节流
        self.assertIsNone(ch._pending)
        sim.data.time = 0.11
        ch.tick(sim)            # 跨过 0.1 s → 正常采样
        self.assertIsNotNone(ch._pending)
        ch.close()

    def test_reset_allows_immediate_sampling(self):
        ch = LiveFrameChannel(FrameStore(), fps=10.0)
        ch._stop.set()
        sim = _FakeSim(0.0)
        ch.tick(sim)
        ch._pending = None
        ch.reset()
        ch.tick(sim)
        self.assertIsNotNone(ch._pending, "reset() 后应立即允许新一帧采样")
        ch.close()


if __name__ == "__main__":
    unittest.main()
