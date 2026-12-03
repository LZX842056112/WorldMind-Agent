"""Regression checks for optional dashboard work and simulation snapshots."""

from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma import controller_motion
from worldmind.chroma import main
from worldmind.chroma import sorter
from worldmind.chroma.config import load_config
from worldmind.chroma.events import ControlQueue, EventBus, StepGate
from worldmind.chroma.live_frame import FrameStore, LiveFrameChannel
from worldmind.chroma.scene import build_scene, reset_simulation
from worldmind.chroma.stats import SortStats


class TestOptionalDashboardWork(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config().data
        self.cfg.generation.randomize_seed = False
        self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_prepare_only_attaches_gate_to_enabled_controls(self):
        for mode in ("disabled", "failed_start", "enabled"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                bus = EventBus(enabled=mode != "disabled")
                gate = StepGate()
                controls = ControlQueue(bus, gate, "test", enabled=mode != "disabled")
                if mode == "failed_start":
                    bus.disable()
                    controls.disable()
                prep = main._prepare_scene(self.cfg, Path(directory), bus, controls, gate)
                self.assertIsNone(prep.exit_code)
                if mode == "enabled":
                    self.assertIs(prep.sim.step_gate, gate)
                else:
                    self.assertIsNone(prep.sim.step_gate)

    def test_partial_stats_are_only_built_for_enabled_bus(self):
        for mode in ("absent", "disabled", "enabled"):
            with self.subTest(mode=mode):
                sim = reset_simulation(build_scene(self.cfg, seed=4).data, self.cfg).data
                sim.bundle.fruits = sim.bundle.fruits[:1]
                bus = None if mode == "absent" else EventBus(enabled=mode == "enabled")
                with patch.object(SortStats, "from_records", wraps=SortStats.from_records) as aggregate:
                    result = sorter.run_sort(self.cfg, sim, None, bus=bus)
                self.assertTrue(result.ok)
                self.assertEqual(len(result.data.attempts), 1)
                self.assertEqual(result.data.successes, 1)
                self.assertEqual(aggregate.call_count, 2 if mode == "enabled" else 1)
                if mode == "enabled":
                    self.assertEqual(bus.snapshot()["stats"]["successes"], 1)


class TestSimulationUpdates(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config().data
        self.sim = reset_simulation(build_scene(self.cfg, seed=4).data, self.cfg).data

    def test_reset_arm_updates_kinematics_once_after_all_joint_changes(self):
        sim = self.sim
        sim.data.qpos[list(sim.finger_qadr.values())] = 0.005
        sim.data.qvel[:] = 1.0
        sim.data.ctrl[:] = 1.0
        sim.data.eq_active[:] = 1
        with patch.object(controller_motion.mujoco, "mj_forward",
                          wraps=controller_motion.mujoco.mj_forward) as forward:
            controller_motion.reset_arm(sim)
        self.assertEqual(forward.call_count, 1)
        for name, value in controller_motion.NEUTRAL_POSE.items():
            qadr, vadr = controller_motion._joint_addr(sim, name)
            self.assertEqual(sim.data.qpos[qadr], value)
            self.assertEqual(sim.data.qvel[vadr], 0.0)
            self.assertEqual(sim.data.ctrl[sim.actuator_ids[name]], 0.0)
        self.assertTrue(np.all(sim.data.qpos[list(sim.finger_qadr.values())] == 0))
        self.assertTrue(np.all(sim.data.eq_active == 0))

    def test_frame_snapshot_remains_independent_of_simulation_arrays(self):
        channel = LiveFrameChannel(FrameStore())
        channel._stop.set()
        try:
            channel.tick(self.sim)
            snapshot = channel._pending
            self.assertEqual(len(snapshot), 4)
            for copied, name in zip(snapshot, ("qpos", "qvel", "ctrl", "eq_active")):
                source = getattr(self.sim.data, name)
                before = source.copy()
                self.assertTrue(copied.flags.owndata)
                self.assertFalse(np.shares_memory(source, copied))
                source[:] = 9
                np.testing.assert_array_equal(copied, before)
        finally:
            channel.close()


if __name__ == "__main__":
    unittest.main()
