"""CHG-006：布局约束、失败状态和配置迁移回归。"""

from __future__ import annotations

import json
import math
import sys
import unittest
from copy import deepcopy
from functools import partial
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1]

import mujoco
import numpy as np

from worldmind.chroma.config import _DEFAULTS, _validate_config, load_config
from worldmind.chroma.errors import ErrCode
from worldmind.chroma.io_utils import write_json_atomic
from worldmind.chroma.scene import apply_move, apply_random_layout, build_scene, reset_simulation


class TestLayoutConstraints(unittest.TestCase):
    def test_seed_four_satisfies_constraints_and_repeats(self):
        cfg = load_config().data
        first = build_scene(cfg, seed=4)
        second = build_scene(cfg, seed=4)
        self.assertTrue(first.ok, first.message)
        self.assertTrue(second.ok, second.message)
        self.assertEqual(len(first.data.fruits), 16)
        self.assertEqual(first.data.initial_state, second.data.initial_state)
        spawn = cfg.spawn_area
        for fruit in first.data.fruits:
            x, y, _ = fruit.initial_pos
            self.assertLessEqual(spawn.x[0], x)
            self.assertLessEqual(x, spawn.x[1])
            self.assertLessEqual(spawn.y[0], y)
            self.assertLessEqual(y, spawn.y[1])
            self.assertGreaterEqual(math.hypot(x, y), cfg.generation.min_radius)
        for left, right in combinations(first.data.fruits, 2):
            distance = math.dist(left.initial_pos[:2], right.initial_pos[:2])
            self.assertGreaterEqual(distance, cfg.generation.min_spacing,
                                    (left.fruit_id, right.fruit_id))

    def test_build_rejects_impossible_layout_without_changing_counts(self):
        result = _validate_config({
            "spawn_area": {"x": [0.20, 0.21], "y": [-0.21, -0.20], "table_z": 0.40},
        })
        self.assertTrue(result.ok, result.message)
        cfg = result.data
        counts = cfg.fruits.copy()
        layout = build_scene(cfg, seed=4)
        self.assertEqual(layout.code, ErrCode.E_SCENE_BUILD, layout.message)
        self.assertEqual(cfg.fruits, counts)


class TestLayoutEdits(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config().data
        scene = build_scene(self.cfg, seed=7)
        self.assertTrue(scene.ok, scene.message)
        result = reset_simulation(scene.data, self.cfg)
        self.assertTrue(result.ok, result.message)
        self.sim = result.data
        self.fruit, self.other = self.sim.bundle.fruits[:2]
        # 模拟水果已离开初始位置，且保留一次夹持的速度和约束状态。
        adr = self.sim.fruit_qadr[self.other.fruit_id]
        self.sim.data.qpos[adr + 1] = 0.50
        vadr = self.sim.fruit_vadr[self.other.fruit_id]
        self.sim.data.qvel[vadr] = 0.025
        self.sim.data.eq_active[self.sim.weld_ids[self.other.fruit_id]] = True
        self.sim.carry_fruit_id = self.other.fruit_id
        self.sim.carry_degraded = True
        mujoco.mj_forward(self.sim.model, self.sim.data)

    def _state(self):
        spec = mujoco.mjtState.mjSTATE_INTEGRATION
        state = np.empty(mujoco.mj_stateSize(self.sim.model, spec))
        mujoco.mj_getState(self.sim.model, self.sim.data, state, spec)
        return (
            state.tolist(),
            self.sim.data.xpos.tolist(),
            self.sim.carry_fruit_id,
            self.sim.carry_degraded,
            [fruit.initial_pos.tolist() for fruit in self.sim.bundle.fruits],
            deepcopy(self.sim.bundle.initial_state),
        )

    def test_rejected_move_checks_initial_position_and_preserves_state(self):
        before = self._state()
        x, y = self.other.initial_pos[:2]
        result = apply_move(self.sim, self.fruit.fruit_id, float(x), float(y))
        self.assertEqual(result.code, ErrCode.E_CONFIG_INVALID, result.message)
        self.assertIn(self.other.fruit_id, result.message)
        self.assertEqual(self._state(), before)

    def test_successful_move_resets_fruit_state(self):
        x, y, z = self.fruit.initial_pos.tolist()
        x += 0.001
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "initial_state.json"
            result = apply_move(self.sim, self.fruit.fruit_id, x, y,
                                save_initial_state=partial(write_json_atomic, path=path))
            self.assertTrue(result.ok, result.message)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(saved, self.sim.bundle.initial_state)
        self.assertEqual(saved[0]["initial_qpos"], [x, y, z])
        other_id = self.other.fruit_id
        adr = self.sim.fruit_qadr[other_id]
        np.testing.assert_array_equal(self.sim.data.qpos[adr:adr + 3],
                                      self.other.initial_pos)
        vadr = self.sim.fruit_vadr[other_id]
        self.assertEqual(self.sim.data.qvel[vadr], 0.0)
        self.assertFalse(self.sim.data.eq_active[self.sim.weld_ids[other_id]])
        self.assertIsNone(self.sim.carry_fruit_id)
        self.assertFalse(self.sim.carry_degraded)

    def test_layout_write_failure_preserves_simulation_and_json(self):
        before = self._state()
        x, y = (float(value) for value in self.fruit.initial_pos[:2])
        with TemporaryDirectory() as tmpdir:
            path = Path(tmpdir) / "initial_state.json"
            existing = b'["old layout"]\n'
            path.write_bytes(existing)

            save = partial(write_json_atomic, path=path)
            edits = (
                partial(apply_move, self.sim, self.fruit.fruit_id, x, y),
                partial(apply_random_layout, self.cfg, self.sim, seed=99),
            )
            with patch("worldmind.chroma.io_utils.replace_atomic", side_effect=PermissionError("locked")):
                for edit in edits:
                    result = edit(save_initial_state=save)
                    self.assertEqual(result.code, ErrCode.E_CONFIG_INVALID, result.message)
                    self.assertIn("locked", result.message)
                    self.assertEqual(path.read_bytes(), existing)
                    self.assertEqual(self._state(), before)

    def test_impossible_rearrange_preserves_state(self):
        self.cfg.spawn_area.x = [0.20, 0.21]
        self.cfg.spawn_area.y = [-0.21, -0.20]
        before = self._state()
        result = apply_random_layout(self.cfg, self.sim, seed=4)
        self.assertEqual(result.code, ErrCode.E_SCENE_BUILD, result.message)
        self.assertEqual(self._state(), before)


class TestRequiredConfigFields(unittest.TestCase):
    def test_missing_fields_report_full_path(self):
        cases = (
            (("spawn_area", "x"), "spawn_area.x"),
            (("arm", "l1"), "arm.l1"),
            (("arm", "q_limits", "elbow"), "arm.q_limits.elbow"),
            (("bins", 0, "half"), "bins[0].half"),
            (("control", "kd"), "control.kd"),
            (("grasp", "carry_tol"), "grasp.carry_tol"),
            (("recording", "fps"), "recording.fps"),
            (("generation", "random_counts"), "generation.random_counts"),
            (("dashboard", "port"), "dashboard.port"),
            (("visual", "camera"), "visual.camera"),
            (("visual", "camera", "look"), "visual.camera.look"),
            (("visual", "lights", "key"), "visual.lights.key"),
            (("visual", "lights", "fill", "pos"), "visual.lights.fill.pos"),
            (("visual", "materials", "ground"), "visual.materials.ground"),
            (("visual", "materials", "apple", "color"), "visual.materials.apple.color"),
        )
        for keys, field in cases:
            with self.subTest(field=field):
                raw = deepcopy(_DEFAULTS)
                section = raw
                for key in keys[:-1]:
                    section = section[key]
                del section[keys[-1]]
                result = _validate_config(raw)
                self.assertEqual(result.code, ErrCode.E_CONFIG_INVALID, result.message)
                self.assertIn(field, result.message)

    def test_older_visual_config_builds_with_default_arm_materials(self):
        raw = {"visual": deepcopy(_DEFAULTS["visual"]), "fruits": {"apple": 2}}
        del raw["visual"]["lights"]["rim"]
        missing_materials = ("arm_dark", "arm_light", "metal", "rubber", "joint_accent")
        for name in missing_materials:
            del raw["visual"]["materials"][name]
        result = _validate_config(raw)
        self.assertTrue(result.ok, result.message)
        cfg = result.data
        self.assertNotIn("rim", cfg.visual.lights)
        self.assertEqual(cfg.fruits["apple"], 2)
        self.assertEqual(cfg.fruits["banana"], 1)
        self.assertEqual(cfg.dashboard.port, 8765)
        scene = build_scene(cfg)
        self.assertTrue(scene.ok, scene.message)
        sim = reset_simulation(scene.data, cfg)
        self.assertTrue(sim.ok, sim.message)
        for name in missing_materials:
            self.assertNotIn(name, raw["visual"]["materials"])
            self.assertEqual(cfg.visual.materials[name].color,
                             _DEFAULTS["visual"]["materials"][name]["color"])
