"""场景高度和旧配置兼容性回归。"""

from __future__ import annotations

import json
import sys
import unittest
from copy import deepcopy
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]

import mujoco

from worldmind.chroma.config import _DEFAULTS, _validate_config
from worldmind.chroma.errors import ErrCode
from worldmind.chroma.scene import build_scene, reset_simulation
from worldmind.chroma.scene_model import FRUIT_SPECS


class TestTableHeight(unittest.TestCase):
    def test_fruits_touch_configured_collision_surface(self):
        for height in (0.40, 0.45):
            with self.subTest(table_z=height):
                raw = deepcopy(_DEFAULTS)
                raw["spawn_area"]["table_z"] = height
                cfg = _validate_config(raw).data
                scene = build_scene(cfg, seed=4)
                self.assertTrue(scene.ok, scene.message)
                result = reset_simulation(scene.data, cfg)
                self.assertTrue(result.ok, result.message)
                sim = result.data
                table = sim.model.geom("table").id
                table_top = sim.data.geom_xpos[table, 2] + sim.model.geom_size[table, 2]
                self.assertAlmostEqual(table_top, height)
                self.assertAlmostEqual(sim.model.geom_size[table, 2], 0.05)
                support = sim.model.geom("support").id
                self.assertAlmostEqual(
                    sim.data.geom_xpos[support, 2] - sim.model.geom_size[support, 1],
                    height,
                )
                # 两步重力运动使初始相切的碰撞体形成稳定接触。
                for _ in range(2):
                    mujoco.mj_step(sim.model, sim.data)
                mujoco.mj_forward(sim.model, sim.data)
                contacts = {
                    int(contact.geom2 if contact.geom1 == table else contact.geom1)
                    for contact in sim.data.contact
                    if table in (contact.geom1, contact.geom2)
                }
                for fruit in sim.bundle.fruits:
                    geom = sim.model.geom(f"geom_{fruit.fruit_id}").id
                    bottom = sim.data.geom_xpos[geom, 2] - FRUIT_SPECS[fruit.cls]["half_z"]
                    self.assertAlmostEqual(bottom, height, delta=0.0001)
                    self.assertIn(geom, contacts, fruit.fruit_id)


class TestLegacyNoopConfig(unittest.TestCase):
    def test_config_without_noop_fields_builds(self):
        raw = deepcopy(_DEFAULTS)
        raw["control"].pop("phase_timeout_s", None)
        raw["grasp"].pop("radius", None)
        result = _validate_config(raw)
        self.assertTrue(result.ok, result.message)
        self.assertFalse(hasattr(result.data.control, "phase_timeout_s"))
        self.assertFalse(hasattr(result.data.grasp, "radius"))
        scene = build_scene(result.data, seed=4)
        self.assertTrue(scene.ok, scene.message)

    def test_legacy_noop_values_are_ignored(self):
        raw = deepcopy(_DEFAULTS)
        raw["control"]["phase_timeout_s"] = {"old": "unused"}
        raw["grasp"]["radius"] = None
        result = _validate_config(raw)
        self.assertTrue(result.ok, result.message)
        self.assertEqual(raw["control"]["phase_timeout_s"], {"old": "unused"})
        self.assertIsNone(raw["grasp"]["radius"])
        expected = _validate_config({}).data
        self.assertEqual(result.data.control, expected.control)
        self.assertEqual(result.data.grasp, expected.grasp)

    def test_active_and_unknown_fields_remain_strict(self):
        for section, key, value in (
            ("control", "kp", 0),
            ("grasp", "carry_tol", None),
            ("control", "unknown", 1),
            ("grasp", "unknown", 1),
        ):
            with self.subTest(section=section, key=key):
                raw = deepcopy(_DEFAULTS)
                raw[section][key] = value
                result = _validate_config(raw)
                self.assertEqual(result.code, ErrCode.E_CONFIG_INVALID)

    def test_default_file_matches_runtime_defaults(self):
        raw = json.loads((SRC / "configs" / "default.json").read_text(encoding="utf-8"))
        self.assertEqual(raw, _DEFAULTS)
        self.assertNotIn("phase_timeout_s", raw["control"])
        self.assertNotIn("radius", raw["grasp"])
