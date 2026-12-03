"""G3 单元测试：错误码、分类规则、配置白名单、P0-2 路径沙箱、IK 与场景确定性。

运行：python -m unittest discover -s src/tests -v
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]

import numpy as np  # noqa: E402

from worldmind.chroma.classifier import FruitAttrs, classify  # noqa: E402
from worldmind.chroma.config import (  # noqa: E402
    _DEFAULTS,
    PROJECT_ROOT,
    VALID_CLASSES,
    load_config,
    resolve_project_path,
)
from worldmind.chroma.controller import solve_ik  # noqa: E402
from worldmind.chroma.controller import (  # noqa: E402
    FINGER_CLOSE_S,
    FINGER_OPEN_S,
    GRASP_S,
    PHASE_TOTAL_S,
    RELEASE_S,
    _animate_fingers,
    _step,
    _steps,
    grasp,
    place,
    reset_arm,
)
from worldmind.chroma.errors import ErrCode  # noqa: E402
from worldmind.chroma.scene import (  # noqa: E402
    apply_move,
    apply_random_layout,
    build_scene,
    fruit_positions,
    reset_simulation,
)

CFG_PATH = "worldmind/chroma/configs/default.json"


class TestErrorCodes(unittest.TestCase):
    def test_values_match_design(self):
        expected = {
            "E_OK": 0, "E_CONFIG_INVALID": 1001, "E_DEPENDENCY_MISSING": 1002,
            "E_SCENE_BUILD": 2001, "E_UNREACHABLE": 2002,
            "E_GRASP_TIMEOUT": 2003, "E_CLASS_UNKNOWN": 3001,
            "E_PLACE_MISS": 3002, "E_RENDER_INIT": 4001,
            "E_GIF_WRITE": 4002, "E_ALL_RETRIES_EXHAUSTED": 5001,
        }
        for name, value in expected.items():
            self.assertEqual(int(getattr(ErrCode, name)), value)


class TestClassifier(unittest.TestCase):
    def test_all_rules(self):
        cases = [
            ("red", "sphere", "apple"),
            ("yellow", "capsule", "banana"),
            ("orange", "sphere", "orange"),
            ("tangerine", "sphere", "mandarin"),
            ("chartreuse", "sphere", "pomelo"),
            ("purple", "sphere", "plum"),
            ("lime", "sphere", "pear"),
            ("violet", "sphere", "grape"),
            ("pink", "sphere", "peach"),
            ("olive", "sphere", "kiwi"),
        ]
        for color, shape, want in cases:
            r = classify(FruitAttrs(color, shape, "t-01"))
            self.assertTrue(r.ok)
            self.assertEqual(r.data, want)

    def test_unknown_combination(self):
        r = classify(FruitAttrs("green", "sphere", "bad-01"))
        self.assertFalse(r.ok)
        self.assertEqual(r.code, int(ErrCode.E_CLASS_UNKNOWN))


class TestConfigAndPathSafety(unittest.TestCase):
    def test_load_default(self):
        r = load_config(CFG_PATH)
        self.assertTrue(r.ok, r.message)
        cfg = r.data
        self.assertEqual(cfg.config_version, 1)
        self.assertEqual(cfg.seed, 20261126)
        self.assertAlmostEqual(cfg.dt, 0.002)
        self.assertEqual(cfg.fruits, {cls: 1 for cls in VALID_CLASSES})
        self.assertEqual(cfg.fruit_count, len(VALID_CLASSES))
        self.assertTrue(cfg.generation.random_counts)
        self.assertTrue(cfg.generation.randomize_seed)
        self.assertEqual(cfg.recording.width, 640)
        self.assertEqual(cfg.recording.height, 480)

    def test_absolute_path_rejected(self):
        for raw in (r"C:\Windows\Temp", "/tmp/evil", "C:/Users/lzx84/Desktop/out"):
            r = resolve_project_path(raw)
            self.assertFalse(r.ok, raw)
            self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID))

    def test_dotdot_traversal_rejected(self):
        for raw in ("../outside", "outputs/../../outside", "a/../.."):
            r = resolve_project_path(raw)
            self.assertFalse(r.ok, raw)

    def test_valid_project_relative_path(self):
        r = resolve_project_path("outputs/run1")
        self.assertTrue(r.ok, r.message)
        self.assertTrue(r.data.is_relative_to(PROJECT_ROOT))

    def test_project_root_itself_rejected(self):
        r = resolve_project_path(".")
        self.assertFalse(r.ok)


class TestIK(unittest.TestCase):
    def setUp(self):
        r = load_config(CFG_PATH)
        self.assertTrue(r.ok)
        self.cfg = r.data

    def test_forward_kinematics_roundtrip(self):
        # 末端径向长度 r = L1*cos(s) + L2*cos(s+e)
        # 末端高度  z = S.z + L1*sin(s) + L2*sin(s+e)
        # 世界坐标   x = r*cos(base), y = r*sin(base)
        for target in (np.array([0.25, -0.15, 0.43]),
                       np.array([-0.24, -0.20, 0.43]),
                       np.array([0.0, 0.15, 0.48])):
            r = solve_ik(target, self.cfg)
            self.assertTrue(r.ok, r.message)
            p = r.data
            radial = (self.cfg.arm.l1 * math.cos(p.shoulder)
                      + self.cfg.arm.l2 * math.cos(p.shoulder + p.elbow))
            z = (self.cfg.arm.shoulder[2]
                 + self.cfg.arm.l1 * math.sin(p.shoulder)
                 + self.cfg.arm.l2 * math.sin(p.shoulder + p.elbow))
            got = np.array([radial * math.cos(p.base),
                            radial * math.sin(p.base), z])
            self.assertLess(np.linalg.norm(got - target), 1e-6)

    def test_unreachable_target(self):
        r = solve_ik(np.array([2.0, 0.0, 0.43]), self.cfg)
        self.assertFalse(r.ok)
        self.assertEqual(r.code, int(ErrCode.E_UNREACHABLE))


class TestSceneDeterminism(unittest.TestCase):
    def test_two_builds_identical_initial_state(self):
        cfg = load_config(CFG_PATH).data
        a = build_scene(cfg)
        b = build_scene(cfg)
        self.assertTrue(a.ok and b.ok)
        self.assertEqual(a.data.initial_state, b.data.initial_state)
        n = len(a.data.initial_state)
        self.assertTrue(cfg.generation.total_min <= n <= cfg.generation.total_max)

    def test_all_fruits_ik_reachable(self):
        cfg = load_config(CFG_PATH).data
        scene = build_scene(cfg).data
        for f in scene.fruits:
            r = solve_ik(f.initial_pos, cfg)
            self.assertTrue(r.ok, f"{f.fruit_id}: {r.message}")

    def test_model_construction_and_weld_ids(self):
        cfg = load_config(CFG_PATH).data
        scene = build_scene(cfg).data
        sim_r = reset_simulation(scene, cfg)
        self.assertTrue(sim_r.ok, sim_r.message)
        sim = sim_r.data
        self.assertEqual(len(sim.weld_ids), len(scene.fruits))
        self.assertEqual(len(sim.fruit_qadr), len(scene.fruits))
        self.assertTrue(np.all(sim.data.eq_active == 0))


class TestRandomGenerationAndLayout(unittest.TestCase):
    """CHG-004：随机数量/位置与运行期拖动、随机重排。"""

    def setUp(self):
        self.cfg = load_config(CFG_PATH).data

    def test_counts_are_random_but_bounded(self):
        signatures = set()
        for seed in range(6):
            cfg = load_config(CFG_PATH).data
            a = build_scene(cfg, seed=seed)
            self.assertTrue(a.ok, a.message)
            counts = cfg.fruits
            self.assertEqual(set(counts), set(VALID_CLASSES))
            self.assertTrue(all(cfg.generation.min_per_class <= v <=
                                cfg.generation.max_per_class
                                for v in counts.values()))
            total = sum(counts.values())
            self.assertTrue(cfg.generation.total_min <= total <=
                            cfg.generation.total_max)
            self.assertEqual(len(a.data.fruits), total)
            signatures.add(tuple(sorted(counts.items())))
        self.assertGreater(len(signatures), 1, "不同 seed 应产生不同数量组合")

    def test_positions_are_separated_and_reachable(self):
        cfg = load_config(CFG_PATH).data
        scene = build_scene(cfg, seed=20261127).data
        for f in scene.fruits:
            self.assertTrue(solve_ik(f.initial_pos, cfg).ok, f.fruit_id)
        for i, a in enumerate(scene.fruits):
            for b in scene.fruits[i + 1:]:
                d = np.linalg.norm(a.initial_pos[:2] - b.initial_pos[:2])
                self.assertGreaterEqual(d, cfg.generation.min_spacing - 1e-9)

    def test_move_fruit_updates_sim_and_initial_state(self):
        cfg = load_config(CFG_PATH).data
        scene = build_scene(cfg, seed=31).data
        sim_r = reset_simulation(scene, cfg)
        self.assertTrue(sim_r.ok, sim_r.message)
        sim = sim_r.data
        fid = scene.fruits[0].fruit_id
        others = [f.initial_pos for f in scene.fruits
                  if f.fruit_id != fid]
        target = None
        for x in np.linspace(-0.28, 0.28, 15):
            for y in np.linspace(-0.28, -0.07, 12):
                if math.hypot(x, y) < cfg.generation.min_radius:
                    continue
                if all(math.hypot(x - float(o[0]), y - float(o[1])) >=
                       cfg.generation.min_spacing for o in others):
                    target = (float(x), float(y))
                    break
            if target:
                break
        self.assertIsNotNone(target, "测试网格应能找到合法拖动点")

        r = apply_move(sim, fid, target[0], target[1])
        self.assertTrue(r.ok, r.message)
        pos = fruit_positions(sim)[fid]
        self.assertAlmostEqual(pos[0], target[0], places=4)
        self.assertAlmostEqual(pos[1], target[1], places=4)
        self.assertAlmostEqual(sim.bundle.fruit_by_id[fid].initial_pos[0],
                               target[0], places=6)
        saved = next(s for s in scene.initial_state if s["fruit_id"] == fid)
        self.assertAlmostEqual(saved["initial_qpos"][0], target[0], places=6)

        bad = apply_move(sim, fid, 0.9, -0.2)
        self.assertFalse(bad.ok)
        other = scene.fruits[1].fruit_id
        op = scene.fruit_by_id[other].initial_pos
        clash = apply_move(sim, fid, float(op[0]), float(op[1]))
        self.assertFalse(clash.ok)

    def test_rearrange_keeps_ids_and_counts(self):
        cfg = load_config(CFG_PATH).data
        scene = build_scene(cfg, seed=7).data
        sim = reset_simulation(scene, cfg).data
        before = fruit_positions(sim)
        counts = dict(cfg.fruits)
        r = apply_random_layout(cfg, sim, seed=99)
        self.assertTrue(r.ok, r.message)
        after = fruit_positions(sim)
        self.assertEqual(set(before), set(after))
        self.assertEqual(cfg.fruits, counts)
        self.assertNotEqual(before, after)

    def test_consecutive_rearrange_with_distinct_seeds_differs(self):
        """同一 cfg 与 sim 连续重排：seed 不同则 fruit_xyz 不同，类别与数量不变。"""
        cfg = load_config(CFG_PATH).data
        scene = build_scene(cfg, seed=7).data
        sim = reset_simulation(scene, cfg).data
        counts = dict(cfg.fruits)
        ids = set(fruit_positions(sim))

        first = apply_random_layout(cfg, sim, seed=1001)
        self.assertTrue(first.ok, first.message)
        second = apply_random_layout(cfg, sim, seed=1002)
        self.assertTrue(second.ok, second.message)

        self.assertNotEqual(first.data["fruit_xyz"], second.data["fruit_xyz"],
                            "不同 seed 的连续重排应产生不同布局")
        self.assertEqual(set(first.data["fruit_xyz"]), ids)
        self.assertEqual(set(second.data["fruit_xyz"]), ids,
                         "重排不得改变水果 ID/类别集合")
        self.assertEqual(second.data["counts"], counts)
        self.assertEqual(cfg.fruits, counts, "重排不得改变每类数量")


class TestFingerAnimation(unittest.TestCase):
    """CHG-005：夹爪开合改为平滑动画，步数预算与目标位不变。"""

    class _Recorder:
        """记录每一步的两指 qpos（controller `_step` 会逐帧回调）。"""

        def __init__(self) -> None:
            self.samples: list[tuple[float, float]] = []

        def record_frame(self, sim) -> None:
            self.samples.append(
                (float(sim.data.qpos[sim.finger_qadr["l"]]),
                 float(sim.data.qpos[sim.finger_qadr["r"]])))

    def setUp(self):
        self.cfg = load_config(CFG_PATH).data
        self.sim = reset_simulation(
            build_scene(self.cfg, seed=11).data, self.cfg).data
        self.travel = float(self.cfg.grasp.finger_travel)

    def test_close_animation_is_monotonic_and_hits_target(self):
        rec = self._Recorder()
        steps = 90
        _animate_fingers(self.sim, True, steps, rec, None)
        self.assertEqual(len(rec.samples), steps, "动画必须恰好走给定步数")
        left = [s[0] for s in rec.samples]
        right = [s[1] for s in rec.samples]
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(left, left[1:])),
                        "左指 qpos 必须单调趋向 +travel")
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(right, right[1:])),
                        "右指 qpos 必须单调趋向 -travel")
        # 最后一步采样发生在 mj_step 之前，允许一步积分量级的偏差；
        # 动画收尾会精确写入目标位（见下方 sim.data.qpos 断言）。
        self.assertAlmostEqual(left[-1], self.travel, delta=1e-6)
        self.assertAlmostEqual(right[-1], -self.travel, delta=1e-6)
        self.assertAlmostEqual(
            float(self.sim.data.qpos[self.sim.finger_qadr["l"]]),
            self.travel, places=9)
        self.assertAlmostEqual(
            float(self.sim.data.qpos[self.sim.finger_qadr["r"]]),
            -self.travel, places=9)

    def test_open_animation_returns_to_zero(self):
        _animate_fingers(self.sim, True, 60, None, None)
        rec = self._Recorder()
        _animate_fingers(self.sim, False, 70, rec, None)
        self.assertEqual(len(rec.samples), 70)
        left = [s[0] for s in rec.samples]
        self.assertTrue(all(b <= a + 1e-12 for a, b in zip(left, left[1:])))
        self.assertAlmostEqual(left[-1], 0.0, delta=1e-6)
        self.assertAlmostEqual(
            float(self.sim.data.qpos[self.sim.finger_qadr["r"]]), 0.0, places=9)

    def test_phase_step_budget_unchanged(self):
        """开合动画只在相位内部切分步数：GRASP 250 步、RELEASE 1000 步。"""
        self.assertEqual(_steps(GRASP_S, 0.002), 250)
        self.assertEqual(_steps(RELEASE_S, 0.002), 1000)
        self.assertAlmostEqual(PHASE_TOTAL_S, 9.0)
        self.assertLess(_steps(FINGER_CLOSE_S, 0.002), 250)
        self.assertLess(_steps(FINGER_OPEN_S, 0.002), 1000)

    def test_step_clamps_out_of_range_finger_pose(self):
        """CR-003 回归：指位越限时每步钳制回 ±travel，且两指不交叉。

        指关节无执行器、damping=0，臂加减速会把指位推离基准（reviewer B-1 实测
        |qpos| 达 0.16、q_l-q_r 达 0.10 > 0.09 基准间距 → 视觉交叉）。这里人为把
        qpos 写到 ±0.2（远超 slide range 与 travel），断言 `_step` 单步即钳制，
        且整段动画过程中 |qpos| ≤ travel、q_l-q_r ≤ 2*travel。
        """
        sim = self.sim
        travel = self.travel
        l_adr, r_adr = sim.finger_qadr["l"], sim.finger_qadr["r"]

        # 1) 同向越限：单步即回到 ±travel
        sim.data.qpos[l_adr] = 0.2
        sim.data.qpos[r_adr] = -0.2
        _step(sim, None, None)
        self.assertAlmostEqual(float(sim.data.qpos[l_adr]), travel, places=12,
                               msg="左指 qpos 必须被钳制到 +travel")
        self.assertAlmostEqual(float(sim.data.qpos[r_adr]), -travel, places=12,
                               msg="右指 qpos 必须被钳制到 -travel")

        # 2) 反向越限（B-1 出现交叉的方向）：整段动画每一步都不得越限
        sim.data.qpos[l_adr] = -0.2
        sim.data.qpos[r_adr] = 0.2
        rec = self._Recorder()
        _animate_fingers(sim, True, 30, rec, None)
        self.assertEqual(len(rec.samples), 30, "动画步数必须等于给定步数")
        for ql, qr in rec.samples:
            self.assertLessEqual(abs(ql), travel + 1e-12, "左指 qpos 越限")
            self.assertLessEqual(abs(qr), travel + 1e-12, "右指 qpos 越限")
            self.assertLessEqual(ql - qr, 2 * travel + 1e-12,
                                 "两指间距超过基准，出现交叉风险")
        self.assertAlmostEqual(float(sim.data.qpos[l_adr]), travel, places=12)
        self.assertAlmostEqual(float(sim.data.qpos[r_adr]), -travel, places=12)

    def test_grasp_and_place_keep_nine_second_budget(self):
        """整条抓取+放置仍是 3.5 s + 5.5 s = 9.0 s（动画不增加步数）。"""
        sim = self.sim
        fruit = sim.bundle.fruits[0]
        reset_arm(sim)
        g = grasp(fruit.fruit_id, sim)
        self.assertTrue(g.ok, g.message)
        self.assertAlmostEqual(g.data.elapsed_sim_s, 3.5, places=6)
        p = place(fruit.cls, sim)
        self.assertIn(p.code, (int(ErrCode.E_OK), int(ErrCode.E_PLACE_MISS)),
                      p.message)
        if p.ok:
            self.assertAlmostEqual(p.data.elapsed_sim_s, 5.5, places=6)


class TestArmVisualDetails(unittest.TestCase):
    """CHG-005：机械臂细节件必须零质量、零碰撞，且不改关节轴与行程。"""

    DETAIL_GEOMS = (
        "support_flange", "support_bolt_0", "base_shell", "base_ring",
        "shoulder_ear_r", "shoulder_cap_l", "upper_plate_r", "upper_cable",
        "elbow_housing", "elbow_cap_r", "fore_plate_r", "fore_cable",
        "wrist_flange", "wrist_housing", "palm_base",
        "finger_root_l", "finger_body_l", "finger_pad_l", "finger_tip_l",
        "finger_root_r", "finger_body_r", "finger_pad_r", "finger_tip_r",
    )

    def _sim(self, detail: bool):
        cfg = load_config(CFG_PATH).data
        cfg.visual.fruit_detail = detail
        return reset_simulation(build_scene(cfg, seed=5).data, cfg).data

    def test_detail_geoms_are_non_colliding(self):
        import mujoco
        model = self._sim(True).model
        for name in self.DETAIL_GEOMS:
            gid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name))
            self.assertGreaterEqual(gid, 0, f"缺少细节几何: {name}")
            self.assertEqual(int(model.geom_contype[gid]), 0, name)
            self.assertEqual(int(model.geom_conaffinity[gid]), 0, name)

    def test_detail_geoms_are_massless(self):
        """开/关细节开关，各连杆质量必须逐位相同（density=0 的硬证据）。"""
        import mujoco
        bodies = ("base", "shoulder", "elbow", "finger_l", "finger_r")

        def masses(detail: bool) -> dict[str, float]:
            model = self._sim(detail).model
            return {b: float(model.body_mass[int(mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, b))]) for b in bodies}

        self.assertEqual(masses(True), masses(False))

    def test_finger_slide_axis_range_and_y_base(self):
        import mujoco
        sim = self._sim(True)
        model = sim.model
        for side, sign in (("l", -1.0), ("r", 1.0)):
            jid = sim.finger_ids[side]
            self.assertEqual(int(model.jnt_type[jid]),
                             int(mujoco.mjtJoint.mjJNT_SLIDE))
            self.assertEqual([float(v) for v in model.jnt_axis[jid]], [0.0, 1.0, 0.0])
            self.assertEqual([float(v) for v in model.jnt_range[jid]],
                             [-0.05, 0.05])
            bid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                        f"finger_{side}"))
            self.assertAlmostEqual(float(model.body_pos[bid][1]), sign * 0.045,
                                   places=6)
        # 行程只跟随配置默认值（CHG-005 收敛为 0.012），不在测试里写死数值。
        self.assertAlmostEqual(float(sim.cfg.grasp.finger_travel),
                               float(_DEFAULTS["grasp"]["finger_travel"]))


class TestNoDashboardHasNoChannel(unittest.TestCase):
    """CHG-005：`--no-dashboard`（frame_store=None）不得创建任何帧通道。"""

    def test_make_and_rebuild_channel_return_none(self):
        from worldmind.chroma import main as main_mod
        self.assertIsNone(main_mod._make_channel(None, None))
        cfg = load_config(CFG_PATH).data
        sim = reset_simulation(build_scene(cfg, seed=3).data, cfg).data
        self.assertIsNone(main_mod._make_channel(None, sim),
                          "无 frame_store 时必须不创建 LiveFrameChannel")
        self.assertIsNone(main_mod._rebuild_channel(None, None, sim))


class TestWaitForStartTimeout(unittest.TestCase):
    """CHG-005：待机轮询超时返回 "timeout"（而非 "stop"），且每轮先出帧。"""

    def setUp(self):
        from worldmind.chroma.events import ControlQueue, EventBus, StepGate
        self.bus = EventBus(queue_size=16, total=10)
        self.gate = StepGate()
        self.q = ControlQueue(self.bus, self.gate, "tok")
        self.q.set_state(2)

    def test_timeout_is_not_stop(self):
        ticks: list[int] = []
        action = self.q.wait_for_start(0.12, tick=lambda: ticks.append(1))
        self.assertEqual(action, "timeout", "等待超时不得再返回 stop")
        self.assertGreaterEqual(len(ticks), 1, "每轮条件等待前必须调用 tick()")
        self.assertFalse(self.q.stop_requested, "超时不得置位 STOP")
        self.assertEqual(self.q.state, 2, "超时后仍处于待机")

    def test_start_still_wins_after_timeouts(self):
        self.assertEqual(self.q.wait_for_start(0.05, tick=lambda: None), "timeout")
        self.assertTrue(self.q.submit("START", "tok").ok)
        self.assertEqual(self.q.wait_for_start(1.0, tick=lambda: None), "start")

    def test_stop_still_wins_over_timeout(self):
        self.assertTrue(self.q.submit("STOP", "tok").ok)
        self.assertEqual(self.q.wait_for_start(0.5, tick=lambda: None), "stop")

    def test_tick_exception_does_not_break_wait(self):
        def boom() -> None:
            raise RuntimeError("render failed")
        self.assertEqual(self.q.wait_for_start(0.08, tick=boom), "timeout")


if __name__ == "__main__":
    unittest.main()
