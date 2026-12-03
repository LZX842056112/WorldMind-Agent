"""CHG-001 特征测试（新增 ≥5 项）：事件/控制/原子写/双口径/配置/边界。

运行：python -m unittest discover -s src/tests -v
覆盖：StepGate 暂停期间仿真时间不变、ControlQueue 白名单拒绝非法指令、
write_json_atomic 中断不留半文件、config 新增 dashboard 段校验、
stats 双口径字段计算、EventBus 有界与快照隔离、facade 导出与静态边界。
"""

from __future__ import annotations

import json
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma import config as config_mod  # noqa: E402
from worldmind.chroma import controller as controller_mod  # noqa: E402
from worldmind.chroma import scene as scene_mod  # noqa: E402
from worldmind.chroma.config import _DEFAULTS, PROJECT_ROOT, load_config  # noqa: E402
from worldmind.chroma.errors import ErrCode  # noqa: E402
from worldmind.chroma.events import (  # noqa: E402
    COMMANDS,
    CORE_COMMANDS,
    STATE_CYCLE_DONE,
    STATE_IDLE,
    STATE_LABELS,
    STATE_RUNNING,
    STATE_STOPPING,
    STATE_TERMINATED,
    LAYOUT_COMMANDS,
    VIEW_COMMANDS,
    ControlQueue,
    EventBus,
    StepGate,
)
from worldmind.chroma.io_utils import write_json_atomic  # noqa: E402
from worldmind.chroma.stats import AttemptRecord, SortStats  # noqa: E402

CFG_PATH = "worldmind/chroma/configs/default.json"
TMP_ROOT = PROJECT_ROOT / "local" / "_chg001_tests"


def _rec(no: int, ok: bool = True, retries: int = 0,
         elapsed: float = 9.0) -> AttemptRecord:
    return AttemptRecord(
        attempt_no=no, fruit_id=f"apple-{no:02d}", pred_cls="apple",
        landed_cls="apple" if ok else None, ok=ok, code=0 if ok else 5001,
        message="ok", elapsed_sim_s=elapsed, degraded=False, retries=retries,
        approach_s=1.0, place_s=1.0)


class TestStepGate(unittest.TestCase):
    """暂停期间不推进仿真时间、不跳步、不补步。"""

    def test_pause_freezes_sim_time_and_step_count(self):
        gate = StepGate()
        clock = {"t": 0.0}
        steps = {"n": 0}

        def sim_loop() -> None:
            for _ in range(6000):
                gate.wait_if_paused()      # 相当于 _step 里 mj_step 之前
                clock["t"] += 0.002        # 相当于 mj_step 推进一个 dt
                steps["n"] += 1

        th = threading.Thread(target=sim_loop, daemon=True)
        th.start()
        time.sleep(0.05)
        self.assertTrue(gate.pause())
        time.sleep(0.05)
        t_paused, n_paused = clock["t"], steps["n"]
        time.sleep(0.2)                    # 暂停期间墙钟继续流逝
        self.assertEqual(clock["t"], t_paused, "暂停期间仿真时间必须不变")
        self.assertEqual(steps["n"], n_paused, "暂停期间不得执行任何一步")
        self.assertTrue(gate.resume())
        th.join(timeout=10.0)
        self.assertFalse(th.is_alive(), "继续后应跑完全部步数")
        self.assertEqual(steps["n"], 6000, "不补步、不跳步：总步数不变")
        self.assertAlmostEqual(clock["t"], 12.0, places=6)

    def test_stopping_returns_and_releases(self):
        gate = StepGate()
        self.assertTrue(gate.pause())
        gate.set_stopping()
        self.assertEqual(gate.wait_if_paused(), "stopping")
        gate.reset()
        self.assertEqual(gate.wait_if_paused(), "running")


class TestControlQueueWhitelist(unittest.TestCase):
    """6 类白名单指令；非法/越权/状态冲突一律 1001（D7）。"""

    def setUp(self):
        self.bus = EventBus(queue_size=32)
        self.gate = StepGate()
        self.q = ControlQueue(self.bus, self.gate, "tok-123")
        self.q.set_state(2)

    def test_start_accepted_in_idle(self):
        r = self.q.submit("START", "tok-123")
        self.assertTrue(r.ok, r.message)
        self.assertEqual(r.data["state"], 2)
        self.assertEqual(self.q.wait_for_start(1.0), "start")
        self.assertEqual(self.q.state, 3)

    def test_unknown_command_rejected(self):
        for cmd in ("EXEC", "start", "RUN", "", None, 1, "PAUSE; rm -rf /"):
            r = self.q.submit(cmd, "tok-123")
            self.assertFalse(r.ok, cmd)
            self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID), cmd)

    def test_bad_token_rejected(self):
        for tok in ("", "wrong", None, 123):
            r = self.q.submit("START", tok)
            self.assertFalse(r.ok)
            self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID))

    def test_illegal_speed_rejected(self):
        self.q.set_state(3)
        for spd in ("3x", "fast", "", None, 1.0):
            r = self.q.submit("SPEED", "tok-123", spd)
            self.assertFalse(r.ok, spd)
            self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID))
        for spd in ("0.5x", "1x", "2x"):
            r = self.q.submit("SPEED", "tok-123", spd)
            self.assertTrue(r.ok, r.message)
            self.assertEqual(r.data["speed"], spd)

    def test_extra_fields_and_free_text_rejected(self):
        for body in ({"command": "START", "token": "tok-123", "path": "C:/evil"},
                     {"command": "START", "token": "tok-123", "seed": 1},
                     {"command": "SPEED", "token": "tok-123", "speed": "1x",
                      "cmd": "calc"}):
            r = self.q.submit(body["command"], body["token"],
                              body.get("speed"), body=body)
            self.assertFalse(r.ok, body)
            self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID))

    def test_state_conflicts_rejected(self):
        self.q.set_state(3)
        self.assertFalse(self.q.submit("START", "tok-123").ok)   # 执行中不能启动
        self.q.set_state(2)
        self.assertFalse(self.q.submit("PAUSE", "tok-123").ok)   # 待机不能暂停
        self.assertFalse(self.q.submit("RESUME", "tok-123").ok)  # 未暂停不能继续
        self.q.set_state(1)
        self.assertFalse(self.q.submit("STOP", "tok-123").ok)    # 初始化中不能停止

    def test_stop_in_idle_ends_session(self):
        self.q.set_state(STATE_IDLE)
        r = self.q.submit("STOP", "tok-123")
        self.assertTrue(r.ok, r.message)
        self.assertEqual(self.q.state, STATE_STOPPING, "STOP 立即进入⑥停止中")
        self.assertEqual(self.q.wait_for_start(0.5), "stop")

    def test_reset_is_view_only(self):
        self.q.set_state(5)
        r = self.q.submit("RESET", "tok-123")
        self.assertTrue(r.ok, r.message)
        self.assertIn("view_reset", r.data)
        self.assertFalse(self.q.stop_requested, "RESET 不得触发停止")

    def test_stop_sets_boundary_flag_and_releases_gate(self):
        self.q.set_state(STATE_RUNNING)
        self.assertTrue(self.gate.pause())
        r = self.q.submit("STOP", "tok-123")
        self.assertTrue(r.ok, r.message)
        self.assertTrue(self.q.stop_requested)
        self.assertEqual(self.q.state, STATE_STOPPING)
        self.assertEqual(self.bus.snapshot()["state"], STATE_STOPPING,
                         "STOP 必须在 ≤1 s 内把看板推到⑥停止中")
        self.assertFalse(self.gate.paused, "STOP 必须解除暂停才能到达水果边界")


class TestStopTerminalSemantics(unittest.TestCase):
    """主理人裁决：⑤「本轮完成」与⑦「会话终止」必须是两个可区分状态。"""

    def setUp(self):
        self.bus = EventBus(queue_size=32, total=10)
        self.gate = StepGate()
        self.q = ControlQueue(self.bus, self.gate, "tok")

    def _set_both(self, state: int) -> None:
        """模拟 main._set_state：控制状态机与快照状态同步。"""
        self.q.set_state(state)
        self.bus.set_state(state)

    def test_state_labels_distinguish_cycle_done_from_terminated(self):
        self.assertEqual(STATE_LABELS[STATE_CYCLE_DONE], "本轮完成")
        self.assertEqual(STATE_LABELS[STATE_STOPPING], "停止中")
        self.assertEqual(STATE_LABELS[STATE_TERMINATED], "会话终止")
        self.assertNotEqual(STATE_LABELS[STATE_CYCLE_DONE],
                            STATE_LABELS[STATE_TERMINATED])

    def test_cycle_done_allows_start_and_reset(self):
        self.q.set_state(STATE_CYCLE_DONE)
        self.assertTrue(self.q.submit("START", "tok").ok, "⑤ 必须可再次启动")
        self.q.set_state(STATE_CYCLE_DONE)
        self.assertTrue(self.q.submit("RESET", "tok").ok, "⑤ 必须可复位清视图")

    def test_terminated_rejects_every_command(self):
        for state in (STATE_STOPPING, STATE_TERMINATED):
            for cmd in COMMANDS:
                self.q.set_state(state)
                r = self.q.submit(cmd, "tok", "1x" if cmd == "SPEED" else None)
                self.assertFalse(r.ok, f"state={state} cmd={cmd}")
                self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID),
                                 f"state={state} cmd={cmd}")
        # ⑦ 之后不得留下"终态还能再启动"的路径
        self.q.set_state(STATE_TERMINATED)
        self.assertFalse(self.q.submit("START", "tok").ok)
        self.assertFalse(self.q.submit("RESET", "tok").ok)

    def test_two_commands_are_view_layer_only(self):
        self.assertEqual(set(CORE_COMMANDS) | set(VIEW_COMMANDS) |
                         set(LAYOUT_COMMANDS), set(COMMANDS))
        self.assertEqual(set(VIEW_COMMANDS), {"RESET", "SPEED"})
        self.assertLess(len(set(LAYOUT_COMMANDS) & set(CORE_COMMANDS)), 1)
        self._set_both(STATE_CYCLE_DONE)
        before_gate = (self.gate.paused, self.gate.stopping)
        self.assertTrue(self.q.submit("SPEED", "tok", "2x").ok)
        self.assertTrue(self.q.submit("RESET", "tok").ok)
        self.assertEqual((self.gate.paused, self.gate.stopping), before_gate,
                         "视图层指令不得触碰 StepGate")
        self.assertFalse(self.q.stop_requested, "视图层指令不得触发会话终止")
        snap = self.bus.snapshot()
        self.assertEqual(snap["state"], STATE_CYCLE_DONE, "视图层指令不改运行状态")
        self.assertEqual(snap["view"]["speed"], "2x")
        self.assertGreaterEqual(snap["view"]["view_reset"], 1)

    def test_view_reset_keeps_stats_file_semantics(self):
        self.bus.begin_run(10)
        self.bus.publish_attempt({"attempt_no": 1, "ok": True}, {"attempts": 1})
        self._set_both(STATE_CYCLE_DONE)
        self.q.submit("RESET", "tok")
        snap = self.bus.snapshot()
        self.assertEqual(snap["recent_attempts"], [], "RESET 清看板显示")
        self.assertEqual(snap["stats"], {})
        self.assertEqual(snap["progress"]["total"], 10, "RESET 不改进度总量 N")


class TestLayoutCommands(unittest.TestCase):
    """CHG-004：布局指令白名单、状态边界与主线程消费契约。"""

    def setUp(self):
        self.bus = EventBus(queue_size=32, total=10)
        self.gate = StepGate()
        self.q = ControlQueue(self.bus, self.gate, "tok")
        self.q.set_state(STATE_IDLE)

    def test_move_request_is_consumed_once(self):
        r = self.q.submit("MOVE_FRUIT", "tok", body={
            "command": "MOVE_FRUIT", "token": "tok",
            "fruit_id": "apple-01", "x": 0.21, "y": -0.18})
        self.assertTrue(r.ok, r.message)
        self.assertEqual(self.q.wait_for_start(0.5), "layout")
        self.assertEqual(self.q.take_layout(),
                         ("move", "apple-01", 0.21, -0.18))
        self.assertIsNone(self.q.take_layout())

    def test_rearrange_and_regenerate_requests(self):
        for cmd, want in (("REARRANGE", "rearrange"),
                          ("REGENERATE", "regenerate")):
            r = self.q.submit(cmd, "tok", body={"command": cmd, "token": "tok"})
            self.assertTrue(r.ok, r.message)
            self.assertEqual(self.q.wait_for_start(0.5), "layout")
            self.assertEqual(self.q.take_layout(), (want,))

    def test_layout_rejected_while_running(self):
        self.q.set_state(STATE_RUNNING)
        for cmd in LAYOUT_COMMANDS:
            body = {"command": cmd, "token": "tok"}
            if cmd == "MOVE_FRUIT":
                body.update({"fruit_id": "apple-01", "x": 0.2, "y": -0.2})
            r = self.q.submit(cmd, "tok",
                              body=body)
            self.assertFalse(r.ok, cmd)

    def test_move_fields_are_validated(self):
        cases = [
            {"fruit_id": "apple-01", "x": "0.2", "y": -0.2},
            {"fruit_id": "apple-01", "x": float("nan"), "y": -0.2},
            {"fruit_id": "", "x": 0.2, "y": -0.2},
            {"fruit_id": "apple-01", "x": 0.2},
        ]
        for extra in cases:
            body = {"command": "MOVE_FRUIT", "token": "tok", **extra}
            r = self.q.submit("MOVE_FRUIT", "tok", body=body)
            self.assertFalse(r.ok, extra)
            self.assertIsNone(self.q.take_layout())

    def test_layout_event_updates_snapshot_motion(self):
        fruits = {"apple-01": [0.1, -0.2, 0.43],
                  "plum-01": [-0.2, -0.1, 0.425]}
        ok_pub = self.bus.publish_layout(
            fruit_xyz=fruits, counts={"apple": 1, "plum": 1},
            reason="rearrange")
        self.assertTrue(ok_pub)
        snap = self.bus.snapshot()
        self.assertEqual(snap["motion"]["fruit_xyz"], fruits)
        self.assertEqual(snap["motion"]["phase"], "IDLE")


class TestAtomicWrite(unittest.TestCase):
    """write_json_atomic：成功原子替换；失败不留半文件、原文件不变。"""

    def setUp(self):
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        self.dir = Path(tempfile.mkdtemp(dir=str(TMP_ROOT)))
        self.path = self.dir / "payload.json"

    def test_success_replaces_file(self):
        self.assertTrue(write_json_atomic({"a": 1}, self.path).ok)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), {"a": 1})
        self.assertTrue(write_json_atomic({"a": 2}, self.path).ok)
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), {"a": 2})
        leftovers = [p.name for p in self.dir.iterdir() if p.name != "payload.json"]
        self.assertEqual(leftovers, [], f"不应残留临时文件: {leftovers}")

    def test_failure_keeps_original_intact(self):
        self.assertTrue(write_json_atomic({"good": True}, self.path).ok)
        before = self.path.read_bytes()
        r = write_json_atomic({"bad": {1, 2, 3}}, self.path)   # set 不可序列化
        self.assertFalse(r.ok)
        self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID))
        self.assertEqual(self.path.read_bytes(), before, "失败时原文件必须完整")
        leftovers = [p.name for p in self.dir.iterdir() if p.name != "payload.json"]
        self.assertEqual(leftovers, [], f"失败后不应残留临时文件: {leftovers}")

    def test_missing_dir_created(self):
        deep = self.dir / "a" / "b" / "c.json"
        self.assertTrue(write_json_atomic([1, 2], deep).ok)
        self.assertTrue(deep.is_file())


class TestDashboardConfigSection(unittest.TestCase):
    """新增 dashboard 段：默认补齐、范围校验、未知键拒绝，既有字段不变。"""

    def _write(self, name: str, mutate) -> str:
        TMP_ROOT.mkdir(parents=True, exist_ok=True)
        raw = json.loads((PROJECT_ROOT / CFG_PATH).read_text(encoding="utf-8"))
        mutate(raw)
        path = TMP_ROOT / name
        path.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")

    def test_defaults_present_and_synced(self):
        cfg = load_config(CFG_PATH).data
        dash = cfg.dashboard
        self.assertTrue(dash.enabled)
        self.assertEqual(dash.port, 8765)
        self.assertEqual(dash.max_clients, 4)
        self.assertEqual(dash.queue_size, 256)
        self.assertEqual(dash.push_interval_ms, 100)
        raw = json.loads((PROJECT_ROOT / CFG_PATH).read_text(encoding="utf-8"))
        self.assertEqual(set(raw), set(_DEFAULTS), "JSON 与 _DEFAULTS 键集合必须一致")
        self.assertEqual(raw["dashboard"], _DEFAULTS["dashboard"])
        # 既有字段取值一个不改
        for key in ("seed", "dt", "fruits", "output_dir", "recording", "grasp"):
            self.assertEqual(raw[key], _DEFAULTS[key], key)

    def test_missing_section_falls_back_to_defaults(self):
        p = self._write("cfg_no_dashboard.json", lambda r: r.pop("dashboard"))
        r = load_config(p)
        self.assertTrue(r.ok, r.message)
        self.assertEqual(r.data.dashboard.port, 8765)

    def test_out_of_range_rejected(self):
        cases = [
            ("cfg_port.json", lambda r: r["dashboard"].__setitem__("port", 70000)),
            ("cfg_port2.json", lambda r: r["dashboard"].__setitem__("port", 80)),
            ("cfg_clients.json",
             lambda r: r["dashboard"].__setitem__("max_clients", 9)),
            ("cfg_queue.json",
             lambda r: r["dashboard"].__setitem__("queue_size", 8)),
            ("cfg_push.json",
             lambda r: r["dashboard"].__setitem__("push_interval_ms", 10)),
            ("cfg_bool.json",
             lambda r: r["dashboard"].__setitem__("enabled", "yes")),
        ]
        for name, mutate in cases:
            p = self._write(name, mutate)
            r = load_config(p)
            self.assertFalse(r.ok, name)
            self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID), name)

    def test_unknown_key_rejected(self):
        def mutate(r):
            r["dashboard"]["host"] = "0.0.0.0"   # 监听地址不是配置字段
        p = self._write("cfg_unknown.json", mutate)
        r = load_config(p)
        self.assertFalse(r.ok)
        self.assertEqual(r.code, int(ErrCode.E_CONFIG_INVALID))


class TestStatsDualTiming(unittest.TestCase):
    """双口径耗时聚合 + retry_count；既有字段与键名保留。"""

    def test_groups_and_retry_count(self):
        records = [_rec(1, elapsed=9.0), _rec(2, elapsed=9.0),
                   _rec(3, retries=1, elapsed=12.5), _rec(4, elapsed=9.0)]
        stats = SortStats.from_records(records)
        self.assertEqual(stats.retry_count, 1)
        nr, wr = stats.timing["no_retry"], stats.timing["with_retry"]
        self.assertEqual(nr["count"], 3)
        self.assertAlmostEqual(nr["avg_s"], 9.0)
        self.assertAlmostEqual(nr["max_s"], 9.0)
        self.assertEqual(wr["count"], 1)
        self.assertAlmostEqual(wr["avg_s"], 12.5)
        self.assertAlmostEqual(wr["max_s"], 12.5)
        # 既有字段保留且口径不变
        self.assertEqual(stats.successes, 4)
        self.assertAlmostEqual(stats.success_rate, 1.0)
        self.assertAlmostEqual(stats.total_sim_s, 39.5)
        self.assertAlmostEqual(stats.avg_sim_s, 39.5 / 4)
        self.assertAlmostEqual(stats.max_sim_s, 12.5)
        d = stats.to_dict()
        for key in ("attempts", "successes", "success_rate", "total_sim_s",
                    "avg_sim_s", "max_sim_s", "degraded_count", "recording"):
            self.assertIn(key, d, key)
        self.assertIn("retry_count", d)
        self.assertIn("timing", d)
        self.assertTrue(d["attempts"][2]["retried"])
        self.assertFalse(d["attempts"][0]["retried"])
        self.assertEqual(d["attempts"][2]["retries"], 1, "retries 原值必须保留")

    def test_empty_records(self):
        stats = SortStats.from_records([])
        self.assertEqual(stats.retry_count, 0)
        self.assertEqual(stats.timing["no_retry"]["count"], 0)
        self.assertEqual(stats.timing["with_retry"]["max_s"], 0.0)


class TestEventBus(unittest.TestCase):
    """有界队列、seq 单调、快照深拷贝隔离、未启用时 no-op。"""

    def test_bounded_queue_and_seq(self):
        bus = EventBus(queue_size=8)
        q = bus.subscribe()
        results = [bus.publish({"type": "state", "state": 3}) for _ in range(12)]
        self.assertIn(False, results, "队列满时必须返回 False（调用方按 D6 留痕）")
        first = q.get_nowait()
        self.assertEqual(first["seq"], 1)
        self.assertEqual(q.get_nowait()["seq"], 2)

    def test_snapshot_is_isolated_deep_copy(self):
        bus = EventBus(queue_size=16, total=10)
        bus.begin_run(10)
        bus.set_progress(3)
        bus.publish_attempt({"attempt_no": 1, "ok": True}, {"attempts": 1})
        snap = bus.snapshot()
        self.assertEqual(snap["progress"], {"completed": 3, "total": 10})
        snap["progress"]["completed"] = 999
        snap["recent_attempts"][0]["ok"] = False
        fresh = bus.snapshot()
        self.assertEqual(fresh["progress"]["completed"], 3, "快照必须是深拷贝")
        self.assertTrue(fresh["recent_attempts"][0]["ok"])

    def test_new_run_has_new_id_and_resets(self):
        bus = EventBus(queue_size=16, total=10)
        rid = bus.begin_run(10)
        bus.publish_attempt({"attempt_no": 1}, {"attempts": 1})
        rid2 = bus.begin_run(10)
        self.assertNotEqual(rid, rid2)
        snap = bus.snapshot()
        self.assertEqual(snap["run_id"], rid2)
        self.assertEqual(snap["recent_attempts"], [])
        self.assertLessEqual(snap["seq"], 1, "新 run 的 seq 应重置")

    def test_disabled_bus_is_noop(self):
        bus = EventBus(queue_size=16, enabled=False)
        self.assertTrue(bus.publish({"type": "state", "state": 3}))
        q = bus.subscribe()
        self.assertTrue(bus.publish({"type": "state", "state": 3}))
        self.assertTrue(q.empty(), "未启用时不得产生事件")

    def test_oversize_and_unknown_type_rejected(self):
        bus = EventBus(queue_size=16)
        self.assertFalse(bus.publish({"type": "evil", "x": 1}))
        big = {"type": "phase", "blob": "x" * 5000}
        self.assertFalse(bus.publish(big), "单条 >4 KB 必须拒绝")


class TestFacadeExports(unittest.TestCase):
    """facade 拆分后对外名字不变（调用方无需修改）。"""

    def test_config_facade(self):
        for name in ("PROJECT_ROOT", "AppConfig", "load_config",
                     "resolve_project_path", "VALID_CLASSES", "_DEFAULTS",
                     "DashboardConfig", "BinConfig", "RecordingConfig"):
            self.assertTrue(hasattr(config_mod, name), name)
        self.assertEqual(config_mod.PROJECT_ROOT, PROJECT_ROOT)

    def test_scene_facade(self):
        for name in ("FRUIT_SPECS", "Fruit", "SceneBundle", "SimHandle",
                     "build_scene", "reset_simulation"):
            self.assertTrue(hasattr(scene_mod, name), name)

    def test_controller_facade_and_phase_budget(self):
        for name in ("solve_ik", "grasp", "place", "verify_in_bin",
                     "reset_arm", "reset_fruit"):
            self.assertTrue(hasattr(controller_mod, name), name)
        self.assertAlmostEqual(controller_mod.PHASE_TOTAL_S, 9.0)
        self.assertAlmostEqual(controller_mod.APPROACH_S, 2.0)
        self.assertAlmostEqual(controller_mod.GRASP_S, 0.5)
        self.assertAlmostEqual(controller_mod.RETRACT_S, 0.5)

    def test_sim_handle_step_gate_default_none(self):
        cfg = load_config(CFG_PATH).data
        sim = scene_mod.reset_simulation(scene_mod.build_scene(cfg).data, cfg).data
        self.assertIsNone(sim.step_gate, "未启用看板时闸门必须为 None（no-op）")
        self.assertAlmostEqual(sim.dt, 0.002)


class TestDashboardSingleBind(unittest.TestCase):
    """G3 评审必修 2：第二个实例必须按 D6 降级，绝不静默双绑（Windows 端口复用）。"""

    def setUp(self):
        from worldmind.chroma.dashboard import DashboardServer  # 局部导入，避免测试收集期起服务
        self.DashboardServer = DashboardServer
        self.cfg = load_config(CFG_PATH).data
        self.cfg.dashboard.port = self._free_port()
        self._handles = []

    def tearDown(self):
        for h in self._handles:
            self.DashboardServer.stop(h)

    @staticmethod
    def _free_port() -> int:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])
        finally:
            s.close()

    @staticmethod
    def _listeners(port: int) -> list[str]:
        try:
            out = subprocess.run(["netstat", "-ano"], capture_output=True,
                                 errors="replace", timeout=20).stdout
        except (OSError, subprocess.SubprocessError):
            return []
        return [ln.strip() for ln in out.splitlines()
                if f":{port}" in ln and "LISTENING" in ln]

    def _start(self):
        bus = EventBus(queue_size=32, total=10)
        return self.DashboardServer.start(
            self.cfg, bus, ControlQueue(bus, StepGate(), "tok"))

    def test_allow_reuse_address_must_be_disabled(self):
        from worldmind.chroma.dashboard import _Server
        self.assertFalse(_Server.allow_reuse_address,
                         "allow_reuse_address 必须为 False，否则 Windows 上会双绑同一端口")

    def test_second_instance_degrades_d6_and_does_not_double_bind(self):
        first = self._start()
        self.assertTrue(first.ok, first.message)
        self._handles.append(first.data)
        port = first.data.port

        second = self._start()
        self.assertFalse(second.ok, "第二个实例必须启动失败（D6 降级），不得静默双绑")
        self.assertEqual(second.code, int(ErrCode.E_RENDER_INIT))
        self.assertIn("已被占用", second.message)

        # 双绑检查：同一端口只能有一条 LISTENING
        listeners = self._listeners(port)
        if listeners:                      # netstat 不可用时跳过（不虚构通过）
            self.assertEqual(len(listeners), 1,
                             f"同端口出现多条监听（双绑）: {listeners}")

        # 第一个实例仍可用（没有被抢占）
        with urllib.request.urlopen(
                f"http://127.0.0.1:{port}/api/snapshot", timeout=5) as resp:
            self.assertEqual(resp.status, 200)

    def test_rebind_after_clean_stop(self):
        first = self._start()
        self.assertTrue(first.ok, first.message)
        self.DashboardServer.stop(first.data)
        second = self._start()
        self.assertTrue(second.ok, f"关闭后必须能立即重新绑定: {second.message}")
        self._handles.append(second.data)


class TestStaticHygiene(unittest.TestCase):
    """把静态检查固化为测试（评审建议）：危险调用、回环常量、契约名。"""

    DANGEROUS = (r"\beval\(", r"\bexec\(", r"\bpickle\.loads?\(",
                 r"\bos\.system\(", r"\bsubprocess\.", r"\b__import__\(")

    def test_no_dangerous_calls_in_src(self):
        offenders = []
        for py in sorted(SRC.glob("*.py")):
            text = py.read_text(encoding="utf-8")
            for pat in self.DANGEROUS:
                if re.search(pat, text):
                    offenders.append(f"{py.name}:{pat}")
        self.assertEqual(offenders, [], f"src 下不得出现危险调用: {offenders}")

    def test_only_dashboard_imports_http_server(self):
        importers = [py.name for py in sorted(SRC.glob("*.py"))
                     if re.search(r"^\s*(import|from)\s+http\.server",
                                  py.read_text(encoding="utf-8"), re.M)]
        self.assertEqual(importers, ["dashboard.py"])

    def test_control_entry_contract_names(self):
        import inspect
        from worldmind.chroma.events import ControlQueue
        self.assertEqual(ControlQueue.__name__, "ControlQueue")
        params = list(inspect.signature(ControlQueue.submit).parameters)
        self.assertEqual(params, ["self", "cmd", "token", "speed", "body"],
                         "控制入口签名须与设计 §6.3 的四参一致")
        # 仅路由：模块内不得出现 controller / mujoco 调用
        src = (SRC / "events.py").read_text(encoding="utf-8")
        self.assertNotIn("import mujoco", src)
        self.assertNotIn("from controller", src)


class TestNetworkBoundaryStatic(unittest.TestCase):
    """P0-1/P0-3 静态证据：核心模块无网络 import，前端无外链。"""

    NETWORK_PATTERNS = (
        r"^\s*import\s+http\.server", r"^\s*from\s+http\.server",
        r"^\s*import\s+socket", r"^\s*from\s+socket",
        r"^\s*import\s+urllib", r"^\s*from\s+urllib",
        r"^\s*import\s+requests", r"^\s*import\s+httpx",
        r"^\s*import\s+flask", r"^\s*import\s+fastapi",
    )

    def test_core_modules_have_no_network_import(self):
        offenders = []
        for py in sorted(SRC.glob("*.py")):
            if py.name == "dashboard.py":     # 唯一允许的模块
                continue
            text = py.read_text(encoding="utf-8")
            for pat in self.NETWORK_PATTERNS:
                if re.search(pat, text, flags=re.MULTILINE):
                    offenders.append(f"{py.name}:{pat}")
        self.assertEqual(offenders, [], f"核心模块不得 import 网络库: {offenders}")

    def test_dashboard_binds_loopback_constant(self):
        text = (SRC / "dashboard.py").read_text(encoding="utf-8")
        self.assertIn('HOST = "127.0.0.1"', text)
        self.assertNotIn("0.0.0.0", text, "禁止出现 0.0.0.0 绑定")

    def test_frontend_has_no_external_references(self):
        html = (SRC / "dashboard" / "index.html").read_text(
            encoding="utf-8")
        # SVG 命名空间是 XML 标识符，不会发起网络请求；只豁免这一个固定 URI。
        html_without_svg_ns = html.replace("http://www.w3.org/2000/svg", "")
        for bad in ("http://", "https://", "//cdn", "cdn.", "unpkg", "jsdelivr",
                    "<link", "@import", "fonts.googleapis"):
            self.assertNotIn(bad, html_without_svg_ns,
                             f"前端不得引用外部资源: {bad}")
        self.assertIn("__DASHBOARD_TOKEN__", html)
        self.assertIn('lang="zh-CN"', html)
        # 无任何路径/文本输入控件（T-WEB-02 / CHG-REQ-014）
        self.assertNotIn("<input type=\"text\"", html)
        self.assertNotIn("<input type=\"file\"", html)
        self.assertNotIn("<form", html)


if __name__ == "__main__":
    unittest.main()
