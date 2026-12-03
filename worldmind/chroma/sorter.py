"""端到端分拣闭环、单次重试、录制采样门控与汇总。

对应 docs/02-design.md 第 5/6.2/9 节：遍历全部水果；单次失败重试 1 次；
降级 D2/D3/D4 均留痕；录制失败不影响主流程。

CHG-001 增补（不改变判据）：
- 逐次记录完成后发布 `attempt` 事件，事件里的 `stats` 与 `stats.json` 同源；
- 相位关键帧经观察者发布 `phase` 事件，供看板做插值示意动画；
- STOP 在**水果边界**（一条 `AttemptRecord` 已入统计后）生效，避免产生半条记录；
- `_landed_class` 与 `ok = success and landed == cls` 判据一字未改。
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .classifier import FruitAttrs, classify
from .config import AppConfig
from .controller import grasp, place, reset_arm, reset_fruit
from .errors import ErrCode, Result, code_name, fail, ok
from .recorder import record_frame as recorder_record_frame
from .scene import SimHandle
from .live_frame import LiveFrameChannel
from .stats import AttemptRecord, SortStats, stats_payload

RETRYABLE = {
    int(ErrCode.E_UNREACHABLE),
    int(ErrCode.E_GRASP_TIMEOUT),
    int(ErrCode.E_PLACE_MISS),
}


class _RunObserver:
    """录制采样门控 + 看板事件发布（组合观察者，传给 controller 的 recorder 位）。

    - `record_frame`：沿用首版「只在首个完整周期 + 2 s 余量内采样」的窗口逻辑，
      保证 GIF ≥5 s，且不因看板改变录制窗口；
    - `phase`：在相位边界发布只读坐标关键帧（只含坐标与枚举）；
    - 任何事件发布失败（队列满）都只计数，不抛异常、不中断分拣（D6）。
    """

    def __init__(self, inner: Any | None, bus: Any | None = None,
                 controls: Any | None = None,
                 live_frame: Any | None = None) -> None:
        self.inner = inner
        self.bus = bus
        self.controls = controls
        self.live_frame = live_frame
        self.until: float = float("inf")
        self.first_cycle_end: float | None = None
        self.attempt_no = 0
        self.fruit_id: str | None = None
        self.publish_failures = 0

    # -- 录制窗口 ---------------------------------------------------------
    def close_window(self, now: float) -> None:
        if self.first_cycle_end is not None:
            return
        self.first_cycle_end = now
        self.until = max(5.0, now + 2.0)

    def record_frame(self, sim: SimHandle) -> Result[None]:
        if self.inner is None or float(sim.data.time) > self.until:
            return ok(None)
        return recorder_record_frame(self.inner, sim)

    def tick_live_frame(self, sim: SimHandle) -> None:
        """CHG-003：看板实时 3D 帧钩子，与 GIF 录制窗口完全解耦。"""
        if self.live_frame is None:
            return
        try:
            self.live_frame.tick(sim)
        except Exception:
            pass

    # -- 看板事件 ---------------------------------------------------------
    def begin_attempt(self, attempt_no: int, fruit_id: str) -> None:
        self.attempt_no = int(attempt_no)
        self.fruit_id = fruit_id
        # 从「降级/失败可恢复」回到「执行中」（状态迁移 ≤1 s 可见）。
        if self.bus is not None and self.bus.enabled and self.bus.state == 4:
            self.bus.set_state(3)
            if self.controls is not None:
                self.controls.set_state(3)

    def _publish(self, event: dict[str, Any]) -> None:
        if self.bus is None or not self.bus.enabled:
            return
        if not self.bus.publish(event):
            self.publish_failures += 1

    def phase(self, name: str, sim: SimHandle) -> None:
        if self.bus is None or not self.bus.enabled:
            return
        gripper = [round(float(v), 4) for v in
                   np.asarray(sim.data.site(sim.grasp_site_id).xpos, dtype=float)]
        fruit_xyz = {
            fid: [round(float(v), 4) for v in
                  np.asarray(sim.data.qpos[adr:adr + 3], dtype=float)]
            for fid, adr in sim.fruit_qadr.items()
        }
        carried = sim.carry_fruit_id
        t_sim = float(sim.data.time)
        self.bus.set_motion(phase=name, attempt_no=self.attempt_no,
                            fruit_id=self.fruit_id, gripper_xyz=gripper,
                            fruit_xyz=fruit_xyz, carried_fruit_id=carried,
                            t_sim=t_sim)
        self._publish({
            "type": "phase",
            "attempt_no": self.attempt_no,
            "fruit_id": self.fruit_id,
            "phase": name,
            "gripper_xyz": gripper,
            "carried_fruit_id": carried,
            "fruit_xyz": fruit_xyz,
            "t_sim": round(t_sim, 4),
        })

    def attempt(self, record: AttemptRecord, records: list[AttemptRecord]) -> None:
        if self.bus is None or not self.bus.enabled:
            return
        payload = stats_payload(SortStats.from_records(records))
        self.bus.set_progress(record.attempt_no, None)
        self.bus.publish_attempt(record.to_dict(), payload)
        if record.degraded:
            self._publish({"type": "degrade", "level": "D2", "code": 0,
                           "action": "kinematic_carry",
                           "attempt_no": record.attempt_no})
        if record.retried:
            self._publish({"type": "degrade", "level": "D4",
                           "code": int(record.code), "action": "retry_once",
                           "attempt_no": record.attempt_no})
        # 出现降级/重试 → 「降级/失败可恢复」，下一次尝试开始时回到「执行中」。
        if (record.degraded or record.retried) and self.bus.state == 3:
            self.bus.set_state(4)
            if self.controls is not None:
                self.controls.set_state(4)


def _current_pos(sim: SimHandle, fruit_id: str) -> np.ndarray:
    adr = sim.fruit_qadr[fruit_id]
    return np.asarray(sim.data.qpos[adr:adr + 3], dtype=float).copy()


def _landed_class(cfg: AppConfig, pos: np.ndarray) -> str | None:
    for b in cfg.bins:
        if (abs(float(pos[0]) - b.bx) <= b.hx
                and abs(float(pos[1]) - b.by) <= b.hy
                and 0.40 <= float(pos[2]) <= 0.55):
            return b.cls
    return None


def _one_pass(sim: SimHandle, fruit_id: str, cls: str, gate: _RunObserver,
              approach_offset: float) -> tuple[bool, int, str, bool, float, float]:
    """一次抓取+放置；返回 (ok, code, message, degraded, approach_s, place_s)。"""
    reset_arm(sim)
    g = grasp(fruit_id, sim, gate, approach_offset=approach_offset)
    if not g.ok:
        reset_arm(sim)
        return False, g.code, g.message, False, 0.0, 0.0
    p = place(cls, sim, gate, approach_offset=approach_offset)
    if not p.ok:
        reset_arm(sim)
        return False, p.code, p.message, g.data.degraded, g.data.elapsed_sim_s, 0.0
    return True, int(ErrCode.E_OK), "入箱成功", g.data.degraded, \
        g.data.elapsed_sim_s, p.data.elapsed_sim_s


def _stop_requested(controls: Any | None) -> bool:
    return bool(controls is not None and controls.stop_requested)


def run_sort(cfg: AppConfig, sim: SimHandle, recorder: Any | None,
             *, bus: Any | None = None,
             controls: Any | None = None,
             frame_store: Any | None = None,
             frame_channel: Any | None = None) -> Result[SortStats]:
    """按顺序分拣全部水果；返回统计，致命码透传。

    3D 帧通道有两种用法（CHG-005）：
    - 传入 `frame_channel`（会话主循环持有的常驻通道）：**复用且不关闭**，
      待机/布局变更期仍持续出帧；
    - 未传入且 `frame_store` 非空（纯 CLI 单跑）：按原行为在本轮内创建并关闭，
      Renderer 生命周期严格限制在本轮 run_sort 内（含异常/STOP 路径）；
    - 两者皆空（`--no-dashboard`）：零额外渲染开销。
    """
    channel = frame_channel
    owns_channel = False
    if channel is None and frame_store is not None:
        channel = LiveFrameChannel(frame_store)
        owns_channel = True
    if channel is not None:
        channel.reset()
    try:
        return _run_sort_impl(cfg, sim, recorder, bus, controls, channel)
    finally:
        if owns_channel and channel is not None:
            channel.close()


def _run_sort_impl(cfg: AppConfig, sim: SimHandle, recorder: Any | None,
                   bus: Any | None, controls: Any | None,
                   channel: Any | None = None) -> Result[SortStats]:
    """实际分拣循环（由 run_sort 包一层帧通道生命周期）。"""
    records: list[AttemptRecord] = []
    gate = _RunObserver(recorder, bus, controls, channel)
    reset_arm(sim)

    fruits = sim.bundle.fruits
    total = len(fruits)
    if bus is not None and bus.enabled:
        bus.set_progress(0, total)

    for idx, fruit in enumerate(fruits, start=1):
        c = classify(FruitAttrs(fruit.color, fruit.shape, fruit.fruit_id))
        if not c.ok:
            return fail(c.code, c.message)
        cls = c.data
        gate.begin_attempt(idx, fruit.fruit_id)
        t0 = float(sim.data.time)

        success, code, message, degraded, approach_s, place_s = _one_pass(
            sim, fruit.fruit_id, cls, gate, 0.0)
        retries = 0
        if not success and code in RETRYABLE:
            # D3/D4：水果复位后，预瞄点上移 approach_z 再抓一次。
            reset_fruit(sim, fruit.fruit_id)
            success, code, message, degraded, approach_s, place_s = _one_pass(
                sim, fruit.fruit_id, cls, gate, cfg.arm.approach_z)
            retries = 1

        if not success:
            code = int(ErrCode.E_ALL_RETRIES_EXHAUSTED)
            message = f"两次尝试均失败: {message}"

        landed = _landed_class(cfg, _current_pos(sim, fruit.fruit_id))
        elapsed = float(sim.data.time) - t0
        record = AttemptRecord(
            attempt_no=idx,
            fruit_id=fruit.fruit_id,
            pred_cls=cls,
            landed_cls=landed,
            ok=bool(success and landed == cls),
            code=int(ErrCode.E_OK) if (success and landed == cls) else code,
            message=message,
            elapsed_sim_s=round(elapsed, 6),
            degraded=bool(degraded),
            retries=retries,
            approach_s=round(approach_s, 6),
            place_s=round(place_s, 6),
        )
        records.append(record)
        if not record.ok:
            # 失败水果回到初始位置，避免残留状态干扰后续尝试。
            reset_fruit(sim, fruit.fruit_id)
        print("[RUN] attempt={no:02d} fruit={fid} pred={pred} landed={land} "
              "code={code}({name}) t={t:.3f}s deg={deg} retry={retry}".format(
                  no=idx, fid=fruit.fruit_id, pred=cls, land=landed,
                  code=record.code, name=code_name(record.code),
                  t=elapsed, deg=int(degraded), retry=retries))

        # 一条记录完整入统计之后再发布事件：看板读数与 stats.json 同源（P4）。
        gate.attempt(record, records)

        if idx == 1:
            gate.close_window(float(sim.data.time))

        if _stop_requested(controls):
            print(f"[INFO] 收到 STOP，在水果边界停止本轮并结束会话：已完成 {len(records)}/{total}",
                  flush=True)
            break

    stats = SortStats.from_records(records)
    return ok(stats)
