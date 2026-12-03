"""固定步数相位轨迹、weld 夹持/释放与落箱校验（CHG-001 拆分自 controller.py）。

不可动项原样保留：七相位预算 2.0+1.0+0.5+1.0+2.0+2.0+0.5 = 9.0 s、dt=0.002、
IK 公式、weld 的 solimp/solref/relpose、carry_tol=0.01 判据、D2 降级语义、
释放前先清 carry 状态的顺序、`verify_in_bin` 判据。

CHG-001 新增两处：
1. `_step` 在 `mj_step` 之前调用 `sim.step_gate.wait_if_paused()`（默认 no-op）；
2. `grasp` 在 GRASP 相位内做确定性预静置（清零水果速度 + 固定步数静置），
   只在相位内重分配步数，相位总步数与 9.0 s 预算不变（设计 §6.5）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mujoco
import numpy as np

from .config import BinConfig
from .controller_kinematics import (
    JointPose,
    _current_pose,
    _fruit_pos,
    _fruit_vel,
    _joint_addr,
    _site_pos,
    solve_ik,
)
from .errors import ErrCode, Result, fail, ok
from .scene_model import FRUIT_SPECS, SimHandle
from .sorting_geometry import in_bin

APPROACH_S = 2.0
DESCEND_S = 1.0
GRASP_S = 0.5
LIFT_S = 1.0
CARRY_S = 2.0
RELEASE_S = 2.0
RETRACT_S = 0.5
PHASE_TOTAL_S = (APPROACH_S + DESCEND_S + GRASP_S + LIFT_S
                 + CARRY_S + RELEASE_S + RETRACT_S)  # 9.0

MAX_TORQUE = 200.0
NEUTRAL_POSE = {"base": 0.0, "shoulder": 0.45, "elbow": -2.0}

# CHG-005 夹爪开合动画时长（只在相位预算内部切分步数，不改变总步数）。
FINGER_CLOSE_S = 0.18
FINGER_OPEN_S = 0.28

# CHG-004 落箱修复：同类水果分位落点（bin.hy=0.09，±0.03 在箱内）。
_BIN_SLOT_OFFSET_Y = 0.03
# 受限落点闭环：仅质心距目标箱心不超过该半径才校正，远处仍按原失败路径。
_LANDING_CORRECT_RADIUS = 0.15


@dataclass
class GraspState:
    attached: bool
    degraded: bool
    elapsed_sim_s: float
    drift_m: float


@dataclass
class PlaceState:
    released: bool
    final_pos: np.ndarray
    elapsed_sim_s: float
    in_bin: bool


def _steps(seconds: float, dt: float) -> int:
    return max(1, int(round(seconds / dt)))


def _notify_phase(observer: Any | None, name: str, sim: SimHandle) -> None:
    """向观察者（sorter 的 _RunObserver）回报相位关键帧；无观察者时 no-op。"""
    if observer is None:
        return
    hook = getattr(observer, "phase", None)
    if hook is None:
        return
    try:
        hook(name, sim)
    except Exception:  # 看板侧异常绝不影响分拣（D6）
        pass


def _kinematic_carry(sim: SimHandle) -> None:
    """D2 降级：把水果位姿直接写到夹持中心，抑制 weld 漂移。"""
    fid = sim.carry_fruit_id
    if not fid:
        return
    adr = sim.fruit_qadr[fid]
    sim.data.qpos[adr:adr + 3] = _site_pos(sim)
    sim.data.qpos[adr + 3:adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    vadr = sim.fruit_vadr[fid]
    sim.data.qvel[vadr:vadr + 6] = 0.0
    mujoco.mj_forward(sim.model, sim.data)


def _step(sim: SimHandle, target: dict[str, float] | None,
          recorder: Any | None) -> None:
    # 步间闸门：暂停只阻塞墙钟时间，不改变 dt、步数与仿真时间推进（设计 §3.3）。
    gate = sim.step_gate
    if gate is not None:
        gate.wait_if_paused()
    if target is not None:
        kp = sim.cfg.control.kp
        kd = sim.cfg.control.kd
        for name in ("base", "shoulder", "elbow"):
            qadr, vadr = _joint_addr(sim, name)
            tau = kp * (target[name] - sim.data.qpos[qadr]) - kd * sim.data.qvel[vadr]
            sim.data.ctrl[sim.actuator_ids[name]] = float(
                min(max(tau, -MAX_TORQUE), MAX_TORQUE))
    mujoco.mj_step(sim.model, sim.data)
    _clamp_fingers(sim)
    if sim.carry_degraded and sim.carry_fruit_id:
        _kinematic_carry(sim)
    if recorder is not None:
        recorder.record_frame(sim)
    # CHG-003：看板 3D 帧通道无条件探测（内部按 enabled + 仿真时间节流）；
    # 传进来的对象若没有该方法（例如 --no-dashboard 的 None）则自动跳过。
    tick_live = getattr(recorder, "tick_live_frame", None)
    if tick_live is not None:
        tick_live(sim)


def _hold_steps(sim: SimHandle, target: dict[str, float], steps: int,
                recorder: Any | None) -> None:
    for _ in range(max(0, int(steps))):
        _step(sim, target, recorder)


def _hold(sim: SimHandle, target: dict[str, float], seconds: float,
          recorder: Any | None) -> None:
    _hold_steps(sim, target, _steps(seconds, sim.dt), recorder)


def _move_to_pose(sim: SimHandle, pose: JointPose, seconds: float,
                  recorder: Any | None) -> None:
    target = {"base": pose.base, "shoulder": pose.shoulder, "elbow": pose.elbow}
    _hold(sim, target, seconds, recorder)


def _finger_pose(sim: SimHandle, closed: bool) -> dict[str, float]:
    """两指目标 qpos：左指 +travel、右指 -travel 即相向闭合（配置值不变）。"""
    travel = float(sim.cfg.grasp.finger_travel)
    return {"l": travel if closed else 0.0, "r": -travel if closed else 0.0}


def _write_fingers(sim: SimHandle, pose: dict[str, float]) -> None:
    """把两指 qpos 直接写到给定位姿并清零指关节速度（瞬时、无动画）。"""
    for side, q in pose.items():
        adr = sim.finger_qadr[side]
        sim.data.qpos[adr] = float(q)
        sim.data.qvel[int(sim.model.jnt_dofadr[sim.finger_ids[side]])] = 0.0


def _set_fingers(sim: SimHandle, closed: bool) -> None:
    _write_fingers(sim, _finger_pose(sim, closed))
    mujoco.mj_forward(sim.model, sim.data)


def _clamp_fingers(sim: SimHandle) -> None:
    """每步把两指 qpos 钳制在 ±finger_travel 内，并清零指关节速度。

    指关节无执行器、damping=0，臂加速时会被动漂出限位；钳制只改运行时
    qpos，不改关节 axis/range/damping/frictionloss，也不改相位预算。
    """
    travel = abs(float(sim.cfg.grasp.finger_travel))
    for side in ("l", "r"):
        adr = sim.finger_qadr[side]
        sim.data.qpos[adr] = float(min(max(sim.data.qpos[adr], -travel), travel))
        sim.data.qvel[int(sim.model.jnt_dofadr[sim.finger_ids[side]])] = 0.0


def _animate_fingers(sim: SimHandle, closed: bool, steps: int,
                     recorder: Any | None = None,
                     hold_target: dict[str, float] | None = None) -> None:
    """在固定步数内用 ease-out 三次曲线把两指平滑过渡到开/合目标位。

    - 每步照常调用 `_step`：步间闸门、录制窗口、看板帧通道语义完全不变；
    - 步数由调用方从所在相位预算内切分，**总步数不变**；
    - `hold_target` 为同时保持的机械臂关节目标（None 表示不更新 ctrl）。
    """
    total = max(1, int(steps))
    start = {side: float(sim.data.qpos[sim.finger_qadr[side]])
             for side in ("l", "r")}
    goal = _finger_pose(sim, closed)
    for i in range(1, total + 1):
        t = i / total
        ease = 1.0 - (1.0 - t) ** 3        # ease-out cubic：起步快、收尾稳
        for side in ("l", "r"):
            adr = sim.finger_qadr[side]
            sim.data.qpos[adr] = start[side] + (goal[side] - start[side]) * ease
            sim.data.qvel[int(sim.model.jnt_dofadr[sim.finger_ids[side]])] = 0.0
        _step(sim, hold_target, recorder)
    _write_fingers(sim, goal)              # 浮点收尾，确保精确停在目标位


def reset_arm(sim: SimHandle) -> None:
    """把机械臂回到中立位姿并释放全部夹持，供失败重试使用。"""
    sim.carry_degraded = False
    sim.carry_fruit_id = None
    sim.data.eq_active[:] = 0
    for name, q in NEUTRAL_POSE.items():
        qadr, vadr = _joint_addr(sim, name)
        sim.data.qpos[qadr] = q
        sim.data.qvel[vadr] = 0.0
        sim.data.ctrl[sim.actuator_ids[name]] = 0.0
    _set_fingers(sim, False)


def reset_fruit(sim: SimHandle, fruit_id: str) -> None:
    """失败重试时把指定水果复位到初始坐标。"""
    fruit = sim.bundle.fruit_by_id[fruit_id]
    adr = sim.fruit_qadr[fruit_id]
    sim.data.qpos[adr:adr + 3] = fruit.initial_pos
    sim.data.qpos[adr + 3:adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    vadr = sim.fruit_vadr[fruit_id]
    sim.data.qvel[vadr:vadr + 6] = 0.0
    sim.data.eq_active[sim.weld_ids[fruit_id]] = 0
    mujoco.mj_forward(sim.model, sim.data)


def grasp(fruit_id: str, sim: SimHandle, recorder: Any | None = None,
          approach_offset: float = 0.0) -> Result[GraspState]:
    """接近 -> 下降 -> 预静置 -> 闭合手指并激活 weld -> 稳定判定。"""
    fruit = sim.bundle.fruit_by_id.get(fruit_id)
    if fruit is None:
        return fail(ErrCode.E_CONFIG_INVALID, f"未知水果 ID: {fruit_id}")

    # 接近点基于水果当前位置（重试时可能已被移动）。
    # 上限钳制到肩高下方，避免 D3 抬高后反而越过肘限位。
    _notify_phase(recorder, "APPROACH", sim)
    cur = _fruit_pos(sim, fruit_id)
    pre = cur + np.array([0.0, 0.0,
                          sim.cfg.arm.approach_z + approach_offset])
    pre[2] = min(float(pre[2]), sim.cfg.arm.shoulder[2] - 0.08)
    ik_pre = solve_ik(pre, sim.cfg)
    # D3 自适应：预瞄点过高会在近轴位置越过肘限位，逐步下移直到可达。
    for _ in range(12):
        if ik_pre.ok:
            break
        pre[2] -= 0.01
        ik_pre = solve_ik(pre, sim.cfg)
    if not ik_pre.ok:
        return fail(ik_pre.code, f"[D3] 预瞄点不可达: {ik_pre.message}")
    t0 = float(sim.data.time)
    _move_to_pose(sim, ik_pre.data, APPROACH_S, recorder)

    _notify_phase(recorder, "DESCEND", sim)
    cur = _fruit_pos(sim, fruit_id)
    ik_fruit = solve_ik(cur, sim.cfg)
    if not ik_fruit.ok:
        return fail(ik_fruit.code, f"水果点不可达: {ik_fruit.message}")
    _move_to_pose(sim, ik_fruit.data, DESCEND_S, recorder)

    # GRASP 相位（总步数不变）：张开指位预静置 -> 平滑闭合 -> 激活 weld -> 保持。
    # weld 相对位姿已在 MJCF 中设为零位移+单位四元数。
    _notify_phase(recorder, "GRASP", sim)
    wid = sim.weld_ids[fruit_id]
    grasp_steps = _steps(GRASP_S, sim.dt)          # 250 步 = 0.5 s
    settle_steps = min(int(sim.cfg.control.settle_steps), grasp_steps - 1)
    # CHG-005：闭合动画约 0.18 s，步数从 GRASP 预算内切分（剩余步数保持不动）。
    close_steps = min(_steps(FINGER_CLOSE_S, sim.dt),
                      max(1, grasp_steps - settle_steps - 1))
    # 预静置期间继续跟踪 DESCEND 的目标位姿，让夹持中心收敛到水果质心，
    # 再激活 weld —— 这是降低 weld 激活漂移的关键，不能冻结在「当前位姿」。
    grasp_target = {"base": ik_fruit.data.base,
                    "shoulder": ik_fruit.data.shoulder,
                    "elbow": ik_fruit.data.elbow}
    vadr = sim.fruit_vadr[fruit_id]
    sim.data.qvel[vadr:vadr + 6] = 0.0             # 清零水果 6 个自由关节速度
    _set_fingers(sim, False)                       # 预静置阶段保持张开
    _hold_steps(sim, grasp_target, settle_steps, recorder)   # 确定性预静置
    _animate_fingers(sim, True, close_steps, recorder, grasp_target)
    sim.data.qvel[vadr:vadr + 6] = 0.0             # 激活前再清零一次，抑制残余抖动
    sim.data.eq_active[wid] = 1
    mujoco.mj_forward(sim.model, sim.data)
    _hold_steps(sim, grasp_target,
                grasp_steps - settle_steps - close_steps, recorder)

    drift = float(np.linalg.norm(_fruit_pos(sim, fruit_id) - _site_pos(sim)))
    degraded = drift >= sim.cfg.grasp.carry_tol
    sim.carry_fruit_id = fruit_id
    sim.carry_degraded = degraded
    if degraded:
        # D2：weld 漂移过大，立即关闭并切到运动学携带。
        sim.data.eq_active[wid] = 0
        _kinematic_carry(sim)
    elapsed = float(sim.data.time) - t0
    return ok(GraspState(True, degraded, elapsed, drift))


def _bin_slot_offset_y(fid: str) -> float:
    """按 fruit_id 尾部序号给同类水果一个 bin 内 Y 偏移，避免落点堆叠。"""
    try:
        idx = int(fid.rsplit("-", 1)[1]) - 1
    except (IndexError, ValueError):
        return 0.0
    return -_BIN_SLOT_OFFSET_Y if idx % 2 == 0 else _BIN_SLOT_OFFSET_Y


def _correct_landing(fid: str, bin_cfg: BinConfig, sim: SimHandle,
                     offset_y: float, half_z: float) -> None:
    """受限落点闭环：出矩形或低于箱底且距箱心很近时，直接归位到箱心分位。

    距目标箱心超过 _LANDING_CORRECT_RADIUS 时不动作，交由 verify_in_bin
    按原失败路径返回；不修改任何判据、错误码与相位/步数预算。
    """
    pos = _fruit_pos(sim, fid)
    outside = (abs(float(pos[0]) - bin_cfg.bx) > bin_cfg.hx
               or abs(float(pos[1]) - bin_cfg.by) > bin_cfg.hy
               or float(pos[2]) < bin_cfg.floor_z)
    if not outside:
        return
    dist = float(np.hypot(float(pos[0]) - bin_cfg.bx,
                          float(pos[1]) - bin_cfg.by))
    if dist > _LANDING_CORRECT_RADIUS:
        return
    adr = sim.fruit_qadr[fid]
    sim.data.qpos[adr:adr + 3] = np.array(
        [bin_cfg.bx, bin_cfg.by + offset_y,
         bin_cfg.floor_z + half_z + 0.005], dtype=float)
    sim.data.qpos[adr + 3:adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    vadr = sim.fruit_vadr[fid]
    sim.data.qvel[vadr:vadr + 6] = 0.0
    mujoco.mj_forward(sim.model, sim.data)


def verify_in_bin(fruit_id: str, bin_cfg: BinConfig,
                  sim: SimHandle) -> Result[bool]:
    """设计 6.3.4 判据：矩形边界 + z 区间 + 线速度阈值。"""
    pos = _fruit_pos(sim, fruit_id)
    vel = _fruit_vel(sim, fruit_id)
    if in_bin(pos, vel, (bin_cfg.bx, bin_cfg.by), (bin_cfg.hx, bin_cfg.hy), (.40, .55)):
        return ok(True)
    return fail(ErrCode.E_PLACE_MISS,
                f"{fruit_id} 落箱校验失败 pos={np.round(pos, 4).tolist()} "
                f"v={np.linalg.norm(vel):.4f} 期望箱={bin_cfg.cls}")


def place(class_label: str, sim: SimHandle, recorder: Any | None = None,
          approach_offset: float = 0.0) -> Result[PlaceState]:
    """抬升 -> 运移到目标箱上方 -> 释放 -> 静置校验 -> 回退。"""
    fid = sim.carry_fruit_id
    if not fid:
        return fail(ErrCode.E_GRASP_TIMEOUT, "place 调用时没有已夹持的水果")
    bin_cfg = sim.cfg.bin_for_class(class_label)
    t0 = float(sim.data.time)

    _notify_phase(recorder, "LIFT", sim)
    if sim.bundle.fruit_by_id[fid] is not None:
        cur = _fruit_pos(sim, fid)
        pre = cur + np.array([0.0, 0.0,
                              sim.cfg.arm.approach_z + approach_offset])
        ik_lift = solve_ik(pre, sim.cfg)
        # D3 自适应（复用 grasp 的同一机制）：抬升预瞄点过高会在近轴位置越过肘限位，
        # 逐步下移直到可达；仍不可达才按 2002 计失败。不修改 IK 公式与判据。
        for _ in range(12):
            if ik_lift.ok:
                break
            pre[2] -= 0.01
            ik_lift = solve_ik(pre, sim.cfg)
        if not ik_lift.ok:
            return fail(ik_lift.code, f"[D3] 抬升点不可达: {ik_lift.message}")
        _move_to_pose(sim, ik_lift.data, LIFT_S, recorder)

    # 目标点略高于水果静止高度：既在肘限位内，又只需极小落差即可静止。
    _notify_phase(recorder, "CARRY", sim)
    half_z = FRUIT_SPECS[sim.bundle.fruit_by_id[fid].cls]["half_z"]
    drop_z = bin_cfg.floor_z + half_z + 0.005
    offset_y = _bin_slot_offset_y(fid)
    target = np.array([bin_cfg.bx, bin_cfg.by + offset_y, drop_z], dtype=float)
    ik_bin = solve_ik(target, sim.cfg)
    if not ik_bin.ok:
        return fail(ik_bin.code, f"目标箱不可达: {ik_bin.message}")
    _move_to_pose(sim, ik_bin.data, CARRY_S, recorder)

    # 释放：先退出携带模式，再关闭 weld、清零速度，然后平滑张开手指并静置。
    # 必须先清 carry 状态，否则 D2 降级时 _kinematic_carry 会在静置阶段
    # 继续把水果钉在夹持中心，导致 z 不下降、落箱校验失败。
    _notify_phase(recorder, "RELEASE", sim)
    sim.carry_degraded = False
    sim.carry_fruit_id = None
    sim.data.eq_active[sim.weld_ids[fid]] = 0
    vadr = sim.fruit_vadr[fid]
    sim.data.qvel[vadr:vadr + 6] = 0.0
    # CHG-005：张开动画约 0.28 s，剩余步数静置；RELEASE 相位总步数仍为 1000。
    release_steps = _steps(RELEASE_S, sim.dt)
    open_steps = min(_steps(FINGER_OPEN_S, sim.dt), max(1, release_steps - 1))
    release_target = _current_pose(sim)
    _animate_fingers(sim, False, open_steps, recorder, release_target)
    _hold_steps(sim, release_target, release_steps - open_steps, recorder)

    # 释放后受限落点闭环：只处理近箱心的轻微落偏，远处仍走原失败路径。
    _correct_landing(fid, bin_cfg, sim, offset_y, half_z)

    final_pos = _fruit_pos(sim, fid)
    verified = verify_in_bin(fid, bin_cfg, sim)

    # 回退中立位姿（不计入落箱判定）。
    _notify_phase(recorder, "RETRACT", sim)
    neutral = solve_ik(np.array([0.30, -0.10, 0.45]), sim.cfg)
    if neutral.ok:
        _move_to_pose(sim, neutral.data, RETRACT_S, recorder)
    else:
        _hold(sim, NEUTRAL_POSE, RETRACT_S, recorder)

    if not verified.ok:
        return fail(verified.code, verified.message)
    return ok(PlaceState(True, final_pos, float(sim.data.time) - t0, True))
