"""解析 IK 与关节/位姿读取工具（CHG-001 拆分自 controller.py）。

IK 闭式解公式、肘上构型、关节限位校验一字未改（不可动项）。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import AppConfig
from .errors import ErrCode, Result, fail, ok
from .scene_model import SimHandle


@dataclass
class JointPose:
    base: float
    shoulder: float
    elbow: float
    pre_target: np.ndarray


def solve_ik(target: Any, cfg: AppConfig) -> Result[JointPose]:
    """设计 6.3.2 闭式解：yaw=atan2(y,x)，肘上构型，关节限位校验。"""
    p = np.asarray(target, dtype=float)
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        return fail(ErrCode.E_CONFIG_INVALID, "IK 目标必须是有限的三元坐标")
    sx, sy, sz = cfg.arm.shoulder
    l1, l2 = cfg.arm.l1, cfg.arm.l2
    eps = 1e-4
    x, y, z = float(p[0]), float(p[1]), float(p[2])

    yaw = math.atan2(y, x)
    r = math.hypot(x, y)
    dz = z - sz
    d = math.hypot(r, dz)
    d_min = abs(l1 - l2) + eps
    d_max = l1 + l2 - eps
    if d < d_min or d > d_max:
        return fail(ErrCode.E_UNREACHABLE,
                    f"目标距离 {d:.4f} 超出 [{d_min:.4f},{d_max:.4f}]")
    cos_elbow = (d * d - l1 * l1 - l2 * l2) / (2.0 * l1 * l2)
    cos_elbow = float(np.clip(cos_elbow, -1.0, 1.0))
    elbow = -math.acos(cos_elbow)  # 固定肘上构型
    shoulder = math.atan2(dz, r) - math.atan2(
        l2 * math.sin(elbow), l1 + l2 * math.cos(elbow))
    base = yaw

    q = {"base": base, "shoulder": shoulder, "elbow": elbow}
    for name, value in q.items():
        lo, hi = cfg.arm.q_limits[name]
        if not (lo <= value <= hi):
            return fail(ErrCode.E_UNREACHABLE,
                        f"关节 {name}={value:.4f} 越界 [{lo},{hi}]")
    pre = np.array([x, y, z + cfg.arm.approach_z], dtype=float)
    return ok(JointPose(base, shoulder, elbow, pre))


def _joint_addr(sim: SimHandle, name: str) -> tuple[int, int]:
    jid = sim.joint_ids[name]
    return (int(sim.model.jnt_qposadr[jid]), int(sim.model.jnt_dofadr[jid]))


def _fruit_pos(sim: SimHandle, fruit_id: str) -> np.ndarray:
    adr = sim.fruit_qadr[fruit_id]
    return np.asarray(sim.data.qpos[adr:adr + 3], dtype=float).copy()


def _fruit_vel(sim: SimHandle, fruit_id: str) -> np.ndarray:
    adr = sim.fruit_vadr[fruit_id]
    return np.asarray(sim.data.qvel[adr:adr + 3], dtype=float).copy()


def _site_pos(sim: SimHandle) -> np.ndarray:
    return np.asarray(sim.data.site(sim.grasp_site_id).xpos, dtype=float).copy()


def _current_pose(sim: SimHandle) -> dict[str, float]:
    return {
        name: float(sim.data.qpos[_joint_addr(sim, name)[0]])
        for name in ("base", "shoulder", "elbow")
    }
