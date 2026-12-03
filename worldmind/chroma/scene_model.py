"""水果规格与场景数据模型（CHG-001 拆分自 scene.py）。

只含纯数据与确定性采样，不 import mujoco，供 scene_mjcf / controller_* 复用。
相机、weld 参数、阻尼等 MJCF 不变量仍在 scene_mjcf 中按原值生成。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .config import AppConfig, BinConfig, VALID_CLASSES

# 固定属性表：类别 -> (颜色, 形状, 几何尺寸, 材质)
# 香蕉胶囊沿 X 横放；半高取半径。
FRUIT_SPECS: dict[str, dict[str, Any]] = {
    "apple": {"color": "red", "shape": "sphere", "size": (0.03,), "half_z": 0.03},
    "banana": {"color": "yellow", "shape": "capsule", "size": (0.022, 0.035),
               "half_z": 0.022},
    "orange": {"color": "orange", "shape": "sphere", "size": (0.03,), "half_z": 0.03},
    "mandarin": {"color": "tangerine", "shape": "sphere", "size": (0.028,),
                 "half_z": 0.028},
    "pomelo": {"color": "chartreuse", "shape": "sphere", "size": (0.038,),
               "half_z": 0.038},
    "plum": {"color": "purple", "shape": "sphere", "size": (0.025,),
             "half_z": 0.025},
    "pear": {"color": "lime", "shape": "sphere", "size": (0.032,),
             "half_z": 0.032},
    "grape": {"color": "violet", "shape": "sphere", "size": (0.026,),
              "half_z": 0.026},
    "peach": {"color": "pink", "shape": "sphere", "size": (0.031,),
              "half_z": 0.031},
    "kiwi": {"color": "olive", "shape": "sphere", "size": (0.028,),
             "half_z": 0.028},
}

# 中文标签只用于看板展示；判类仍由 (color, shape) 规则表决定。
FRUIT_LABELS: dict[str, str] = {
    "apple": "苹果", "banana": "香蕉", "orange": "橙子",
    "mandarin": "橘子", "pomelo": "柚子", "plum": "李子",
    "pear": "梨", "grape": "葡萄", "peach": "桃子", "kiwi": "猕猴桃",
}


@dataclass
class Fruit:
    fruit_id: str
    cls: str
    color: str
    shape: str
    initial_pos: np.ndarray
    geom_size: tuple[float, ...]
    body_name: str = ""
    mj_body_id: int = -1
    qpos_adr: int = -1
    qvel_adr: int = -1


@dataclass
class SceneBundle:
    model_xml: str
    fruits: list[Fruit]
    fruit_by_id: dict[str, Fruit]
    bins: list[BinConfig]
    initial_state: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class SimHandle:
    """运行期仿真句柄：固定 dt 步进，所有 id 在 reset 时填充。

    `step_gate` 是 CHG-001 新增的步间闸门（默认 None，即不启用看板时的
    no-op 行为）；`controller_motion._step` 在 mj_step 之前调用
    `step_gate.wait_if_paused()`，暂停只阻塞墙钟时间，不改变步数与 dt。
    """

    bundle: SceneBundle
    cfg: AppConfig
    model: Any
    data: Any
    joint_ids: dict[str, int]
    actuator_ids: dict[str, int]
    finger_ids: dict[str, int]
    finger_qadr: dict[str, int]
    grasp_site_id: int
    weld_ids: dict[str, int]
    fruit_qadr: dict[str, int]
    fruit_vadr: dict[str, int]
    carry_fruit_id: str | None = None
    carry_degraded: bool = False
    step_gate: Any | None = None

    @property
    def dt(self) -> float:
        return self.cfg.dt


def sample_counts(cfg: AppConfig, rng: np.random.Generator) -> dict[str, int]:
    """随机采样每类数量；总数与每类上下限均受 generation 段约束。"""
    g = cfg.generation
    if not g.random_counts:
        return {cls: int(cfg.fruits.get(cls, 1)) for cls in VALID_CLASSES}

    lo = g.min_per_class
    hi = g.max_per_class
    total_lo = g.total_min
    total_hi = g.total_max
    counts = {cls: int(rng.integers(lo, hi + 1)) for cls in VALID_CLASSES}
    total = sum(counts.values())

    while total < total_lo:
        pool = [c for c in VALID_CLASSES if counts[c] < hi]
        if not pool:
            break
        cls = pool[int(rng.integers(0, len(pool)))]
        counts[cls] += 1
        total += 1
    while total > total_hi:
        pool = [c for c in VALID_CLASSES if counts[c] > lo]
        if not pool:
            break
        cls = pool[int(rng.integers(0, len(pool)))]
        counts[cls] -= 1
        total -= 1
    return counts


def _sample_positions(cfg: AppConfig, classes: list[str],
                      rng: np.random.Generator) -> list[np.ndarray]:
    """按 IK 可达性与最小间距采样坐标；顺序与 classes 一致。"""
    x0, x1 = cfg.spawn_area.x
    y0, y1 = cfg.spawn_area.y
    spacing = cfg.generation.min_spacing
    radius = cfg.generation.min_radius
    # 单个点用尽尝试次数后，从同一随机序列重试整套布局。
    for _ in range(64):
        positions: list[np.ndarray] = []
        for cls in classes:
            z = cfg.spawn_area.table_z + FRUIT_SPECS[cls]["half_z"]
            for _ in range(300):
                x = float(rng.uniform(x0, x1))
                y = float(rng.uniform(y0, y1))
                if math.hypot(x, y) < radius:
                    continue
                if all(math.hypot(x - p[0], y - p[1]) >= spacing
                       for p in positions):
                    positions.append(np.array([x, y, z], dtype=float))
                    break
            else:
                break
        else:
            return positions
    raise ValueError(f"无法为 {len(classes)} 个水果采样满足区域、半径和间距的布局")


def generate_fruits(cfg: AppConfig, *, seed: int | None = None,
                    counts: dict[str, int] | None = None) -> list[Fruit]:
    """生成水果；数量与坐标由 rng 决定，结果写回 cfg.fruits。"""
    rng = np.random.default_rng(cfg.seed if seed is None else int(seed))
    chosen_counts = sample_counts(cfg, rng) if counts is None else {
        cls: int(counts[cls]) for cls in VALID_CLASSES
    }

    classes: list[str] = []
    for cls in VALID_CLASSES:
        classes.extend([cls] * chosen_counts[cls])
    positions = _sample_positions(cfg, classes, rng)

    fruits: list[Fruit] = []
    for cls, pos in zip(classes, positions):
        spec = FRUIT_SPECS[cls]
        idx = sum(1 for f in fruits if f.cls == cls) + 1
        fruit_id = f"{cls}-{idx:02d}"
        fruits.append(Fruit(
            fruit_id=fruit_id,
            cls=cls,
            color=spec["color"],
            shape=spec["shape"],
            initial_pos=pos,
            geom_size=tuple(spec["size"]),
            body_name=f"fruit_{fruit_id}",
        ))
    cfg.fruits = chosen_counts
    return fruits


def sample_positions_for_fruits(cfg: AppConfig, fruits: list[Fruit],
                                seed: int | None = None
                                ) -> dict[str, np.ndarray]:
    """只重排坐标，不改变种类与数量；返回 fruit_id -> 新坐标。"""
    rng = np.random.default_rng(cfg.seed if seed is None else int(seed))
    positions = _sample_positions(cfg, [f.cls for f in fruits], rng)
    return {f.fruit_id: pos for f, pos in zip(fruits, positions)}
