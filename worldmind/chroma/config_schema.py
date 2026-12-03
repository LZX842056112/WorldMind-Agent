"""配置数据模型与默认值表（CHG-001 拆分自 config.py）。

只放结构与默认值，不含校验逻辑，避免与 config_validation 形成环。
本模块不 import 任何网络库；默认值表是唯一事实源，`configs/default.json`
必须与之逐字段一致（CHG-REQ-001）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_VERSION = 1
VALID_CLASSES = (
    "apple", "banana", "orange", "mandarin", "pomelo", "plum",
    "pear", "grape", "peach", "kiwi",
)

# 生成参数默认表（CHG-004）。每次生成随机种类数量与位置；显式 --seed 时关闭随机种子。
_GENERATION_DEFAULTS: dict[str, Any] = {
    "random_counts": True,
    "randomize_seed": True,
    "min_per_class": 1,
    "max_per_class": 2,
    "total_min": 10,
    "total_max": 16,
    "min_spacing": 0.075,
    "min_radius": 0.20,
}

# 视觉参数默认表（CHG-002）。全部为纯数值/枚举，零外部资产。
# 相机默认值搬自 scene_mjcf.py 原硬编码 pos/look/fovy，xyaxes 算法不变。
_VISUAL_DEFAULTS: dict[str, Any] = {
    "camera": {"pos": [0.85, -1.05, 0.88], "look": [0.00, 0.00, 0.52],
               "fovy": 40.0},
    "lights": {
        "key": {"pos": [1.10, -1.30, 1.00], "target": [0.00, 0.00, 0.45],
                "intensity": 1.05, "castshadow": True, "directional": True,
                "color": [1.00, 0.96, 0.90]},
        "fill": {"pos": [-0.90, 0.60, 1.20], "target": [0.00, 0.00, 0.45],
                 "intensity": 0.35, "castshadow": False, "directional": True,
                 "color": [0.78, 0.87, 1.00]},
        "rim": {"pos": [0.10, 0.95, 1.05], "target": [0.00, 0.00, 0.45],
                "intensity": 0.25, "castshadow": False, "directional": True,
                "color": [0.92, 0.95, 1.00]},
    },
    "materials": {
        "apple": {"color": [0.86, 0.16, 0.14, 1.0],
                  "specular": 0.70, "shininess": 0.85},
        "banana": {"color": [0.95, 0.78, 0.10, 1.0],
                   "specular": 0.55, "shininess": 0.60},
        "orange": {"color": [0.95, 0.48, 0.10, 1.0],
                   "specular": 0.75, "shininess": 0.90},
        "mandarin": {"color": [0.96, 0.62, 0.12, 1.0],
                     "specular": 0.70, "shininess": 0.85},
        "pomelo": {"color": [0.86, 0.90, 0.45, 1.0],
                   "specular": 0.55, "shininess": 0.70},
        "plum": {"color": [0.48, 0.22, 0.60, 1.0],
                 "specular": 0.65, "shininess": 0.80},
        "pear": {"color": [0.72, 0.85, 0.30, 1.0],
                 "specular": 0.60, "shininess": 0.75},
        "grape": {"color": [0.42, 0.24, 0.62, 1.0],
                  "specular": 0.70, "shininess": 0.85},
        "peach": {"color": [0.96, 0.68, 0.68, 1.0],
                  "specular": 0.55, "shininess": 0.70},
        "kiwi": {"color": [0.54, 0.60, 0.36, 1.0],
                 "specular": 0.50, "shininess": 0.65},
        "arm": {"color": [0.30, 0.36, 0.45, 1.0],
                "specular": 0.85, "shininess": 0.95},
        "joint": {"color": [0.92, 0.70, 0.20, 1.0],
                  "specular": 0.90, "shininess": 0.95},
        # CHG-005：机械臂细节材质（深色结构件 / 浅色护板 / 金属 / 橡胶 / 关节高光）。
        "arm_dark": {"color": [0.17, 0.20, 0.25, 1.0],
                     "specular": 0.55, "shininess": 0.70},
        "arm_light": {"color": [0.62, 0.67, 0.74, 1.0],
                      "specular": 0.80, "shininess": 0.90},
        "metal": {"color": [0.76, 0.78, 0.82, 1.0],
                  "specular": 0.95, "shininess": 0.98},
        "rubber": {"color": [0.09, 0.10, 0.11, 1.0],
                   "specular": 0.10, "shininess": 0.15},
        "joint_accent": {"color": [0.86, 0.52, 0.16, 1.0],
                         "specular": 0.88, "shininess": 0.92},
        "table": {"color": [0.27, 0.29, 0.32, 1.0],
                  "specular": 0.02, "shininess": 0.05},
        "ground": {"color": [0.35, 0.37, 0.39, 1.0],
                   "specular": 0.02, "shininess": 0.05},
        "bin": {"color": [0.45, 0.50, 0.58, 1.0],
                "specular": 0.60, "shininess": 0.70},
        "bin_apple": {"color": [0.70, 0.22, 0.20, 1.0],
                      "specular": 0.45, "shininess": 0.55},
        "bin_banana": {"color": [0.78, 0.64, 0.16, 1.0],
                       "specular": 0.45, "shininess": 0.55},
        "bin_orange": {"color": [0.82, 0.42, 0.14, 1.0],
                       "specular": 0.45, "shininess": 0.55},
        "bin_mandarin": {"color": [0.88, 0.55, 0.16, 1.0],
                         "specular": 0.45, "shininess": 0.55},
        "bin_pomelo": {"color": [0.78, 0.82, 0.38, 1.0],
                       "specular": 0.45, "shininess": 0.55},
        "bin_plum": {"color": [0.46, 0.30, 0.55, 1.0],
                     "specular": 0.45, "shininess": 0.55},
        "bin_pear": {"color": [0.66, 0.76, 0.32, 1.0],
                     "specular": 0.45, "shininess": 0.55},
        "bin_grape": {"color": [0.44, 0.30, 0.58, 1.0],
                      "specular": 0.45, "shininess": 0.55},
        "bin_peach": {"color": [0.86, 0.60, 0.60, 1.0],
                      "specular": 0.45, "shininess": 0.55},
        "bin_kiwi": {"color": [0.54, 0.60, 0.36, 1.0],
                     "specular": 0.45, "shininess": 0.55},
        "stem": {"color": [0.24, 0.34, 0.18, 1.0],
                 "specular": 0.25, "shininess": 0.30},
    },
    "shadows": True,
    "fruit_detail": True,
}

# 迁移默认值；缺失字段一律取此表中的值，不覆盖源文件。
# CHG-001 新增 dashboard，CHG-002 新增 visual；既有字段取值一个不改。
_DEFAULTS: dict[str, Any] = {
    "config_version": 1,
    "seed": 20261126,
    "dt": 0.002,
    "fruits": {cls: 1 for cls in VALID_CLASSES},
    "generation": _GENERATION_DEFAULTS,
    "spawn_area": {"x": [-0.30, 0.30], "y": [-0.30, -0.05], "table_z": 0.40},
    "arm": {
        "shoulder": [0.0, 0.0, 0.60],
        "l1": 0.35,
        "l2": 0.30,
        "q_limits": {
            "base": [-3.14, 3.14],
            "shoulder": [-2.2, 2.2],
            "elbow": [-2.6, 2.6],
        },
        "approach_z": 0.12,
    },
    "bins": [
        {"class": cls, "center": [round(-0.4725 + i * 0.105, 4), 0.15],
         "half": [0.045, 0.09], "floor_z": 0.40, "top_z": 0.48}
        for i, cls in enumerate(VALID_CLASSES)
    ],
    "control": {"kp": 120.0, "kd": 12.0, "settle_steps": 50},
    "grasp": {"carry_tol": 0.01, "finger_travel": 0.012},
    "recording": {"enabled": True, "fps": 10, "width": 640, "height": 480,
                  "max_seconds": 12},
    "output_dir": "local/chroma",
    # 新增：本地网页看板。监听地址不是配置字段（代码常量 127.0.0.1）。
    "dashboard": {
        "enabled": True,
        "port": 8765,
        "max_clients": 4,
        "queue_size": 256,
        "push_interval_ms": 100,
    },
    # CHG-002：渲染真实感参数（零外部资产、零新依赖）
    "visual": _VISUAL_DEFAULTS,
}


@dataclass
class GenerationConfig:
    """每次生成的随机数量/位置参数（CHG-004）。

    `random_counts=True` 时按 min/max 采样每类数量，并约束总数区间。
    `randomize_seed=True` 时每次生成递增 seed；命令行显式 --seed 会关闭此项。
    """

    random_counts: bool
    randomize_seed: bool
    min_per_class: int
    max_per_class: int
    total_min: int
    total_max: int
    min_spacing: float
    min_radius: float


@dataclass
class SpawnArea:
    x: list[float]
    y: list[float]
    table_z: float


@dataclass
class ArmConfig:
    shoulder: list[float]
    l1: float
    l2: float
    q_limits: dict[str, list[float]]
    approach_z: float


@dataclass
class BinConfig:
    cls: str
    center: list[float]
    half: list[float]
    floor_z: float
    top_z: float

    @property
    def bx(self) -> float:
        return self.center[0]

    @property
    def by(self) -> float:
        return self.center[1]

    @property
    def hx(self) -> float:
        return self.half[0]

    @property
    def hy(self) -> float:
        return self.half[1]


@dataclass
class ControlConfig:
    kp: float
    kd: float
    settle_steps: int


@dataclass
class GraspConfig:
    carry_tol: float
    finger_travel: float


@dataclass
class RecordingConfig:
    enabled: bool
    fps: int
    width: int
    height: int
    max_seconds: int


@dataclass
class DashboardConfig:
    """看板配置；注意：监听地址固定为回环常量，不在此表内。"""

    enabled: bool
    port: int
    max_clients: int
    queue_size: int
    push_interval_ms: int


@dataclass
class CameraVisualConfig:
    """离屏渲染相机：pos/look 决定朝向，xyaxes 算法固定不变。"""

    pos: list[float]
    look: list[float]
    fovy: float


@dataclass
class LightVisualConfig:
    """单组灯光：pos→target 决定朝向；intensity/castshadow/directional 直译 MJCF。"""

    pos: list[float]
    target: list[float]
    intensity: float
    castshadow: bool
    directional: bool
    color: list[float]


@dataclass
class MaterialVisualConfig:
    """传统 Phong 材质：rgba + specular/shininess，MuJoCo 4.0.1 原生支持。"""

    color: list[float]
    specular: float
    shininess: float


@dataclass
class VisualConfig:
    """CHG-002 渲染参数：相机、灯光、材质、阴影总开关、视觉细节开关。"""

    camera: CameraVisualConfig
    lights: dict[str, LightVisualConfig]
    materials: dict[str, MaterialVisualConfig]
    shadows: bool
    fruit_detail: bool


def _default_visual() -> VisualConfig:
    """AppConfig 手工构造时的兜底默认值（正常路径由校验器从配置生成）。"""
    d = _VISUAL_DEFAULTS
    return VisualConfig(
        camera=CameraVisualConfig(list(d["camera"]["pos"]),
                                  list(d["camera"]["look"]),
                                  d["camera"]["fovy"]),
        lights={k: LightVisualConfig(list(v["pos"]), list(v["target"]),
                                     v["intensity"], v["castshadow"],
                                     v["directional"], list(v["color"]))
                for k, v in d["lights"].items()},
        materials={k: MaterialVisualConfig(list(v["color"]), v["specular"],
                                           v["shininess"])
                   for k, v in d["materials"].items()},
        shadows=bool(d["shadows"]),
        fruit_detail=bool(d["fruit_detail"]),
    )


def _default_generation() -> GenerationConfig:
    d = _GENERATION_DEFAULTS
    return GenerationConfig(
        random_counts=bool(d["random_counts"]),
        randomize_seed=bool(d["randomize_seed"]),
        min_per_class=int(d["min_per_class"]),
        max_per_class=int(d["max_per_class"]),
        total_min=int(d["total_min"]),
        total_max=int(d["total_max"]),
        min_spacing=float(d["min_spacing"]),
        min_radius=float(d["min_radius"]),
    )


@dataclass
class AppConfig:
    config_version: int
    seed: int
    dt: float
    fruits: dict[str, int]
    spawn_area: SpawnArea
    arm: ArmConfig
    bins: list[BinConfig]
    control: ControlConfig
    grasp: GraspConfig
    recording: RecordingConfig
    output_dir: str
    generation: GenerationConfig = field(default_factory=_default_generation)
    output_path: Path = field(default_factory=lambda: Path("outputs"))
    dashboard: DashboardConfig = field(
        default_factory=lambda: DashboardConfig(True, 8765, 4, 256, 100))
    visual: VisualConfig = field(default_factory=_default_visual)

    @property
    def fruit_count(self) -> int:
        return sum(self.fruits.values())

    def bin_for_class(self, cls: str) -> BinConfig:
        for b in self.bins:
            if b.cls == cls:
                return b
        raise KeyError(cls)
