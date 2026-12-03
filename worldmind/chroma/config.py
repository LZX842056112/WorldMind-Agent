"""配置门面（facade）：对外名字不变，内部转调拆分后的三个模块。

CHG-001 拆分：`paths`（项目根与路径沙箱）、`config_schema`（默认值与
dataclass）、`config_validation`（白名单与范围校验）。本文件只保留
`load_config` 的读取职责与对外再导出，调用方无需修改。

安全约束不变：配置只接受白名单键；JSON 走标准库 json，不使用 pickle/eval/exec；
路径一律相对项目根，拒绝绝对路径与 .. 越界。
"""

from __future__ import annotations

import json

from .config_schema import (  # noqa: F401  （对外再导出）
    _DEFAULTS,
    SUPPORTED_VERSION,
    VALID_CLASSES,
    AppConfig,
    ArmConfig,
    BinConfig,
    CameraVisualConfig,
    ControlConfig,
    DashboardConfig,
    GenerationConfig,
    GraspConfig,
    LightVisualConfig,
    MaterialVisualConfig,
    RecordingConfig,
    SpawnArea,
    VisualConfig,
    _VISUAL_DEFAULTS,
)
from .config_validation import (  # noqa: F401  （对外再导出，便于既有测试引用）
    _check_keys,
    _integer,
    _interval,
    _number,
    _validate_config,
    _vec,
)
from .errors import ErrCode, Result, fail
from .paths import PROJECT_ROOT, resolve_project_path  # noqa: F401

DEFAULT_CONFIG_PATH = "worldmind/chroma/configs/default.json"

__all__ = [
    "PROJECT_ROOT", "SUPPORTED_VERSION", "VALID_CLASSES", "AppConfig",
    "ArmConfig", "BinConfig", "ControlConfig", "DashboardConfig",
    "GenerationConfig",
    "GraspConfig", "RecordingConfig", "SpawnArea", "_DEFAULTS",
    "CameraVisualConfig", "LightVisualConfig", "MaterialVisualConfig",
    "VisualConfig", "_VISUAL_DEFAULTS",
    "load_config", "resolve_project_path",
]


def load_config(path: str = DEFAULT_CONFIG_PATH) -> Result[AppConfig]:
    """从项目内的 JSON 文件加载配置；路径与内容均受白名单校验。"""
    rp = resolve_project_path(path, allow_root=False)
    if not rp.ok:
        return fail(rp.code, rp.message)
    cfg_path = rp.data
    if not cfg_path.is_file():
        return fail(ErrCode.E_CONFIG_INVALID, f"配置文件不存在: {cfg_path}")
    try:
        with cfg_path.open("r", encoding="utf-8") as fh:
            raw = json.load(fh)
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        return fail(ErrCode.E_CONFIG_INVALID, f"配置文件读取/解析失败: {exc}")
    if not isinstance(raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "配置根节点必须是对象")
    return _validate_config(raw)
