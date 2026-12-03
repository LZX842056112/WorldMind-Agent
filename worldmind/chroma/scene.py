"""场景门面（facade）：对外名字不变，内部转调 scene_model / scene_mjcf。

CHG-001 拆分：数据模型与确定性采样在 `scene_model`，MJCF 生成、`build_scene`
与 `reset_simulation` 在 `scene_mjcf`。调用方（sorter / controller / main /
tests）的 `from scene import ...` 无需修改。
"""

from __future__ import annotations

from .scene_mjcf import (  # noqa: F401  （对外再导出）
    _build_xml,
    _fmt,
    apply_move,
    apply_random_layout,
    build_scene,
    fruit_positions,
    reset_fruits,
    reset_simulation,
    sync_initial_state,
)
from .scene_model import (  # noqa: F401  （对外再导出）
    FRUIT_LABELS,
    FRUIT_SPECS,
    Fruit,
    SceneBundle,
    SimHandle,
    generate_fruits,
    sample_counts,
    sample_positions_for_fruits,
)

__all__ = [
    "FRUIT_LABELS", "FRUIT_SPECS", "Fruit", "SceneBundle", "SimHandle",
    "build_scene", "reset_simulation", "generate_fruits", "sample_counts",
    "sample_positions_for_fruits", "fruit_positions", "reset_fruits",
    "sync_initial_state", "apply_move", "apply_random_layout",
]
