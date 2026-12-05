"""Lightweight dependency preflight; does not initialize the render context."""
from importlib.util import find_spec
from pathlib import Path


def physical_available(root: Path) -> tuple[bool, str]:
    for dependency in ("mujoco", "torch"):
        if find_spec(dependency) is None:
            return False, f"缺少 {dependency}"
    if not (root / "artifacts" / "v13_candidate.pt").is_file():
        return False, "缺少 GRU 模型权重"
    return True, "依赖及权重文件存在；尚未检查 OpenGL 或模型加载"
