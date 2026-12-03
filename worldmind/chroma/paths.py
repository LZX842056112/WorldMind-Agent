"""项目根定位与输出路径沙箱（P0-2）。

由 `config.py` facade 转出，对外名字保持 `PROJECT_ROOT` / `resolve_project_path`。
安全语义与首版一致：拒绝绝对路径、拒绝含 .. 的路径、拒绝解析后落在项目根之外的
路径，并拒绝项目根本身（除非显式 allow_root）。
"""

from __future__ import annotations

from pathlib import Path

from .errors import ErrCode, Result, fail, ok

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def resolve_project_path(raw: str, *, allow_root: bool = False) -> Result[Path]:
    """把用户给出的相对路径解析为项目内的绝对路径。

    P0-2：拒绝绝对路径、.. 越界以及解析后落在项目根之外的路径。
    """
    if not isinstance(raw, str) or not raw.strip():
        return fail(ErrCode.E_CONFIG_INVALID, "路径必须是非空字符串")
    p = Path(raw)
    if p.is_absolute():
        return fail(ErrCode.E_CONFIG_INVALID, f"拒绝绝对路径: {raw}")
    if ".." in p.parts:
        return fail(ErrCode.E_CONFIG_INVALID, f"拒绝包含 .. 的路径: {raw}")
    try:
        resolved = (PROJECT_ROOT / p).resolve()
    except OSError as exc:
        return fail(ErrCode.E_CONFIG_INVALID, f"路径解析失败: {exc}")
    if not resolved.is_relative_to(PROJECT_ROOT):
        return fail(ErrCode.E_CONFIG_INVALID, f"路径越出项目根: {raw}")
    if not allow_root and resolved == PROJECT_ROOT:
        return fail(ErrCode.E_CONFIG_INVALID, "路径不得为项目根目录本身")
    return ok(resolved)
