"""原子写入工具（CHG-001 新增）。

目的：中断不产生半文件（CHG-REQ-012）。做法统一为「同目录临时文件 + os.replace」：
`os.replace` 在同一文件系统上是原子替换，旧文件要么完整保留、要么被完整替换。
只用标准库，不含任何网络 import。
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

from .errors import ErrCode, Result, fail, ok


def temp_sibling(path: Path, tag: str = "tmp") -> Path:
    """返回与目标同目录的临时文件名（避免跨盘替换丢原子性）。"""
    token = secrets.token_hex(4)
    return path.parent / f".{path.name}.{os.getpid()}.{token}.{tag}"


def replace_atomic(tmp_path: Path, path: Path) -> None:
    """把临时文件替换为正式文件；同目录下 os.replace 是原子操作。"""
    os.replace(tmp_path, path)


def write_json_atomic(payload: Any, path: Path) -> Result[None]:
    """原子写 JSON：临时文件写成功后 os.replace，失败时原文件保持不变。"""
    tmp = temp_sibling(path, "json")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2, sort_keys=True)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        replace_atomic(tmp, path)
    except (OSError, TypeError, ValueError) as exc:
        # 清理残留临时文件；原文件在上面的 replace 之前从未被触碰。
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return fail(ErrCode.E_CONFIG_INVALID, f"JSON 原子写失败: {exc}")
    return ok(None)
