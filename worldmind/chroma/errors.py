"""统一错误码与 Result[T] 返回结构。

对应 docs/02-design.md 第 6.1 节。所有业务函数均返回 Result，
调用方必须先检查 ok 再使用 data。
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Generic, TypeVar

T = TypeVar("T")


class ErrCode(IntEnum):
    """设计 6.1 节定义的全部错误码，数值不得改动。"""

    E_OK = 0
    E_CONFIG_INVALID = 1001
    E_DEPENDENCY_MISSING = 1002
    E_SCENE_BUILD = 2001
    E_UNREACHABLE = 2002
    E_GRASP_TIMEOUT = 2003
    E_CLASS_UNKNOWN = 3001
    E_PLACE_MISS = 3002
    E_RENDER_INIT = 4001
    E_GIF_WRITE = 4002
    E_ALL_RETRIES_EXHAUSTED = 5001


@dataclass(frozen=True)
class Result(Generic[T]):
    """统一返回结构 {ok, code, message, data}。"""

    ok: bool
    code: int
    message: str
    data: T | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "code": int(self.code),
            "message": self.message,
            "data": self.data,
        }


def ok(data: T | None = None, message: str = "ok") -> Result[T]:
    return Result(True, int(ErrCode.E_OK), message, data)


def fail(code: ErrCode | int, message: str) -> Result[Any]:
    return Result(False, int(code), message, None)


CODE_NAMES = {int(c): c.name for c in ErrCode}


def code_name(code: int) -> str:
    return CODE_NAMES.get(int(code), f"E_UNKNOWN_{code}")
