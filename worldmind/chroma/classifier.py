"""颜色 + 形状规则分类器（不做图像识别）。

对应 docs/02-design.md 第 6.3.1 节：CLASS_RULES 为常量查找表，
同一 (color, shape) 恒返回同一类别，未命中返回 E_CLASS_UNKNOWN。
"""

from __future__ import annotations

from dataclasses import dataclass

from .errors import ErrCode, Result, fail, ok

CLASS_RULES: dict[tuple[str, str], str] = {
    ("red", "sphere"): "apple",
    ("yellow", "capsule"): "banana",
    ("orange", "sphere"): "orange",
    ("tangerine", "sphere"): "mandarin",
    ("chartreuse", "sphere"): "pomelo",
    ("purple", "sphere"): "plum",
    ("lime", "sphere"): "pear",
    ("violet", "sphere"): "grape",
    ("pink", "sphere"): "peach",
    ("olive", "sphere"): "kiwi",
}


@dataclass(frozen=True)
class FruitAttrs:
    color: str
    shape: str
    fruit_id: str = ""


def classify(attrs: FruitAttrs) -> Result[str]:
    label = CLASS_RULES.get((attrs.color, attrs.shape))
    if label is None:
        return fail(ErrCode.E_CLASS_UNKNOWN,
                    f"未知属性组合 ({attrs.color}, {attrs.shape}) "
                    f"[fruit_id={attrs.fruit_id}]")
    return ok(label)
