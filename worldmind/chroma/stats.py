"""统计结构、控制台摘要与 JSON 输出。

对应 docs/02-design.md 第 6.2 节 write_stats 与 REQ-007；
CHG-001 增补：`retry_count` 与 `timing.no_retry/with_retry` 双口径聚合
（CHG-REQ-004 / CHG-NFR-001 / CHG-NFR-002）。既有字段与键名一律保留。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .config import VALID_CLASSES
from .errors import Result, code_name, fail, ok
from .io_utils import write_json_atomic


@dataclass
class AttemptRecord:
    attempt_no: int
    fruit_id: str
    pred_cls: str
    landed_cls: str | None
    ok: bool
    code: int
    message: str
    elapsed_sim_s: float
    degraded: bool = False
    retries: int = 0
    approach_s: float = 0.0
    place_s: float = 0.0

    @property
    def retried(self) -> bool:
        """CHG-001 语义字段：`retried = (retries > 0)`，原 `retries` 保留原值。"""
        return self.retries > 0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "code_name": code_name(self.code),
                "retried": self.retried}


def _group(values: list[float]) -> dict[str, Any]:
    n = len(values)
    return {
        "count": n,
        "avg_s": round(sum(values) / n, 6) if n else 0.0,
        "max_s": round(max(values), 6) if n else 0.0,
    }


@dataclass
class SortStats:
    attempts: list[AttemptRecord] = field(default_factory=list)
    successes: int = 0
    success_rate: float = 0.0
    total_sim_s: float = 0.0
    avg_sim_s: float = 0.0
    max_sim_s: float = 0.0
    degraded_count: int = 0
    recording: dict[str, Any] = field(default_factory=dict)
    # CHG-001 新增（附加键，不改既有键名）
    retry_count: int = 0
    timing: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_records(cls, records: list[AttemptRecord]) -> "SortStats":
        successes = sum(1 for r in records if r.ok)
        n = len(records)
        elapsed = [r.elapsed_sim_s for r in records]
        no_retry = [r.elapsed_sim_s for r in records if r.retries == 0]
        with_retry = [r.elapsed_sim_s for r in records if r.retries > 0]
        return cls(
            attempts=list(records),
            successes=successes,
            success_rate=round(successes / n, 6) if n else 0.0,
            total_sim_s=round(sum(elapsed), 6),
            avg_sim_s=round(sum(elapsed) / n, 6) if n else 0.0,
            max_sim_s=round(max(elapsed), 6) if elapsed else 0.0,
            degraded_count=sum(1 for r in records if r.degraded),
            retry_count=sum(1 for r in records if r.retries > 0),
            timing={"no_retry": _group(no_retry), "with_retry": _group(with_retry)},
        )

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["attempts"] = [r.to_dict() for r in self.attempts]
        return d

    def class_counts(self) -> dict[str, int]:
        """全部类别入箱成功计数（供看板只读展示，与 stats.json 同源）。"""
        out = {cls: 0 for cls in VALID_CLASSES}
        for r in self.attempts:
            if r.ok and r.landed_cls in out:
                out[r.landed_cls] += 1
        return out


def stats_payload(stats: SortStats) -> dict[str, Any]:
    """看板只读摘要：与 `stats.json` 同一 `SortStats` 对象导出，前端不重算。"""
    return {
        "attempts": len(stats.attempts),
        "successes": stats.successes,
        "success_rate": stats.success_rate,
        "degraded_count": stats.degraded_count,
        "retry_count": stats.retry_count,
        "timing": stats.timing,
        "class_counts": stats.class_counts(),
    }


def print_summary(stats: SortStats) -> None:
    print("[STATS] 尝试数={attempts} 成功数={successes} 成功率={rate:.1%}".format(
        attempts=len(stats.attempts),
        successes=stats.successes,
        rate=stats.success_rate,
    ))
    print("[STATS] 总仿真耗时={total:.3f}s 单次平均={avg:.3f}s 单次最大={mx:.3f}s "
          "降级次数={deg}".format(
              total=stats.total_sim_s,
              avg=stats.avg_sim_s,
              mx=stats.max_sim_s,
              deg=stats.degraded_count,
          ))
    nr = stats.timing.get("no_retry", {})
    wr = stats.timing.get("with_retry", {})
    print("[STATS] 重试次数={retry} 无重试单次平均={nravg:.3f}s 最大={nrmax:.3f}s "
          "(n={nrn}) 含重试单次平均={wravg:.3f}s 最大={wrmax:.3f}s (n={wrn})".format(
              retry=stats.retry_count,
              nravg=nr.get("avg_s", 0.0), nrmax=nr.get("max_s", 0.0),
              nrn=nr.get("count", 0),
              wravg=wr.get("avg_s", 0.0), wrmax=wr.get("max_s", 0.0),
              wrn=wr.get("count", 0),
          ))


def write_stats(stats: SortStats, path: Path) -> Result[None]:
    """打印摘要并原子写入 JSON；路径由调用方完成沙箱校验。"""
    print_summary(stats)
    res = write_json_atomic(stats.to_dict(), path)
    if not res.ok:
        return fail(res.code, f"统计写入失败: {res.message}")
    print(f"[INFO] 统计已写入 {path}")
    return ok(None)
