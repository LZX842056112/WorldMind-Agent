"""MuJoCo 离屏渲染采样与 imageio GIF 编码（D1 可降级）。

对应 docs/02-design.md 第 6.3.5 节：640x480、10 FPS、帧上限 120、
每 0.1 s 仿真时间采一帧。任何录制故障均返回错误码，由调用方降级，
不向分拣主流程抛出异常。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import AppConfig, RecordingConfig
from .errors import ErrCode, Result, fail, ok
from .io_utils import replace_atomic, temp_sibling
from .scene import SimHandle

MAX_FRAMES = 120


@dataclass
class RecorderHandle:
    cfg: RecordingConfig
    max_frames: int
    frames: list[np.ndarray] = field(default_factory=list)
    renderer: Any | None = None
    last_sample_time: float = -1.0
    skipped: int = 0
    degraded: bool = False
    last_error: int = int(ErrCode.E_OK)

    @property
    def sample_interval(self) -> float:
        return 1.0 / float(self.cfg.fps)


@dataclass
class RecordResult:
    fps: int
    frames: int
    duration_s: float
    path: str
    width: int
    height: int
    skipped: int = 0


def start_recording(cfg: AppConfig) -> Result[RecorderHandle]:
    """创建帧缓存；渲染器在首帧时按实际模型惰性创建。"""
    rec = cfg.recording
    if not isinstance(rec.enabled, bool) or rec.fps <= 0:
        return fail(ErrCode.E_CONFIG_INVALID, "录制配置非法")
    if rec.width < 320 or rec.height < 240 or rec.fps > 30:
        return fail(ErrCode.E_CONFIG_INVALID, "录制参数超出允许范围")
    max_frames = min(MAX_FRAMES, rec.fps * rec.max_seconds)
    return ok(RecorderHandle(cfg=rec, max_frames=max_frames))


def record_frame(handle: RecorderHandle | None, sim: SimHandle) -> Result[None]:
    """按仿真时间节流采样一帧；超上限跳过并计数。"""
    if handle is None or handle.degraded:
        return ok(None)
    now = float(sim.data.time)
    if now - handle.last_sample_time + 1e-12 < handle.sample_interval:
        return ok(None)
    handle.last_sample_time = now

    if len(handle.frames) >= handle.max_frames:
        handle.skipped += 1
        return ok(None)

    if handle.renderer is None:
        try:
            import mujoco
            handle.renderer = mujoco.Renderer(
                sim.model, height=handle.cfg.height, width=handle.cfg.width)
        except Exception as exc:
            handle.degraded = True
            handle.last_error = int(ErrCode.E_RENDER_INIT)
            return fail(ErrCode.E_RENDER_INIT, f"离屏渲染初始化失败: {exc}")
    try:
        handle.renderer.update_scene(sim.data, camera="demo_cam")
        rgb = handle.renderer.render()
        handle.frames.append(np.asarray(rgb, dtype=np.uint8).copy())
    except Exception as exc:
        handle.degraded = True
        handle.last_error = int(ErrCode.E_RENDER_INIT)
        return fail(ErrCode.E_RENDER_INIT, f"帧采样失败: {exc}")
    return ok(None)


def close_recording(handle: RecorderHandle | None) -> None:
    """释放离屏渲染器。调用方可以在中断时安全调用。"""
    if handle is None or handle.renderer is None:
        return
    renderer, handle.renderer = handle.renderer, None
    try:
        renderer.close()
    except Exception:
        pass


def finalize_gif(handle: RecorderHandle | None, path: Path) -> Result[RecordResult]:
    """把帧缓存编码为 GIF；失败返回 E_GIF_WRITE 供 D1 降级。"""
    if handle is None:
        return fail(ErrCode.E_GIF_WRITE, "录制器未初始化")
    close_recording(handle)
    try:
        import imageio
    except ImportError as exc:
        handle.degraded = True
        handle.last_error = int(ErrCode.E_DEPENDENCY_MISSING)
        return fail(ErrCode.E_DEPENDENCY_MISSING, f"imageio 不可用: {exc}")
    if not handle.frames:
        return fail(ErrCode.E_GIF_WRITE, "没有可写入的帧")
    tmp = temp_sibling(path, "gif")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # imageio/Pillow 的 duration 单位是毫秒；显式传整数，避免 0.1 被
        # 当作 0.1 ms 截断成 0，导致 GIF 帧时长丢失。
        duration_ms = int(round(handle.sample_interval * 1000.0))
        # CHG-001：先写同目录临时文件，编码成功后 os.replace 原子替换，
        # 中断不会留下半截 GIF（文件名、格式、帧规格不变）。
        imageio.mimsave(
            str(tmp), handle.frames, format="GIF",
            duration=duration_ms, loop=0,
        )
        replace_atomic(tmp, path)
    except Exception as exc:
        handle.degraded = True
        handle.last_error = int(ErrCode.E_GIF_WRITE)
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        return fail(ErrCode.E_GIF_WRITE, f"GIF 写入失败: {exc}")

    n = len(handle.frames)
    result = RecordResult(
        fps=int(handle.cfg.fps),
        frames=n,
        duration_s=round(n * handle.sample_interval, 4),
        path=str(path),
        width=int(handle.cfg.width),
        height=int(handle.cfg.height),
        skipped=int(handle.skipped),
    )
    return ok(result)
