"""看板实时 3D 帧通道（CHG-003）。

设计要点：
- **独立于 GIF recorder**：GIF 仍按「首个完整周期 + 2 s」窗口采样 110 帧 / 11 s；
  本通道按仿真时间 0.1 s 采样**整个**分拣周期，只服务于看板，不改 GIF 采样与产物。
- **渲染异步化**：`tick()` 在主线程只做一次 qpos/qvel 拷贝（微秒级）；真正的
  `update_scene + render + JPEG` 在独立守护线程中用 **MjData 副本**完成，避免把
  ~25 ms/帧的 GPU 开销塞进分拣主循环（实测同步渲染会让看板轮次墙钟 33s→66s）。
- **JPEG 走独立 HTTP 端点** `/api/frame`：单帧 ~11 KB，塞不进 SSE 的 4 KB 白名单事件；
  最新帧只放进线程安全的 `FrameStore`，由 dashboard 线程读取返回。
- **默认不渲染**：`--no-dashboard` 时 `FrameStore` 不创建、`LiveFrameChannel` 不构造，
  纯 CLI 零额外渲染开销。
- **CHG-005 常驻通道**：看板开启时通道由会话主循环持有（待机 → 布局编辑 → 分拣 →
  ⑤ 本轮完成），待机期用 `tick(sim, force=True)` 按墙钟 10 Hz 采样，不再只在
  `run_sort` 内存在。场景模型被替换（REGENERATE / 重跑）时 `tick` 检测到
  `sim.model` 变化会自动重启渲染线程，绝不拿旧模型渲染新场景。
- **静默降级**：渲染/编码异常只计数，不抛进分拣主流程（D6 思路）；
  `close()` 停线程并释放 OpenGL 上下文，杜绝泄漏。
- 零新增依赖：`mujoco.Renderer` + Pillow（均已在 requirements 中）。
"""

from __future__ import annotations

import io
import threading
import time
from typing import Any

import numpy as np

DEFAULT_WIDTH = 480
DEFAULT_HEIGHT = 360
DEFAULT_FPS = 10.0
DEFAULT_QUALITY = 70


class FrameStore:
    """线程安全的「最新一帧」容器：渲染线程写，HTTP 线程读。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._frames = 0
        self._errors = 0
        self._sequence = 0

    def put(self, jpeg: bytes) -> None:
        with self._lock:
            self._jpeg = jpeg
            self._frames += 1
            self._sequence += 1

    def get(self) -> bytes | None:
        return self.latest()[0]

    def latest(self) -> tuple[bytes | None, int]:
        """在同一个锁内读取帧内容和序号。"""
        with self._lock:
            return self._jpeg, self._sequence

    def clear(self) -> None:
        with self._lock:
            self._jpeg = None

    def note_error(self) -> None:
        with self._lock:
            self._errors += 1

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"frames": self._frames, "errors": self._errors,
                    "sequence": self._sequence,
                    "has_frame": self._jpeg is not None}


class LiveFrameChannel:
    """按仿真时间采样、后台线程渲染的 10 Hz JPEG 帧通道；失败静默降级。"""

    def __init__(self, store: FrameStore | None, *, width: int = DEFAULT_WIDTH,
                 height: int = DEFAULT_HEIGHT, fps: float = DEFAULT_FPS,
                 quality: int = DEFAULT_QUALITY) -> None:
        self.store = store
        self._enabled = store is not None
        self._width = int(width)
        self._height = int(height)
        self._interval = 1.0 / max(1.0, float(fps))
        self._quality = int(quality)
        self._last_t = -1.0e9
        self._condition = threading.Condition()
        self._pending: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._thread: threading.Thread | None = None
        self._worker_stop = threading.Event()   # 每个渲染线程一份停止信号
        self._model: Any | None = None          # 当前渲染线程绑定的模型
        self._stop = threading.Event()          # 通道级停止标记
        self._closed = False
        self._last_render_wall = 0.0

    @property
    def enabled(self) -> bool:
        return self._enabled and not self._closed

    def reset(self) -> None:
        """丢弃待渲染快照，重置仿真采样时间。"""
        self._last_t = -1.0e9
        with self._condition:
            self._pending = None
            self._condition.notify_all()

    def tick(self, sim: Any, force: bool = False) -> None:
        """采样仿真状态。`force=True` 时跳过仿真时间节流。"""
        if not self.enabled or self.store is None:
            return
        now = float(sim.data.time)
        if not force and now - self._last_t + 1e-12 < self._interval:
            return
        self._last_t = now
        try:
            # 只拷贝仿真状态，不在此处做 GPU 渲染。
            snapshot = (np.array(sim.data.qpos, dtype=float),
                        np.array(sim.data.qvel, dtype=float),
                        np.array(sim.data.ctrl, dtype=float),
                        np.array(sim.data.eq_active, dtype=int))
            # 先停旧模型的线程，再发布新模型的状态。
            self._ensure_worker(sim.model)
            with self._condition:
                if self._closed:
                    return
                was_empty = self._pending is None
                self._pending = snapshot           # 后到的覆盖先到的
                if was_empty:
                    self._condition.notify()
        except Exception:
            if self.store is not None:
                self.store.note_error()

    def _ensure_worker(self, model: Any) -> None:
        """按需启动渲染线程；模型被替换时先停旧线程再起新线程。"""
        if self._thread is not None and self._model is not model:
            # 场景模型被替换（REGENERATE / 重跑）：旧线程绑定的模型已失效。
            self._stop_worker()
        with self._condition:
            if self._thread is None and not self._stop.is_set():
                stop = threading.Event()
                self._worker_stop = stop
                self._model = model
                self._thread = threading.Thread(
                    target=self._worker, args=(model, stop),
                    name="live-frame-renderer", daemon=True)
                self._thread.start()

    def _stop_worker(self) -> None:
        """停掉当前渲染线程并释放其 OpenGL 上下文（幂等、有界等待）。"""
        with self._condition:
            self._worker_stop.set()
            self._pending = None
            thread, self._thread = self._thread, None
            self._model = None
            self._condition.notify_all()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)

    def _worker(self, model: Any, stop: threading.Event) -> None:
        """后台渲染线程：用 MjData 副本重建姿态，按墙钟 ≤10 Hz 渲染并编码。"""
        import mujoco
        from PIL import Image

        renderer: Any | None = None
        data: Any | None = None
        try:
            renderer = mujoco.Renderer(
                model, height=self._height, width=self._width)
            data = mujoco.MjData(model)
            while True:
                with self._condition:
                    while not stop.is_set():
                        if self._pending is None:
                            self._condition.wait()
                            continue
                        # 邮箱保留最新快照，只等待下一个墙钟渲染时刻。
                        wall = time.monotonic()
                        delay = self._last_render_wall + 0.1 - wall
                        if delay > 0:
                            self._condition.wait(timeout=delay)
                            continue
                        pending = self._pending
                        self._pending = None
                        self._last_render_wall = wall
                        break
                    else:
                        return
                try:
                    qpos, qvel, ctrl, eq_active = pending
                    data.qpos[:] = qpos
                    data.qvel[:] = qvel
                    data.ctrl[:] = ctrl
                    data.eq_active[:] = eq_active
                    mujoco.mj_forward(model, data)
                    renderer.update_scene(data, camera="demo_cam")
                    rgb = np.asarray(renderer.render(), dtype=np.uint8)
                    buf = io.BytesIO()
                    Image.fromarray(rgb).save(buf, format="JPEG",
                                              quality=self._quality)
                    if self.store is not None and not stop.is_set():
                        self.store.put(buf.getvalue())
                except Exception:
                    if self.store is not None:
                        self.store.note_error()
        except Exception:
            if self.store is not None:
                self.store.note_error()
        finally:
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass

    def close(self) -> None:
        """停后台线程并释放渲染上下文；可重复调用。"""
        self._closed = True
        self._stop.set()
        self._stop_worker()
