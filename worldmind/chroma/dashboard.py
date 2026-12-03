"""本地网页看板服务：仅监听 127.0.0.1 的 HTTP + SSE 只读推送 + 白名单控制接口。

设计依据：docs/chg001-design.md §3.1/§3.2/§6.3/§6.4、§9 威胁模型对齐、§11 技术选型。

硬边界（P0-1 / P0-3）：
- 绑定地址是**代码常量** `HOST = "127.0.0.1"`，不读配置、不设 CLI 覆盖，
  启动后用 `server_address` 做断言；
- 静态资源只有一个文件 `src/dashboard/index.html`（内存缓存，allowlist 之外一律 404），
  无 CDN、无外链字体/图标、无第三方 JS；
- 本模块是**唯一**允许 import `http.server` 的模块，核心分拣模块不 import 它；
- 出站请求 0：本模块没有任何 HTTP 客户端代码。

看板故障一律按 D6 降级：`start`/`stop` 失败返回 4001，由主程序关闭看板、核心继续。
"""

from __future__ import annotations

import errno
import json
import secrets
import socket
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from queue import Empty
from typing import Any
from urllib.parse import urlsplit

from .errors import ErrCode, Result, fail, ok
from .events import HEARTBEAT_S, EventBus, ControlQueue
from .live_frame import DEFAULT_FPS, DEFAULT_HEIGHT, DEFAULT_WIDTH, FrameStore
from .scene_model import FRUIT_SPECS

HOST = "127.0.0.1"          # 常量绑定，不来自配置、不允许命令行覆盖
ASSET_PATH = Path(__file__).resolve().parent / "dashboard" / "index.html"
ASSET_ROUTES = frozenset({"/", "/index.html"})
TOKEN_PLACEHOLDER = "__DASHBOARD_TOKEN__"
GEOMETRY_PLACEHOLDER = "__DASHBOARD_GEOMETRY__"
MAX_BODY_BYTES = 2048


@dataclass
class DashboardHandle:
    server: Any
    thread: threading.Thread
    port: int
    token: str
    bus: EventBus
    controls: ControlQueue


class _Runtime:
    """服务共享状态：令牌、静态资源缓存、连接计数与关闭信号。"""

    def __init__(self, cfg: Any, bus: EventBus, controls: ControlQueue,
                 token: str, html: bytes,
                 frame_store: FrameStore | None = None) -> None:
        self.cfg = cfg
        self.bus = bus
        self.controls = controls
        self.token = token
        self.html = html
        # CHG-003：最新 3D JPEG 帧（由分拣线程的 LiveFrameChannel 写入）
        self.frame_store = frame_store
        self.frame_tag_prefix = secrets.token_hex(8)
        self.stop_event = threading.Event()
        self._clients_lock = threading.Lock()
        self._clients = 0
        self.port = int(cfg.dashboard.port)
        self.push_interval_s = max(0.05, cfg.dashboard.push_interval_ms / 1000.0)

    # -- 来源校验（T-WEB-05 跨站请求） ------------------------------------
    def host_ok(self, host: str | None) -> bool:
        if not host:
            return False
        allowed = {f"127.0.0.1:{self.port}", f"localhost:{self.port}"}
        return host.strip().lower() in allowed

    def origin_ok(self, origin: str | None) -> bool:
        if origin is None:  # 同源导航 / 非浏览器客户端
            return True
        allowed = {f"http://127.0.0.1:{self.port}",
                   f"http://localhost:{self.port}"}
        return origin.strip().lower().rstrip("/") in allowed

    # -- 连接计数（max_clients，T-WEB-06） --------------------------------
    def add_client(self) -> bool:
        with self._clients_lock:
            if self._clients >= int(self.cfg.dashboard.max_clients):
                return False
            self._clients += 1
            return True

    def remove_client(self) -> None:
        with self._clients_lock:
            if self._clients > 0:
                self._clients -= 1

    @property
    def clients(self) -> int:
        with self._clients_lock:
            return self._clients


def _result(okflag: bool, code: int, message: str,
            data: Any = None) -> dict[str, Any]:
    return {"ok": okflag, "code": int(code), "message": message, "data": data}


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "FruitSortDashboard/1.0"

    # 访问日志不落控制台（避免刷屏）；真正的错误由调用路径留痕。
    def log_message(self, fmt: str, *args: Any) -> None:  # noqa: A003
        return

    # -- 工具 -------------------------------------------------------------
    @property
    def rt(self) -> _Runtime:
        return self.server.runtime  # type: ignore[attr-defined]

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _guard(self) -> bool:
        """Host/Origin 白名单；不通过时返回 403（无业务码）。"""
        if not self.rt.host_ok(self.headers.get("Host")):
            self._send_json(403, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                         "拒绝非本机 Host"))
            return False
        if not self.rt.origin_ok(self.headers.get("Origin")):
            self._send_json(403, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                         "拒绝跨站 Origin"))
            return False
        return True

    # -- GET --------------------------------------------------------------
    def do_GET(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path in ASSET_ROUTES:
            body = self.rt.html
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return
        if path == "/api/frame":
            # 无帧时返回 204。序号相同的帧可以用 304 确认。
            store = self.rt.frame_store
            jpeg, sequence = store.latest() if store is not None else (None, 0)
            if not jpeg:
                self.send_response(204)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                return
            tag = f'"{self.rt.frame_tag_prefix}-{sequence}"'
            validators = self.headers.get("If-None-Match", "").split(",")
            unchanged = any(value.strip().removeprefix("W/") in ("*", tag)
                            for value in validators)
            self.send_response(304 if unchanged else 200)
            self.send_header("ETag", tag)
            self.send_header("X-Frame-Sequence", str(sequence))
            self.send_header("Cache-Control", "no-store")
            if not unchanged:
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpeg)))
                self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if unchanged:
                return
            try:
                self.wfile.write(jpeg)
            except (BrokenPipeError, ConnectionResetError):
                self.close_connection = True
            return
        if path == "/api/snapshot":
            self._send_json(200, _result(True, int(ErrCode.E_OK), "ok",
                                         self.rt.bus.snapshot()))
            return
        if path == "/api/events":
            self._serve_events()
            return
        if path == "/api/control":
            self._send_json(405, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                         "仅支持 POST"))
            return
        self._send_json(404, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                     "资源不存在（仅允许单文件看板资源）"))

    # -- POST -------------------------------------------------------------
    def do_POST(self) -> None:  # noqa: N802
        if not self._guard():
            return
        path = urlsplit(self.path).path
        if path != "/api/control":
            if path in ASSET_ROUTES:
                self._send_json(405, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                             "静态资源仅支持 GET"))
            else:
                self._send_json(404, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                             "资源不存在"))
            return
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY_BYTES:
            self._send_json(400, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                         "请求体非法或过大"))
            return
        raw = self.rfile.read(length) if length else b"{}"
        try:
            body = json.loads(raw.decode("utf-8") or "{}")
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._send_json(200, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                         "请求体必须是 JSON 对象"))
            return
        if not isinstance(body, dict):
            self._send_json(200, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                         "请求体必须是 JSON 对象"))
            return
        res = self.rt.controls.submit(body.get("command"), body.get("token"),
                                      body.get("speed"), body=body)
        self._send_json(200, res.to_dict())

    def _method_not_allowed(self) -> None:
        if not self._guard():
            return
        self._send_json(405, _result(False, int(ErrCode.E_CONFIG_INVALID),
                                     "不支持的请求方法"))

    do_PUT = _method_not_allowed      # noqa: N815
    do_DELETE = _method_not_allowed   # noqa: N815
    do_PATCH = _method_not_allowed    # noqa: N815

    # -- SSE --------------------------------------------------------------
    def _write_sse(self, payload: dict[str, Any] | bytes) -> None:
        if isinstance(payload, bytes):
            data = payload
        else:
            data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        self.wfile.write(b"data: " + data + b"\n\n")
        self.wfile.flush()

    def _serve_events(self) -> None:
        rt = self.rt
        if not rt.add_client():
            self._send_json(503, _result(False, int(ErrCode.E_RENDER_INIT),
                                         "看板连接数已达上限"))
            return
        queue = rt.bus.subscribe(encoded=True)
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self.close_connection = True
            # 连接建立即推送第一帧全量快照（刷新/中断恢复，CHG-REQ-012）。
            self._write_sse(rt.bus.snapshot())
            last_snapshot = time.monotonic()
            last_beat = last_snapshot
            interval = rt.push_interval_s
            missing = object()
            while not rt.stop_event.is_set():
                timeout = max(0.01, min(interval, 0.2))
                try:
                    item = queue.get(timeout=timeout)
                except Empty:
                    item = missing
                if item is None:      # 总线关闭信号（D6）
                    break
                if item is not missing:
                    self._write_sse(item)
                now = time.monotonic()
                if now - last_snapshot >= interval:
                    self._write_sse(rt.bus.snapshot())
                    last_snapshot = now
                if now - last_beat >= HEARTBEAT_S:
                    self.wfile.write(b": ping\n\n")
                    self.wfile.flush()
                    last_beat = now
        except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
            # 客户端断开或写入失败：只关闭该连接，核心分拣不受影响（D6）。
            pass
        finally:
            # 关闭前把队列里剩余的事件（尤其是终态 state 7「会话终止」）尽量发出，
            # 让浏览器能明确看到"会话终止"而不是只看到连接断开；最多等 1 s。
            try:
                deadline = time.monotonic() + 1.0
                while time.monotonic() < deadline:
                    item = queue.get_nowait()
                    if item is None:
                        break
                    self._write_sse(item)
            except (Empty, BrokenPipeError, ConnectionResetError, OSError,
                    ValueError):
                pass
            rt.bus.unsubscribe(queue)
            rt.remove_client()
            self.close_connection = True


class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def server_bind(self) -> None:
        # Windows 需要在实际监听套接字上启用独占绑定。
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _dashboard_geometry(cfg: Any) -> str:
    """序列化投影和布局编辑使用的数值。"""
    camera = cfg.visual.camera
    area = cfg.spawn_area
    return json.dumps({
        "camera": {"pos": camera.pos, "look": camera.look, "fovy": camera.fovy},
        "frame": {"width": DEFAULT_WIDTH, "height": DEFAULT_HEIGHT, "fps": DEFAULT_FPS},
        "spawn": {
            "x": area.x, "y": area.y, "tableZ": area.table_z,
            "minRadius": cfg.generation.min_radius,
            "minSpacing": cfg.generation.min_spacing,
        },
        "fruitHalfZ": {cls: spec["half_z"] for cls, spec in FRUIT_SPECS.items()},
    }, allow_nan=False, separators=(",", ":"))


class DashboardServer:
    """看板服务生命周期（start / stop 均返回 Result，失败走 D6）。"""

    @staticmethod
    def start(cfg: Any, bus: EventBus, controls: ControlQueue,
              frame_store: FrameStore | None = None
              ) -> Result[DashboardHandle]:
        dash = getattr(cfg, "dashboard", None)
        if dash is None:
            return fail(ErrCode.E_CONFIG_INVALID, "配置缺少 dashboard 段")
        port = int(dash.port)
        try:
            template = ASSET_PATH.read_text(encoding="utf-8")
        except OSError as exc:
            return fail(ErrCode.E_RENDER_INIT, f"看板静态资源不可读: {exc}")
        # 令牌以 ControlQueue 持有的运行时令牌为唯一事实源（一次性、不落盘），
        # 只注入到本机回环返回的 HTML 里；页面据此提交控制指令。
        token = getattr(controls, "token", None) or secrets.token_urlsafe(24)
        html = (template.replace(TOKEN_PLACEHOLDER, token)
                .replace(GEOMETRY_PLACEHOLDER, _dashboard_geometry(cfg))
                .encode("utf-8"))
        rt = _Runtime(cfg, bus, controls, token, html, frame_store)
        try:
            server = _Server((HOST, port), _Handler)
        except OSError as exc:
            if exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) == 10048:
                return fail(ErrCode.E_RENDER_INIT,
                            f"端口 {HOST}:{port} 已被占用: {exc}")
            return fail(ErrCode.E_RENDER_INIT,
                        f"看板绑定 {HOST}:{port} 失败: {exc}")
        # P0-1 启动断言：监听地址必须是回环常量本身。
        bound_host = str(server.server_address[0])
        bound_port = int(server.server_address[1])
        if bound_host != HOST:
            server.server_close()
            return fail(ErrCode.E_RENDER_INIT,
                        f"看板绑定地址异常（{bound_host}），已中止启动")
        server.runtime = rt  # type: ignore[attr-defined]
        thread = threading.Thread(target=server.serve_forever,
                                  kwargs={"poll_interval": 0.2},
                                  name="dashboard-sse", daemon=True)
        thread.start()
        return ok(DashboardHandle(server, thread, bound_port, token, bus, controls))

    @staticmethod
    def stop(handle: DashboardHandle | None) -> Result[None]:
        if handle is None:
            return ok(None)
        handle.server.runtime.stop_event.set()  # type: ignore[attr-defined]
        try:
            handle.server.shutdown()
        except Exception as exc:  # 关闭失败仅告警，不改退出码
            print(f"[WARN][{ErrCode.E_RENDER_INIT.name}] 看板关闭异常: {exc}",
                  flush=True)
        try:
            handle.server.server_close()
        except Exception:
            pass
        handle.thread.join(timeout=5.0)
        if handle.thread.is_alive():
            return fail(ErrCode.E_RENDER_INIT, "看板线程 join 超时（仅告警）")
        return ok(None)


def start_dashboard(cfg: Any, bus: EventBus,
                    controls: ControlQueue,
                    frame_store: FrameStore | None = None
                    ) -> Result[DashboardHandle]:
    """模块级便捷入口（等价 DashboardServer.start）。"""
    return DashboardServer.start(cfg, bus, controls, frame_store)
