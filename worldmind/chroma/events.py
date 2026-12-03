"""事件总线、控制队列（路由器）、步间闸门与状态快照（CHG-001 新增）。

设计依据：docs/chg001-design.md §3.2 会话生命周期、§3.3 控制语义、§6.3 接口契约、
§6.4 事件 schema、§7.2 运行时数据模型；STOP 终态语义按主理人 2026-11-26 裁决
（G2 增量复核）：⑤ 与「会话终止」必须是两个可区分状态。

硬约束：
- **只用标准库**（threading/queue/json/secrets/time/copy/deque/hmac），
  绝不 import 任何网络模块；`http.server` 只允许出现在 `dashboard.py`。
- 事件有界（`queue_size`，默认 256）、单条 ≤4 KB、`seq` 在单个 `run_id` 内单调递增。
- 出站字段白名单：不携带路径、环境变量、主机信息、令牌、种子、配置原文、命令行。
- 看板未启用时全部为 no-op：`publish` 直接返回 True，不产生事件、不打印日志。
- `StepGate` 只阻塞墙钟时间，绝不推进仿真时间、不补步、不跳步。

状态机（看板可见状态；①~⑤ 沿用设计五态，⑥/⑦ 是 STOP 终态拆分的两个新状态）：

    ① 1 初始化中 → ② 2 待机 → ③ 3 执行中 ⇄ ④ 4 降级/失败可恢复
                                        ├→ ⑤ 5 本轮完成（会话保持：可 START / RESET）
                                        └→ ⑥ 6 停止中（收到 STOP，等当前水果边界）
                                               → ⑦ 7 会话终止（进程按原退出码结束，
                                                            不再接受 START / RESET）
"""

from __future__ import annotations

import copy
import hmac
import math
import json
import secrets
import time
from collections import deque
from dataclasses import dataclass, field
from queue import Full, Queue
from threading import Condition, Lock
from typing import Any

from .errors import ErrCode, Result, fail, ok

STATE_INIT = 1
STATE_IDLE = 2
STATE_RUNNING = 3
STATE_DEGRADED = 4
STATE_CYCLE_DONE = 5      # ⑤ 本轮完成：会话保持，可再次 START / RESET
STATE_STOPPING = 6        # ⑥ 停止中：已收到 STOP，等当前水果边界收尾
STATE_TERMINATED = 7      # ⑦ 会话终止：终态，拒绝一切控制指令

STATE_LABELS: dict[int, str] = {
    STATE_INIT: "初始化中",
    STATE_IDLE: "待机",
    STATE_RUNNING: "执行中",
    STATE_DEGRADED: "降级/失败可恢复",
    STATE_CYCLE_DONE: "本轮完成",
    STATE_STOPPING: "停止中",
    STATE_TERMINATED: "会话终止",
}

# ⑤ 与 ② 允许 START / RESET；⑥/⑦ 是 STOP 之后的终态路径，一律拒绝。
STARTABLE_STATES = (STATE_IDLE, STATE_CYCLE_DONE)
RUNNING_STATES = (STATE_RUNNING, STATE_DEGRADED)

SPEED_CHOICES = ("0.5x", "1x", "2x")
# CHG-004：布局编辑指令只在待机/本轮完成状态接收，由主线程在等待 START 时消费。
LAYOUT_COMMANDS = ("REGENERATE", "REARRANGE", "MOVE_FRUIT")
COMMANDS = ("START", "PAUSE", "RESUME", "STOP", "RESET", "SPEED") + LAYOUT_COMMANDS
# 四类核心指令：进队列/闸门，由主线程在相位边界（StepGate）或水果边界消费。
CORE_COMMANDS = ("START", "PAUSE", "RESUME", "STOP")
# 两类视图层指令：只更新 view 状态并立即返回，不进主线程队列、不调用 controller。
VIEW_COMMANDS = ("RESET", "SPEED")
CONTROL_BODY_KEYS = frozenset(
    {"command", "speed", "token", "fruit_id", "x", "y"})
LAYOUT_BODY_KEYS = frozenset({"fruit_id", "x", "y"})
EVENT_TYPES = frozenset({"snapshot", "phase", "attempt", "state",
                         "degrade", "fatal", "layout"})

MAX_EVENT_BYTES = 4096
MAX_RECENT_ATTEMPTS = 15
HEARTBEAT_S = 15.0


def new_run_id() -> str:
    """每次运行的短 ID（不含时间戳以外的任何环境信息）。"""
    return secrets.token_hex(6)


# --------------------------------------------------------------------------
# 步间闸门
# --------------------------------------------------------------------------
class StepGate:
    """条件变量实现的步间闸门：仅阻塞墙钟时间，不改变步数与 dt。

    `controller_motion._step` 在每次 `mj_step` **之前**调用
    `wait_if_paused()`；暂停期间 `sim.data.time` 保持不变。
    """

    def __init__(self) -> None:
        self._cond = Condition()
        self._paused = False
        self._stopping = False

    @property
    def paused(self) -> bool:
        with self._cond:
            return self._paused

    @property
    def stopping(self) -> bool:
        with self._cond:
            return self._stopping

    def pause(self) -> bool:
        with self._cond:
            if self._stopping:
                return False
            self._paused = True
            self._cond.notify_all()
            return True

    def resume(self) -> bool:
        with self._cond:
            was_paused = self._paused
            self._paused = False
            self._cond.notify_all()
            return was_paused

    def set_stopping(self) -> None:
        """STOP 语义：解除暂停并标记收尾，仿真继续推进到水果边界。"""
        with self._cond:
            self._stopping = True
            self._paused = False
            self._cond.notify_all()

    def reset(self) -> None:
        with self._cond:
            self._paused = False
            self._stopping = False
            self._cond.notify_all()

    def wait_if_paused(self) -> str:
        """返回 "running" / "resumed" / "stopping"；绝不抛异常。"""
        with self._cond:
            if self._stopping:
                return "stopping"
            if not self._paused:
                return "running"
            while self._paused and not self._stopping:
                # 带超时等待，避免退出路径上残留无限阻塞。
                self._cond.wait(timeout=0.5)
            return "stopping" if self._stopping else "resumed"


# --------------------------------------------------------------------------
# 状态快照
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class StateSnapshot:
    run_id: str
    seq: int
    state: int
    state_label: str
    stats: dict[str, Any] = field(default_factory=dict)
    progress: dict[str, Any] = field(default_factory=dict)
    view: dict[str, Any] = field(default_factory=dict)
    recent_attempts: list[dict[str, Any]] = field(default_factory=list)
    motion: dict[str, Any] = field(default_factory=dict)
    server_time: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": "snapshot",
            "run_id": self.run_id,
            "seq": self.seq,
            "state": self.state,
            "state_label": self.state_label,
            "stats": copy.deepcopy(self.stats),
            "progress": copy.deepcopy(self.progress),
            "view": copy.deepcopy(self.view),
            "recent_attempts": copy.deepcopy(self.recent_attempts),
            "motion": copy.deepcopy(self.motion),
            "server_time": self.server_time,
        }


# --------------------------------------------------------------------------
# 事件总线
# --------------------------------------------------------------------------
class EventBus:
    """只读事件/快照总线；线程安全、有界、看板未启用时 no-op。"""

    def __init__(self, queue_size: int = 256, *, enabled: bool = True,
                 total: int | None = None) -> None:
        self._enabled = bool(enabled)
        self._queue_size = max(8, int(queue_size))
        self._lock = Lock()
        self._run_id = new_run_id()
        self._seq = 0
        self._state = 1
        self._stats: dict[str, Any] = {}
        self._progress: dict[str, Any] = {"completed": 0, "total": total}
        self._view: dict[str, Any] = {"speed": "1x", "view_reset": 0}
        self._recent: deque[dict[str, Any]] = deque(maxlen=MAX_RECENT_ATTEMPTS)
        self._motion: dict[str, Any] = {
            "phase": None, "attempt_no": 0, "fruit_id": None,
            "gripper_xyz": None, "fruit_xyz": {}, "carried_fruit_id": None,
            "t_sim": 0.0,
        }
        self._subscribers: dict[Queue, bool] = {}
        self.dropped = 0

    # -- 生命周期 ---------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    def disable(self) -> None:
        """D6：看板不可用时彻底降级为 no-op。"""
        with self._lock:
            self._enabled = False
            for q in list(self._subscribers):
                self._safe_put(q, None)
            self._subscribers.clear()

    def begin_run(self, total: int | None) -> str:
        """新 run：新 run_id、seq 归零、清空逐次记录与统计。

        `view.view_reset` 计数器跨 run 单调递增（前端据此判断是否收到新的复位），
        其余视图字段保留当前档位。
        """
        with self._lock:
            self._run_id = new_run_id()
            self._seq = 0
            self._recent.clear()
            self._stats = {}
            self._progress = {"completed": 0, "total": total}
            self._view = {"speed": self._view.get("speed", "1x"),
                          "view_reset": int(self._view.get("view_reset", 0))}
            self._motion = {
                "phase": None, "attempt_no": 0, "fruit_id": None,
                "gripper_xyz": None, "fruit_xyz": {}, "carried_fruit_id": None,
                "t_sim": 0.0,
            }
            return self._run_id

    @property
    def run_id(self) -> str:
        with self._lock:
            return self._run_id

    @property
    def state(self) -> int:
        with self._lock:
            return self._state

    # -- 订阅 -------------------------------------------------------------
    def subscribe(self, *, encoded: bool = False) -> Queue:
        """默认传递字典；encoded=True 时传递已编码的 UTF-8 JSON 字节。"""
        q: Queue = Queue(maxsize=self._queue_size)
        with self._lock:
            self._subscribers[q] = bool(encoded)
        return q

    def unsubscribe(self, q: Queue) -> None:
        with self._lock:
            self._subscribers.pop(q, None)

    @property
    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subscribers)

    def _safe_put(self, q: Queue, item: Any) -> bool:
        try:
            q.put_nowait(item)
            return True
        except Full:
            return False

    # -- 发布 -------------------------------------------------------------
    def publish(self, event: dict[str, Any]) -> bool:
        """向每个订阅者投递。事件无效或任一队列满时返回 False。"""
        if not self._enabled:
            return True
        if not isinstance(event, dict) or event.get("type") not in EVENT_TYPES:
            return False
        with self._lock:
            self._seq += 1
            payload = dict(event)
            payload["seq"] = self._seq
            payload["run_id"] = self._run_id
            try:
                blob = json.dumps(payload, ensure_ascii=False,
                                  separators=(",", ":")).encode("utf-8")
            except (TypeError, ValueError):
                return False
            if len(blob) > MAX_EVENT_BYTES:
                return False
            delivered = True
            for q, encoded in self._subscribers.items():
                if not self._safe_put(q, blob if encoded else payload):
                    self.dropped += 1
                    delivered = False
            return delivered

    def set_state(self, state: int, detail: str = "") -> None:
        label = STATE_LABELS.get(state, "?")
        with self._lock:
            if not self._enabled:
                self._state = state
                return
            self._state = state
        self.publish({"type": "state", "state": state, "label": label,
                      "detail": detail})

    def set_stats(self, payload: dict[str, Any]) -> None:
        with self._lock:
            self._stats = copy.deepcopy(payload) if payload else {}

    def set_progress(self, completed: int, total: int | None = None) -> None:
        with self._lock:
            self._progress = {
                "completed": int(completed),
                "total": self._progress.get("total") if total is None else total,
            }

    def set_speed(self, speed: str) -> None:
        with self._lock:
            self._view = {**self._view, "speed": speed}

    def reset_view(self) -> int:
        with self._lock:
            counter = int(self._view.get("view_reset", 0)) + 1
            self._view = {**self._view, "view_reset": counter}
            self._recent.clear()
            self._stats = {}
            self._progress = {**self._progress, "completed": 0}
            return counter

    def set_motion(self, *, phase: str, attempt_no: int, fruit_id: str | None,
                   gripper_xyz: Any, fruit_xyz: dict[str, Any],
                   carried_fruit_id: str | None, t_sim: float) -> None:
        """记录最近一次相位关键帧（只含坐标/枚举，无路径与环境信息）。"""
        with self._lock:
            self._motion = {
                "phase": phase,
                "attempt_no": int(attempt_no),
                "fruit_id": fruit_id,
                "gripper_xyz": gripper_xyz,
                "fruit_xyz": fruit_xyz,
                "carried_fruit_id": carried_fruit_id,
                "t_sim": round(float(t_sim), 4),
            }

    def publish_attempt(self, record: dict[str, Any],
                        stats: dict[str, Any]) -> bool:
        with self._lock:
            self._recent.append(copy.deepcopy(record))
            self._stats = copy.deepcopy(stats)
        return self.publish({"type": "attempt", "record": record, "stats": stats})

    def publish_degrade(self, level: str, code: int, action: str,
                        attempt_no: int | None = None) -> bool:
        return self.publish({"type": "degrade", "level": level, "code": int(code),
                             "action": action, "attempt_no": attempt_no})

    def publish_fatal(self, code: int, message: str) -> bool:
        return self.publish({"type": "fatal", "code": int(code),
                             "message": message})

    def publish_layout(self, *, fruit_xyz: dict[str, Any],
                       counts: dict[str, int], reason: str,
                       fruit_id: str | None = None) -> bool:
        """布局变更后刷新 motion 关键帧，并发布只读 layout 事件。"""
        self.set_motion(phase="IDLE", attempt_no=0, fruit_id=fruit_id,
                        gripper_xyz=None, fruit_xyz=fruit_xyz,
                        carried_fruit_id=None, t_sim=0.0)
        return self.publish({"type": "layout", "fruit_xyz": fruit_xyz,
                             "counts": counts, "reason": reason,
                             "fruit_id": fruit_id})

    # -- 快照 -------------------------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """返回当前一致快照。快照转换时复制所有可变字段。"""
        with self._lock:
            return StateSnapshot(
                run_id=self._run_id,
                seq=self._seq,
                state=self._state,
                state_label=STATE_LABELS.get(self._state, "?"),
                stats=self._stats,
                progress=self._progress,
                view=self._view,
                recent_attempts=list(self._recent),
                motion=self._motion,
                server_time=round(time.time(), 3),
            ).to_dict()


# --------------------------------------------------------------------------
# 控制队列
# --------------------------------------------------------------------------
class ControlQueue:
    """6 类白名单控制指令的**唯一入口 / 路由器**（router，不执行任何仿真动作）。

    路由职责（主理人 2026-11-26 裁决 2/3）：
    - `START`：置位启动请求，由主线程在**每次 run 之前**消费（可重复）；
    - `STOP`：置位终止请求 + 立即把状态推到 ⑥「停止中」并唤醒闸门，由主线程在
      **水果边界**收尾后进入 ⑦「会话终止」；
    - `PAUSE` / `RESUME`：只置位并唤醒 `StepGate`；真正的阻塞点在主线程
      `controller_motion._step` 的 `mj_step` 之前（相位/步边界）；
    - `RESET` / `SPEED`：纯视图层，只写 `view{speed, view_reset}` 与看板显示数据，
      **立即返回** Result，不进主线程队列、不进闸门、不调用 controller。

    本类不持有 `mjModel/mjData`，不调用任何 controller 函数，不写 `outputs/`。
    """

    def __init__(self, bus: EventBus, gate: StepGate, token: str, *,
                 enabled: bool = True, rate_limit_per_s: int = 20) -> None:
        self.bus = bus
        self.gate = gate
        self._token = token
        self._enabled = bool(enabled)
        self._cond = Condition()
        self._state = STATE_INIT
        self._start_requested = False
        self._stop_requested = False
        self._layout_request: tuple[Any, ...] | None = None
        self._shutdown = False
        self._cmd_id = 0
        self._recent_cmds: deque[float] = deque(maxlen=max(4, rate_limit_per_s))
        self._rate_limit = max(1, int(rate_limit_per_s))

    # -- 状态 -------------------------------------------------------------
    @property
    def enabled(self) -> bool:
        return self._enabled

    def disable(self) -> None:
        with self._cond:
            self._enabled = False
            self._shutdown = True
            self._cond.notify_all()

    @property
    def state(self) -> int:
        with self._cond:
            return self._state

    def set_state(self, state: int) -> None:
        with self._cond:
            self._state = int(state)
            self._cond.notify_all()

    @property
    def stop_requested(self) -> bool:
        with self._cond:
            return self._stop_requested

    @property
    def token(self) -> str:
        return self._token

    def begin_run(self) -> None:
        """开始新一轮运行；已受理 STOP 时保留停止标记与闸门。"""
        with self._cond:
            if self._stop_requested or self._shutdown:
                return
            self._layout_request = None
            self._state = STATE_RUNNING
            self.gate.reset()
            self._cond.notify_all()

    # -- 主线程消费点 -----------------------------------------------------
    def wait_for_start(self, timeout: float | None = None,
                       tick: Any | None = None) -> str:
        """阻塞等待 START / STOP / 布局指令 / shutdown。

        返回 "start" | "stop" | "layout" | "timeout"；布局请求不在此处消费。

        CHG-005：每次调用只执行一次 `tick()`（无参回调，例如待机期渲染一帧
        3D 画面）；超时且无任何指令时返回 `"timeout"`，
        让调用方继续待机循环，而**不再**把「等待超时」误报为 `"stop"`。
        """
        deadline = None if timeout is None else time.monotonic() + float(timeout)
        if tick is not None:
            try:
                tick()
            except Exception:      # 渲染/采样异常绝不影响控制流（D6）
                pass
        with self._cond:
            while True:
                if self._stop_requested or self._shutdown:
                    return "stop"
                if self._layout_request is not None:
                    return "layout"
                if self._start_requested:
                    self._start_requested = False
                    self._state = STATE_RUNNING
                    return "start"
                remaining = None
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return "timeout"
                self._cond.wait(remaining)

    def take_layout(self) -> tuple[Any, ...] | None:
        """取走并清空待处理的布局请求（仅主线程调用）。"""
        with self._cond:
            req = self._layout_request
            self._layout_request = None
            return req

    def shutdown(self) -> None:
        with self._cond:
            self._shutdown = True
            self._cond.notify_all()

    # -- 提交 -------------------------------------------------------------
    def _reject(self, message: str) -> Result[dict[str, Any]]:
        return fail(ErrCode.E_CONFIG_INVALID, message)

    def _rate_limited(self) -> bool:
        now = time.monotonic()
        if len(self._recent_cmds) >= self._rate_limit:
            window = now - self._recent_cmds[0]
            if window < 1.0:
                return True
        self._recent_cmds.append(now)
        return False

    def submit(self, cmd: Any, token: Any, speed: Any = None,
               body: dict[str, Any] | None = None) -> Result[dict[str, Any]]:
        """**统一控制入口 / 路由器**：校验后按指令种类分流，本身不执行任何仿真动作。

        路由规则（主理人 2026-11-26 裁决 2）：
        - 四类核心指令 `START / PAUSE / RESUME / STOP`（`CORE_COMMANDS`）：
          START / STOP 置位由主线程在**每次运行前 / 水果边界**消费；
          PAUSE / RESUME 直接作用在 `StepGate`，而 `StepGate.wait_if_paused()` 由
          主线程在 `controller_motion._step` 的 `mj_step` **之前**调用 —— 消费点仍在
          主线程、仍在相位/步边界，路由器只是置位与唤醒。
        - 两类视图层指令 `RESET / SPEED`（`VIEW_COMMANDS`）：只更新 `view{speed,
          view_reset}` 与看板显示数据并**立即返回** Result；不进主线程队列、不进
          `StepGate`、不调用 `controller`、不改 `run_id`/seed/配置/产物。

        `body` 为请求体原始键集合：出现白名单之外的字段（路径、命令、种子、
        自由数值等）一律拒绝，这是 T-WEB-02 的界面侧防线。
        非法/越权/状态冲突/非法档位一律复用 `E_CONFIG_INVALID`（1001，D7）。
        """
        command = cmd          # 契约形参名为 cmd（设计 §6.3），内部沿用 command 语义
        if not self._enabled:
            return self._reject("看板未启用，控制通道已关闭")
        if not isinstance(token, str) or not hmac.compare_digest(token, self._token):
            return self._reject("控制令牌无效")
        if isinstance(body, dict):
            unknown = sorted(set(body) - CONTROL_BODY_KEYS)
            if unknown:
                return self._reject(f"控制指令不接受额外字段: {unknown}")
        if not isinstance(command, str) or command not in COMMANDS:
            return self._reject(f"非法控制指令: {command!r}")
        if speed is not None and not isinstance(speed, str):
            return self._reject("调速档位必须是字符串枚举")
        body = body if isinstance(body, dict) else {}
        if command == "MOVE_FRUIT":
            layout_keys = {k: body[k] for k in LAYOUT_BODY_KEYS if k in body}
            if set(layout_keys) != {"fruit_id", "x", "y"}:
                return self._reject("MOVE_FRUIT 必须给出 fruit_id、x、y")
            if speed is not None:
                return self._reject("MOVE_FRUIT 不接受调速字段")
        else:
            extra = sorted(set(body) & LAYOUT_BODY_KEYS)
            if extra:
                return self._reject(f"{command} 不接受布局字段: {extra}")
            if command != "SPEED" and speed is not None:
                return self._reject(f"{command} 不接受调速字段")
        with self._cond:
            if not self._enabled:
                return self._reject("看板未启用，控制通道已关闭")
            if self._rate_limited():
                return self._reject("控制指令过于频繁（超频）")
            self._cmd_id += 1
            cmd_id = self._cmd_id
            state = self._state
            accepted_at = round(time.time(), 3)

            def ack(msg: str, extra_data: dict[str, Any] | None = None
                    ) -> Result[dict[str, Any]]:
                data: dict[str, Any] = {
                    "command_id": cmd_id,
                    "accepted_at": accepted_at,
                    "state": state,
                }
                if extra_data:
                    data.update(extra_data)
                return ok(data, msg)

            # ---- 终态：⑥ 停止中 / ⑦ 会话终止 之后不再接受任何控制指令 ----
            if state in (STATE_STOPPING, STATE_TERMINATED):
                label = STATE_LABELS[state]
                return self._reject(f"状态冲突：会话已进入「{label}」，不再接受控制指令")

            # ---- 四类核心指令：路由到主线程消费点 ----
            if command == "START":
                if state not in STARTABLE_STATES:
                    return self._reject(f"状态冲突：当前状态 {state} 不能启动")
                self._start_requested = True
                self._state = STATE_RUNNING
                self._cond.notify_all()
                return ack("已启动")

            if command == "PAUSE":
                if state not in RUNNING_STATES:
                    return self._reject(f"状态冲突：当前状态 {state} 不能暂停")
                if not self.gate.pause():
                    return self._reject("状态冲突：正在收尾，不能暂停")
                return ack("已暂停")

            if command == "RESUME":
                if state not in RUNNING_STATES:
                    return self._reject(f"状态冲突：当前状态 {state} 不能继续")
                if not self.gate.resume():
                    return self._reject("状态冲突：当前未暂停")
                return ack("已继续")

            if command == "STOP":
                # STOP = 会话终止（不是"本轮完成"）：③/④ 在水果边界收尾；
                # ②/⑤ 无在跑任务，立即终止。立即置 ⑥「停止中」并唤醒闸门。
                if state not in STARTABLE_STATES + RUNNING_STATES:
                    return self._reject(f"状态冲突：当前状态 {state} 不能停止")
                self._stop_requested = True
                self._state = STATE_STOPPING
                self.gate.set_stopping()
                self.bus.set_state(STATE_STOPPING, "收到 STOP，正在当前水果边界收尾")
                self._cond.notify_all()
                return ack("停止中" if state in RUNNING_STATES else "会话终止")

            # ---- 布局指令：待机态写入请求，主线程在 wait_for_start 后消费 ----
            if command in LAYOUT_COMMANDS:
                if state not in STARTABLE_STATES:
                    return self._reject(f"状态冲突：当前状态 {state} 不能编辑布局")
                if command == "MOVE_FRUIT":
                    fid = body["fruit_id"]
                    px, py = body["x"], body["y"]
                    if not isinstance(fid, str) or not fid:
                        return self._reject("fruit_id 必须是非空字符串")
                    for value, name in ((px, "x"), (py, "y")):
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            return self._reject(f"{name} 必须是数字")
                        if not math.isfinite(float(value)):
                            return self._reject(f"{name} 必须是有限数值")
                    req = ("move", fid, float(px), float(py))
                elif command == "REARRANGE":
                    req = ("rearrange",)
                else:
                    req = ("regenerate",)
                self._layout_request = req
                self._cond.notify_all()
                return ack("布局请求已受理", {"layout": req[0]})

            # ---- 视图层指令：只更新 view 状态，立即返回，不进主线程队列 ----
            if command == "RESET":
                if state not in STARTABLE_STATES:
                    return self._reject(f"状态冲突：当前状态 {state} 不能复位")
                counter = self.bus.reset_view()
                return ack("已复位", {"view_reset": counter})

            # SPEED：只接受三档枚举，只改视图层展示速度
            if speed not in SPEED_CHOICES:
                return self._reject(f"非法调速档位: {speed!r}（仅 0.5x/1x/2x）")
            self.bus.set_speed(str(speed))
            return ack(f"速度 {speed}", {"speed": speed})
