"""拾色 ChromaPick · 机械臂抓取分类水果仿真 CLI 入口（CHG-001 增加本地看板会话模式）。

对应 docs/02-design.md 第 3.3 节五态日志与第 6.2 节 main(argv)；
CHG-001 见 docs/chg001-design.md §3.2（会话生命周期）、§6.3（接口）、§8（降级）。

退出码：0 完成 / 1 配置或依赖错误 / 2 致命运行时错误（与首版一致）。

两种运行模式：
- `--no-dashboard`（或 `dashboard.enabled=false`）：与首版逐字一致——② 待机后
  自动进入 ③，跑一次即退出；
- 看板开启：⑤ 结束后不退出，保持回环服务与连接，等待下一次 START（同配置同
  seed 重建并原子覆盖三份产物）或 STOP（在当前水果边界收尾后按原退出码返回）。
"""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata as md
import secrets
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path
from typing import Any, Sequence

from .config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, AppConfig, load_config, resolve_project_path
from .errors import ErrCode, Result, code_name, fail, ok
from .events import (
    STATE_CYCLE_DONE,
    STATE_INIT,
    STATE_IDLE,
    STATE_RUNNING,
    STATE_STOPPING,
    STATE_TERMINATED,
    ControlQueue,
    EventBus,
    StepGate,
)
from .io_utils import write_json_atomic
from .stats import SortStats, stats_payload, write_stats

# 仿真模块依赖 MuJoCo。先检查导入，再加载仿真模块。
try:
    import mujoco  # noqa: F401
except (ImportError, OSError) as exc:
    _MUJOCO_IMPORT_ERROR = str(exc)
else:
    _MUJOCO_IMPORT_ERROR = None
    from .controller import reset_arm
    from .live_frame import FrameStore, LiveFrameChannel
    from .recorder import close_recording, finalize_gif, start_recording
    from .scene import (
        SceneBundle,
        SimHandle,
        apply_move,
        apply_random_layout,
        build_scene,
        fruit_positions,
        reset_simulation,
    )
    from .sorter import run_sort

FATAL_CONFIG_CODES = {
    int(ErrCode.E_CONFIG_INVALID),
    int(ErrCode.E_DEPENDENCY_MISSING),
    int(ErrCode.E_CLASS_UNKNOWN),
}


def _log_state(state: int, msg: str) -> None:
    labels = {1: "初始化中", 2: "待机", 3: "执行中", 4: "降级/失败可恢复", 5: "结束"}
    print(f"[STATE {state} {labels.get(state, '?')}] {msg}", flush=True)


def _warn(code: ErrCode, msg: str) -> None:
    print(f"[WARN][{code.name}][{int(code)}] {msg}", flush=True)


def _fatal(code: int, msg: str) -> None:
    print(f"[FATAL][{code_name(code)}][{code}] {msg}", flush=True)


class _RateLimitedWarn:
    """D6 留痕限频：同一类告警最多 N 次、间隔 ≥S 秒，避免刷屏但不静默。"""

    def __init__(self, code: ErrCode, max_times: int = 5,
                 min_interval_s: float = 5.0) -> None:
        self.code = code
        self.max_times = max_times
        self.min_interval_s = min_interval_s
        self._count = 0
        self._last = 0.0

    def __call__(self, msg: str) -> None:
        now = time.monotonic()
        if self._count >= self.max_times:
            return
        if self._count and (now - self._last) < self.min_interval_s:
            return
        self._count += 1
        self._last = now
        _warn(self.code, msg)


def _versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for dist in ("numpy", "scipy", "matplotlib", "pandas", "Pillow",
                 "gymnasium", "torch", "opencv-contrib-python", "mujoco",
                 "trimesh", "imageio"):
        try:
            out[dist] = md.version(dist)
        except md.PackageNotFoundError:
            out[dist] = "not-installed"
    return out


def precheck_deps() -> Result[dict[str, bool]]:
    """返回 MuJoCo 与 GIF 编码依赖的状态。"""
    if _MUJOCO_IMPORT_ERROR is not None:
        return fail(ErrCode.E_DEPENDENCY_MISSING,
                    f"mujoco 导入失败: {_MUJOCO_IMPORT_ERROR}")
    status = {"mujoco": True}
    try:
        import imageio  # noqa: F401
        status["imageio"] = True
    except ImportError:
        status["imageio"] = False
        _warn(ErrCode.E_DEPENDENCY_MISSING,
              "imageio 不可用，按 D1 关闭录制（不影响分拣）")
    return ok(status)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="拾色 ChromaPick · 机械臂抓取分类水果仿真")
    parser.add_argument("--config", default=DEFAULT_CONFIG_PATH,
                        help="配置文件路径（相对项目根）")
    parser.add_argument("--out-dir", default=None,
                        help="输出目录（相对项目根，默认取配置的 output_dir）")
    parser.add_argument("--no-record", action="store_true",
                        help="关闭 GIF 录制（D1 显式复现）")
    parser.add_argument("--seed", type=int, default=None,
                        help="覆盖配置中的随机种子")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="不启用本地看板：② 后自动 ③，跑一次退出（与首版一致）")
    return parser.parse_args(argv)


def _publish_layout(bus: EventBus, sim: SimHandle, reason: str) -> None:
    """发布当前水果坐标，供看板绘制布局手柄。"""
    bus.publish_layout(
        fruit_xyz=fruit_positions(sim),
        counts=dict(sim.cfg.fruits),
        reason=reason,
    )


def _set_state(bus: EventBus, controls: ControlQueue, state: int,
               msg: str = "") -> None:
    """状态迁移同时反映到事件快照与控制状态机（迁移 ≤1 s 可见）。"""
    bus.set_state(state, msg)
    controls.set_state(state)


@dataclass
class _RunOutcome:
    exit_code: int | None = None      # None 表示本轮正常完成
    stats: SortStats | None = None


@dataclass
class _Prep:
    exit_code: int | None = None
    bundle: SceneBundle | None = None
    sim: SimHandle | None = None


def _make_channel(frame_store: FrameStore | None,
                  sim: SimHandle | None) -> LiveFrameChannel | None:
    """CHG-005：看板开启时创建**常驻** 3D 帧通道；否则返回 None（零渲染开销）。

    通道本身不创建 Renderer：真正的 OpenGL 上下文在首次 `tick()` 时才由后台
    线程建立，因此 `--no-dashboard` 完全不触碰渲染。
    """
    if frame_store is None:
        return None
    channel = LiveFrameChannel(frame_store)
    if sim is not None:
        channel.tick(sim, force=True)      # 场景就绪立刻出第一帧
    return channel


def _rebuild_channel(channel: LiveFrameChannel | None, frame_store: FrameStore | None,
                     sim: SimHandle | None) -> LiveFrameChannel | None:
    """场景模型被替换（REGENERATE / 重跑）后重建通道：先关旧再起新。

    渲染线程绑定的是 `mjModel` 实例，换模型必须换线程，否则会拿旧模型渲染新场景。
    """
    if frame_store is None:
        return None
    if channel is not None:
        channel.close()
    frame_store.clear()
    return _make_channel(frame_store, sim)


def _prepare_scene(cfg: AppConfig, out_dir: Path, bus: EventBus,
                   controls: ControlQueue, gate: StepGate, *,
                   recoverable: bool = False) -> _Prep:
    """准备新场景。准备成功后，调用方才切换场景。"""
    def report_failure(code: int, message: str, exit_code: int) -> _Prep:
        if recoverable:
            bus.publish_degrade("D6", code, "layout_rejected")
            _warn(ErrCode(code), f"重新生成布局失败: {message}")
        else:
            bus.publish_fatal(code, message)
            _fatal(code, message)
        return _Prep(exit_code=exit_code)

    scene_cfg = replace(cfg)
    if cfg.generation.randomize_seed:
        scene_cfg.seed = (cfg.seed + 1) % (2**31)
    scene_res = build_scene(scene_cfg, seed=scene_cfg.seed)
    if not scene_res.ok:
        return report_failure(scene_res.code, scene_res.message, 2)
    bundle = scene_res.data

    sim_res = reset_simulation(bundle, scene_cfg)
    if not sim_res.ok:
        return report_failure(sim_res.code, sim_res.message, 2)
    sim = sim_res.data
    sim.step_gate = gate if controls.enabled else None

    wr = write_json_atomic(bundle.initial_state, out_dir / "initial_state.json")
    if not wr.ok:
        return report_failure(wr.code, wr.message, 1)

    _log_state(2, "场景就绪：" + ", ".join(
        f"{f.fruit_id}@{tuple(round(float(v), 4) for v in f.initial_pos)}"
        for f in bundle.fruits))
    print("[INFO] 类别箱：" + ", ".join(
        f"{b.cls}@({b.bx:.2f},{b.by:.2f})" for b in scene_cfg.bins), flush=True)
    return _Prep(exit_code=None, bundle=bundle, sim=sim)


def _execute(cfg: AppConfig, args: argparse.Namespace, sim: SimHandle,
             out_dir: Path, bus: EventBus, controls: ControlQueue,
             started: float, *, imageio_available: bool,
             frame_channel: LiveFrameChannel | None = None) -> _RunOutcome:
    """跑一轮分拣 + 录制 + 三份产物落盘（看板模式可重复调用）。"""
    # 录制器：D1 降级路径不阻断主流程。
    recorder = None
    rec_requested = cfg.recording.enabled and not args.no_record
    rec_status: dict[str, object] = {
        "requested": rec_requested,
        "status": "disabled",
        "code": int(ErrCode.E_OK),
    }
    if rec_requested:
        if imageio_available:
            rr = start_recording(cfg)
        else:
            rr = fail(ErrCode.E_DEPENDENCY_MISSING, "imageio 不可用")
        if rr.ok:
            recorder = rr.data
        else:
            rec_status.update(status="degraded", code=rr.code, message=rr.message)
            if imageio_available:
                _warn(ErrCode(rr.code), f"录制器初始化失败: {rr.message}")
            bus.publish_degrade("D1", rr.code, "recording_off")

    gif_path = out_dir / "demo.gif"
    gif_res = None
    try:
        _log_state(3, f"开始分拣，共 {len(sim.bundle.fruits)} 次尝试")
        _set_state(bus, controls, STATE_RUNNING)
        sort_res = run_sort(cfg, sim, recorder, bus=bus, controls=controls,
                            frame_channel=frame_channel)
        if sort_res.ok and recorder is not None:
            gif_res = finalize_gif(recorder, gif_path)
    finally:
        close_recording(recorder)
    if not sort_res.ok:
        bus.publish_fatal(sort_res.code, sort_res.message)
        _fatal(sort_res.code, sort_res.message)
        return _RunOutcome(
            exit_code=1 if sort_res.code in FATAL_CONFIG_CODES else 2)
    stats: SortStats = sort_res.data

    if gif_res is not None:
        if gif_res.ok:
            rec_status.update({
                "status": "ok",
                "code": int(ErrCode.E_OK),
                "result": asdict(gif_res.data),
            })
            print(f"[INFO] GIF 已写入 {gif_path} frames={gif_res.data.frames} "
                  f"fps={gif_res.data.fps} duration={gif_res.data.duration_s}s",
                  flush=True)
        else:
            rec_status.update({
                "status": "degraded",
                "code": int(gif_res.code),
                "message": gif_res.message,
            })
            _warn(ErrCode(gif_res.code), f"GIF 降级（D1）: {gif_res.message}")
            bus.publish_degrade("D1", gif_res.code, "recording_degraded")

    stats.recording = rec_status
    ws = write_stats(stats, out_dir / "stats.json")
    if not ws.ok:
        bus.publish_fatal(ws.code, ws.message)
        _fatal(ws.code, ws.message)
        return _RunOutcome(exit_code=1, stats=stats)

    if bus.enabled:
        bus.set_stats(stats_payload(stats))
        bus.set_progress(len(stats.attempts), len(sim.bundle.fruits))
    _log_state(5, f"完成：成功 {stats.successes}/{len(stats.attempts)} "
                  f"({stats.success_rate:.1%})，墙钟 "
                  f"{time.perf_counter() - started:.2f}s，"
                  f"产物目录 {out_dir}")
    if controls.stop_requested:
        # STOP = 会话终止：保持 ⑥「停止中」，由会话主循环发布 ⑦「会话终止」。
        _set_state(bus, controls, STATE_STOPPING, "收尾完成，准备终止会话")
    else:
        # ⑤「本轮完成」：会话保持，可再次 START / RESET（与终止态严格区分）。
        _set_state(bus, controls, STATE_CYCLE_DONE, "产物已就绪")
    return _RunOutcome(exit_code=None, stats=stats)


def _run_once(cfg: AppConfig, args: argparse.Namespace, out_dir: Path,
              bus: EventBus, controls: ControlQueue, gate: StepGate,
              started: float, *, imageio_available: bool,
              prepared: _Prep | None = None,
              frame_channel: LiveFrameChannel | None = None) -> _RunOutcome:
    """一次完整运行：新 run_id → 场景就绪 → 分拣 → 产物 → ⑤ 结束。

    `prepared` 非空时复用当前场景（用户已拖动或重排）；否则重建随机场景。
    `frame_channel` 非空时复用会话常驻帧通道（不在本轮内关闭）。
    """
    prep = prepared if prepared is not None else _prepare_scene(
        cfg, out_dir, bus, controls, gate)
    if prep.exit_code is not None:
        return _RunOutcome(exit_code=prep.exit_code)
    assert prep.sim is not None and prep.bundle is not None
    bus.begin_run(len(prep.bundle.fruits))
    controls.begin_run()
    _set_state(bus, controls, STATE_INIT, "初始化中")
    return _execute(prep.sim.cfg, args, prep.sim, out_dir, bus, controls, started,
                    imageio_available=imageio_available, frame_channel=frame_channel)


def main(argv: Sequence[str] | None = None) -> int:
    started = time.perf_counter()
    args = _parse_args(argv)
    _log_state(1, f"项目根={PROJECT_ROOT} python={sys.version.split()[0]}")
    versions = _versions()
    print("[DEPS] " + " ".join(f"{k}={v}" for k, v in versions.items()),
          flush=True)

    dep = precheck_deps()
    if not dep.ok:
        _fatal(dep.code, dep.message)
        return 1
    imageio_available = dep.data["imageio"]

    # P0-1 证据：确认 opencv 分发包唯一且 cv2 版本一致（本项目不调用 cv2）。
    try:
        cv_dists = sorted(
            (d.metadata["Name"], d.version) for d in md.distributions()
            if "opencv" in (d.metadata.get("Name") or "").lower())
        cv2_ver = "not-installed"
        if cv_dists:
            cv2_ver = getattr(importlib.import_module("cv2"), "__version__", "unknown")
        print(f"[DEPS-HYGIENE] opencv_distributions={cv_dists} cv2.__version__={cv2_ver}",
              flush=True)
    except Exception as exc:
        _warn(ErrCode.E_DEPENDENCY_MISSING, f"OpenCV 自检查跳过: {exc}")

    # 配置路径与输出路径均在进入任何写操作前完成沙箱校验（P0-2）。
    cfg_res = load_config(args.config)
    if not cfg_res.ok:
        _fatal(cfg_res.code, cfg_res.message)
        return 1
    cfg = cfg_res.data

    if args.out_dir is not None:
        rp = resolve_project_path(args.out_dir)
        if not rp.ok:
            _fatal(rp.code, rp.message)
            return 1
        cfg.output_path = rp.data
        cfg.output_dir = args.out_dir
    out_dir = cfg.output_path
    if args.seed is not None:
        if not (0 <= args.seed <= 2**31 - 1):
            _fatal(int(ErrCode.E_CONFIG_INVALID), "--seed 越界")
            return 1
        cfg.seed = args.seed
        # 显式 seed 用于复现：关闭自动递增，但保留随机数量采样。
        cfg.generation.randomize_seed = False

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _fatal(int(ErrCode.E_CONFIG_INVALID), f"输出目录创建失败: {exc}")
        return 1

    _log_state(1, f"配置 v{cfg.config_version} seed={cfg.seed} dt={cfg.dt} "
                  f"水果={cfg.fruits} 合计={cfg.fruit_count} out={out_dir}")

    # ---------------- 看板：条件动态 import + D6 降级 ----------------
    use_dashboard = bool(cfg.dashboard.enabled) and not args.no_dashboard
    bus = EventBus(queue_size=cfg.dashboard.queue_size, enabled=use_dashboard,
                   total=cfg.fruit_count)
    gate = StepGate()
    controls = ControlQueue(bus, gate, secrets.token_urlsafe(24),
                            enabled=use_dashboard)
    # CHG-003/005：只有看板开启才创建帧容器与常驻帧通道；--no-dashboard 下既不创建
    # LiveFrameChannel 也不创建 Renderer，纯 CLI 零额外渲染开销。
    frame_store: FrameStore | None = FrameStore() if use_dashboard else None
    d6 = _RateLimitedWarn(ErrCode.E_RENDER_INIT)
    dashboard_mod: Any | None = None
    handle: Any | None = None
    if use_dashboard:
        bus.set_state(STATE_INIT)
        try:
            # 核心模块不 import 网络库：这里按开关动态 import（设计 §3.1）。
            dashboard_mod = importlib.import_module(".dashboard", __package__)
            res = dashboard_mod.DashboardServer.start(cfg, bus, controls, frame_store)
        except Exception as exc:  # 模块缺失/绑定异常一律按 D6 降级
            res = fail(ErrCode.E_RENDER_INIT, f"看板模块加载失败: {exc}")
        if res.ok:
            handle = res.data
            print(f"[INFO] 看板已启动（仅本机回环）：http://127.0.0.1:{handle.port}/",
                  flush=True)
            print("[INFO] 浏览器打开上述地址；点【启动】开始分拣，点【停止】结束会话。",
                  flush=True)
        else:
            d6(f"看板启动失败，按 D6 降级（核心分拣继续）：{res.message}")
            bus.disable()
            controls.disable()
            use_dashboard = False
            frame_store = None
    elif args.no_dashboard:
        print("[INFO] 看板未启用（--no-dashboard）：② 后自动进入 ③，跑一次退出。",
              flush=True)

    # CHG-005：会话级常驻 3D 帧通道（看板开启时才存在；--no-dashboard 恒为 None）。
    frame_channel: LiveFrameChannel | None = None

    try:
        if not use_dashboard:
            outcome = _run_once(cfg, args, out_dir, bus, controls, gate, started,
                                imageio_available=imageio_available)
            return 0 if outcome.exit_code is None else outcome.exit_code

        # ---- 会话模式：② 待机 → 布局编辑 / START → ③ … ⑤（会话保持） ----
        bus.begin_run(cfg.fruit_count)
        controls.begin_run()
        _set_state(bus, controls, STATE_INIT, "初始化中")
        prep = _prepare_scene(cfg, out_dir, bus, controls, gate)
        if prep.exit_code is not None:
            return prep.exit_code
        assert prep.sim is not None
        cfg = prep.sim.cfg
        bus.set_progress(0, len(prep.bundle.fruits))
        # 场景就绪即建立常驻通道：待机、布局编辑、分拣、⑤ 本轮完成都持续出 3D 帧。
        frame_channel = _make_channel(frame_store, prep.sim)
        # CHG-005：场景就绪先把初始水果坐标发布出去，前端进入布局模式才有手柄可拖。
        _publish_layout(bus, prep.sim, "initial")
        _set_state(bus, controls, STATE_IDLE, "场景就绪")
        save_layout = partial(write_json_atomic, path=out_dir / "initial_state.json")
        use_prepared = True   # 首次 START 使用已就绪场景；跑完后重新随机生成
        # 连续 REARRANGE 使用独立递增 seed：cfg.seed 未变时不得复现相同布局（CHG-004）。
        layout_seed = int(cfg.seed)
        idle_announced = False

        def idle_tick() -> None:
            """待机期按墙钟强制渲染一帧（绕过节流），保持 3D 画面连续。"""
            if frame_channel is not None and prep.sim is not None:
                frame_channel.tick(prep.sim, force=True)

        while True:
            if not controls.stop_requested and not idle_announced:
                print("[INFO] 待机中：可拖动/随机重排/重新生成水果，"
                      "或点【启动】分拣、点【停止】退出。", flush=True)
                idle_announced = True
            # 0.1 s 切片 + 强制出帧：待机时 /api/frame 始终有最新画面。
            action = controls.wait_for_start(0.1, tick=idle_tick)
            if action == "timeout":
                continue          # 本轮没收到任何指令：继续待机（不是停止）
            idle_announced = False
            if action == "stop":
                # ⑦ 会话终止：终态，不再接受 START / RESET，进程按原退出码结束。
                _set_state(bus, controls, STATE_TERMINATED, "进程按原退出码 0 结束")
                print("[INFO] 会话已终止（STOP），进程退出码 0，连接即将断开。",
                      flush=True)
                time.sleep(0.35)   # 给 SSE 一次推送终态事件的机会（≤0.4 s）
                return 0

            if action == "layout":
                req = controls.take_layout()
                if req is None:
                    continue
                if req[0] == "regenerate":
                    fresh = _prepare_scene(cfg, out_dir, bus, controls, gate,
                                           recoverable=True)
                    if fresh.exit_code is not None:
                        continue
                    prep = fresh
                    assert prep.sim is not None
                    cfg = prep.sim.cfg
                    bus.set_progress(0, len(prep.bundle.fruits))
                    # 换了 mjModel：必须重建渲染线程，否则会用旧模型渲染新场景。
                    frame_channel = _rebuild_channel(
                        frame_channel, frame_store, prep.sim)
                    _publish_layout(bus, prep.sim, "regenerate")
                    _set_state(bus, controls, STATE_IDLE, "场景就绪")
                else:
                    assert prep.sim is not None
                    if req[0] == "rearrange":
                        layout_seed = (layout_seed + 1) % (2**31)
                        lr = apply_random_layout(cfg, prep.sim, seed=layout_seed,
                                                 save_initial_state=save_layout)
                    elif req[0] == "move":
                        lr = apply_move(prep.sim, req[1], req[2], req[3],
                                        save_initial_state=save_layout)
                    else:
                        continue
                    if not lr.ok:
                        bus.publish_degrade("D6", lr.code, "layout_rejected")
                        _warn(ErrCode(lr.code), f"布局编辑失败: {lr.message}")
                        continue
                    reset_arm(prep.sim)
                    bus.publish_layout(**lr.data)
                    if frame_channel is not None:
                        frame_channel.tick(prep.sim, force=True)
                use_prepared = True
                continue

            if not use_prepared:
                # 跑完一轮后重新随机生成场景：模型变了，通道同样要重建。
                fresh = _prepare_scene(cfg, out_dir, bus, controls, gate)
                if fresh.exit_code is not None:
                    return fresh.exit_code
                prep = fresh
                assert prep.sim is not None
                cfg = prep.sim.cfg
                bus.set_progress(0, len(prep.bundle.fruits))
                frame_channel = _rebuild_channel(
                    frame_channel, frame_store, prep.sim)

            outcome = _run_once(cfg, args, out_dir, bus, controls, gate,
                                started, imageio_available=imageio_available,
                                prepared=prep,   # 场景已就绪且通道已对齐模型
                                frame_channel=frame_channel)
            if outcome.exit_code is not None:
                return outcome.exit_code
            # CHG-005：⑤ 本轮完成后再刷新一次关键帧，让 3D 手柄与画面坐标一致
            # （此时水果已在箱内；拖第一个水果时后端会 reset_fruits 复位）。
            assert prep.sim is not None
            _publish_layout(bus, prep.sim, "cycle_done")
            use_prepared = False
            if controls.stop_requested:
                _set_state(bus, controls, STATE_TERMINATED, "进程按原退出码 0 结束")
                print("[INFO] 会话已终止（STOP 收尾完成），进程退出码 0，"
                      "连接即将断开。", flush=True)
                time.sleep(0.35)   # 给 SSE 一次推送终态事件的机会（≤0.4 s）
                return 0
    except KeyboardInterrupt:
        print("[WARN][E_OK][0] 收到键盘中断，已按收尾路径退出。", flush=True)
        return 0
    finally:
        if frame_channel is not None:
            frame_channel.close()      # 停渲染线程、释放 OpenGL 上下文
        if handle is not None and dashboard_mod is not None:
            stop_res = dashboard_mod.DashboardServer.stop(handle)
            if not stop_res.ok:
                d6(f"看板关闭异常（仅告警）：{stop_res.message}")


if __name__ == "__main__":
    raise SystemExit(main())
