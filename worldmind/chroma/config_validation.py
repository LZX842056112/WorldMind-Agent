"""配置白名单与取值校验（CHG-001 拆分自 config.py）。

语义与首版完全一致：未知键一律拒绝（1001）、每个数值键有闭区间、
路径走 `paths.resolve_project_path` 沙箱。CHG-001 仅新增 `dashboard` 段校验。
"""

from __future__ import annotations

import json
from typing import Any

from .config_schema import (
    _DEFAULTS,
    SUPPORTED_VERSION,
    VALID_CLASSES,
    AppConfig,
    ArmConfig,
    BinConfig,
    CameraVisualConfig,
    ControlConfig,
    DashboardConfig,
    GenerationConfig,
    GraspConfig,
    LightVisualConfig,
    MaterialVisualConfig,
    RecordingConfig,
    SpawnArea,
    VisualConfig,
    _VISUAL_DEFAULTS,
    _GENERATION_DEFAULTS,
)
from .errors import ErrCode, Result, fail, ok
from .paths import resolve_project_path


_ARM_DETAIL_MATERIALS = {"arm_dark", "arm_light", "metal", "rubber", "joint_accent"}


def _check_keys(obj: dict[str, Any], allowed: set[str], where: str) -> Result[None]:
    unknown = sorted(set(obj) - allowed)
    if unknown:
        return fail(ErrCode.E_CONFIG_INVALID,
                    f"{where} 含未知字段: {unknown}")
    return ok(None)


def _check_required_keys(
    obj: dict[str, Any], required: set[str], where: str, *,
    optional: set[str] | None = None,
) -> Result[None]:
    r = _check_keys(obj, required if optional is None else required | optional, where)
    if not r.ok:
        return r
    missing = sorted(required - obj.keys())
    if missing:
        fields = ", ".join(f"{where}.{key}" for key in missing)
        return fail(ErrCode.E_CONFIG_INVALID, f"缺少必填字段: {fields}")
    return ok(None)


def _number(value: Any, lo: float, hi: float, where: str) -> Result[float]:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fail(ErrCode.E_CONFIG_INVALID, f"{where} 必须是数字")
    v = float(value)
    if not (lo <= v <= hi):
        return fail(ErrCode.E_CONFIG_INVALID, f"{where}={v} 越界 [{lo},{hi}]")
    return ok(v)


def _integer(value: Any, lo: int, hi: int, where: str) -> Result[int]:
    if isinstance(value, bool) or not isinstance(value, int):
        return fail(ErrCode.E_CONFIG_INVALID, f"{where} 必须是整数")
    if not (lo <= value <= hi):
        return fail(ErrCode.E_CONFIG_INVALID, f"{where}={value} 越界 [{lo},{hi}]")
    return ok(value)


def _vec(value: Any, n: int, lo: float, hi: float, where: str) -> Result[list[float]]:
    if not isinstance(value, list) or len(value) != n:
        return fail(ErrCode.E_CONFIG_INVALID, f"{where} 必须是长度 {n} 的数组")
    out: list[float] = []
    for i, item in enumerate(value):
        r = _number(item, lo, hi, f"{where}[{i}]")
        if not r.ok:
            return fail(r.code, r.message)
        out.append(r.data)
    return ok(out)


def _interval(value: Any, lo: float, hi: float, where: str) -> Result[list[float]]:
    r = _vec(value, 2, lo, hi, where)
    if not r.ok:
        return r
    if r.data[0] >= r.data[1]:
        return fail(ErrCode.E_CONFIG_INVALID, f"{where} 下界必须小于上界")
    return r


def _validate_generation(raw: Any) -> Result[GenerationConfig]:
    """CHG-004：生成参数白名单 + 区间校验。"""
    if not isinstance(raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "generation 必须是对象")
    allowed = set(_GENERATION_DEFAULTS)
    r = _check_required_keys(raw, allowed, "generation")
    if not r.ok:
        return fail(r.code, r.message)

    for name in ("random_counts", "randomize_seed"):
        if not isinstance(raw[name], bool):
            return fail(ErrCode.E_CONFIG_INVALID,
                        f"generation.{name} 必须是布尔")
    ncls = len(VALID_CLASSES)
    lows = (_integer(raw["min_per_class"], 1, 3, "generation.min_per_class"),
            _integer(raw["max_per_class"], 1, 3, "generation.max_per_class"))
    for rr in lows:
        if not rr.ok:
            return fail(rr.code, rr.message)
    if lows[0].data > lows[1].data:
        return fail(ErrCode.E_CONFIG_INVALID,
                    "generation.min_per_class 不得大于 max_per_class")

    totals = (_integer(raw["total_min"], ncls, ncls * 3,
                       "generation.total_min"),
              _integer(raw["total_max"], ncls, ncls * 3,
                       "generation.total_max"))
    for rr in totals:
        if not rr.ok:
            return fail(rr.code, rr.message)
    if totals[0].data > totals[1].data:
        return fail(ErrCode.E_CONFIG_INVALID,
                    "generation.total_min 不得大于 total_max")
    if totals[0].data < ncls * lows[0].data or \
            totals[1].data > ncls * lows[1].data:
        return fail(ErrCode.E_CONFIG_INVALID,
                    "generation 总数区间与每类区间不一致")

    spacing = _number(raw["min_spacing"], 0.05, 0.15,
                      "generation.min_spacing")
    radius = _number(raw["min_radius"], 0.10, 0.25,
                     "generation.min_radius")
    for rr in (spacing, radius):
        if not rr.ok:
            return fail(rr.code, rr.message)
    return ok(GenerationConfig(
        random_counts=raw["random_counts"],
        randomize_seed=raw["randomize_seed"],
        min_per_class=lows[0].data,
        max_per_class=lows[1].data,
        total_min=totals[0].data,
        total_max=totals[1].data,
        min_spacing=spacing.data,
        min_radius=radius.data,
    ))


def _validate_dashboard(raw: Any) -> Result[DashboardConfig]:
    """新增段：未知键仍拒绝；范围按 docs/chg001-design.md §7.1。"""
    if not isinstance(raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "dashboard 必须是对象")
    r = _check_required_keys(raw, {"enabled", "port", "max_clients", "queue_size",
                                   "push_interval_ms"}, "dashboard")
    if not r.ok:
        return fail(r.code, r.message)
    if not isinstance(raw["enabled"], bool):
        return fail(ErrCode.E_CONFIG_INVALID, "dashboard.enabled 必须是布尔")
    port = _integer(raw["port"], 1024, 65535, "dashboard.port")
    clients = _integer(raw["max_clients"], 1, 8, "dashboard.max_clients")
    queue = _integer(raw["queue_size"], 32, 1024, "dashboard.queue_size")
    push = _integer(raw["push_interval_ms"], 50, 1000,
                    "dashboard.push_interval_ms")
    for rr in (port, clients, queue, push):
        if not rr.ok:
            return fail(rr.code, rr.message)
    return ok(DashboardConfig(raw["enabled"], port.data, clients.data,
                              queue.data, push.data))


def _validate_visual(raw: Any) -> Result[VisualConfig]:
    """CHG-002：视觉段白名单 + 范围校验，风格与既有段一致（未知键 1001）。"""
    if not isinstance(raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "visual 必须是对象")
    r = _check_required_keys(raw, {"camera", "lights", "materials", "shadows",
                                   "fruit_detail"}, "visual")
    if not r.ok:
        return fail(r.code, r.message)

    # camera
    cam = raw["camera"]
    if not isinstance(cam, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "visual.camera 必须是对象")
    r = _check_required_keys(cam, {"pos", "look", "fovy"}, "visual.camera")
    if not r.ok:
        return fail(r.code, r.message)
    pos = _vec(cam["pos"], 3, -5.0, 5.0, "visual.camera.pos")
    look = _vec(cam["look"], 3, -2.0, 2.0, "visual.camera.look")
    fovy = _number(cam["fovy"], 20.0, 100.0, "visual.camera.fovy")
    for rr in (pos, look, fovy):
        if not rr.ok:
            return fail(rr.code, rr.message)

    # lights：至少 key/fill 两组，名称属于默认表（未知键拒绝）
    lights = raw["lights"]
    if not isinstance(lights, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "visual.lights 必须是对象")
    r = _check_required_keys(lights, {"key", "fill"}, "visual.lights",
                             optional={"rim"})
    if not r.ok:
        return fail(r.code, r.message)
    light_cfg: dict[str, LightVisualConfig] = {}
    for name in sorted(lights):
        item = lights[name]
        where = f"visual.lights.{name}"
        if not isinstance(item, dict):
            return fail(ErrCode.E_CONFIG_INVALID, f"{where} 必须是对象")
        r = _check_required_keys(item, {"pos", "target", "intensity", "castshadow",
                                        "directional", "color"}, where)
        if not r.ok:
            return fail(r.code, r.message)
        lp = _vec(item["pos"], 3, -5.0, 5.0, f"{where}.pos")
        lt = _vec(item["target"], 3, -2.0, 2.0, f"{where}.target")
        li = _number(item["intensity"], 0.0, 10.0, f"{where}.intensity")
        lc = _vec(item["color"], 3, 0.0, 1.0, f"{where}.color")
        for rr in (lp, lt, li, lc):
            if not rr.ok:
                return fail(rr.code, rr.message)
        for bname in ("castshadow", "directional"):
            if not isinstance(item[bname], bool):
                return fail(ErrCode.E_CONFIG_INVALID,
                            f"{where}.{bname} 必须是布尔")
        light_cfg[name] = LightVisualConfig(lp.data, lt.data, li.data,
                                             item["castshadow"],
                                             item["directional"], lc.data)

    # materials：键集合固定（含 bin_* 与 stem），未知键拒绝
    mats = raw["materials"]
    if not isinstance(mats, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "visual.materials 必须是对象")
    defaults = _VISUAL_DEFAULTS["materials"]
    r = _check_required_keys(mats, defaults.keys() - _ARM_DETAIL_MATERIALS,
                             "visual.materials", optional=_ARM_DETAIL_MATERIALS)
    if not r.ok:
        return fail(r.code, r.message)
    mat_cfg: dict[str, MaterialVisualConfig] = {}
    for name in sorted(defaults):
        # CHG-005 之前的配置没有机械臂细节材质。缺失的新增材质用默认值。
        item = mats.get(name, defaults[name])
        where = f"visual.materials.{name}"
        if not isinstance(item, dict):
            return fail(ErrCode.E_CONFIG_INVALID, f"{where} 必须是对象")
        r = _check_required_keys(item, {"color", "specular", "shininess"}, where)
        if not r.ok:
            return fail(r.code, r.message)
        color = _vec(item["color"], 4, 0.0, 1.0, f"{where}.color")
        spec = _number(item["specular"], 0.0, 1.0, f"{where}.specular")
        shine = _number(item["shininess"], 0.0, 1.0, f"{where}.shininess")
        for rr in (color, spec, shine):
            if not rr.ok:
                return fail(rr.code, rr.message)
        mat_cfg[name] = MaterialVisualConfig(color.data, spec.data, shine.data)

    for bname in ("shadows", "fruit_detail"):
        if not isinstance(raw[bname], bool):
            return fail(ErrCode.E_CONFIG_INVALID,
                        f"visual.{bname} 必须是布尔")
    return ok(VisualConfig(
        CameraVisualConfig(pos.data, look.data, fovy.data),
        light_cfg, mat_cfg, raw["shadows"], raw["fruit_detail"]))


def _validate_config(raw: dict[str, Any]) -> Result[AppConfig]:
    top_keys = set(_DEFAULTS)
    r = _check_keys(raw, top_keys, "配置顶层")
    if not r.ok:
        return fail(r.code, r.message)

    merged: dict[str, Any] = {}
    for key, default in _DEFAULTS.items():
        # 浅拷贝，避免修改调用方传入的对象
        merged[key] = raw[key] if key in raw else json.loads(json.dumps(default))

    version = merged["config_version"]
    if isinstance(version, bool) or version != SUPPORTED_VERSION:
        return fail(ErrCode.E_CONFIG_INVALID,
                    f"config_version={version} 不支持（仅支持 {SUPPORTED_VERSION}）")

    rr = _integer(merged["seed"], 0, 2**31 - 1, "seed")
    if not rr.ok:
        return fail(rr.code, rr.message)
    seed = rr.data
    rr = _number(merged["dt"], 0.0001, 0.01, "dt")
    if not rr.ok:
        return fail(rr.code, rr.message)
    dt = rr.data

    fruits_raw = merged["fruits"]
    if not isinstance(fruits_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "fruits 必须是对象")
    r = _check_keys(fruits_raw, set(VALID_CLASSES), "fruits")
    if not r.ok:
        return fail(r.code, r.message)
    fruits: dict[str, int] = {}
    for cls in VALID_CLASSES:
        value = fruits_raw.get(cls, _DEFAULTS["fruits"][cls])
        rr = _integer(value, 1, 3, f"fruits.{cls}")
        if not rr.ok:
            return fail(rr.code, rr.message)
        fruits[cls] = rr.data
    total = sum(fruits.values())
    if not (len(VALID_CLASSES) <= total <= 16):
        return fail(ErrCode.E_CONFIG_INVALID,
                    f"水果总数 {total} 越界，要求每类 1~3、合计 10~16")

    sa_raw = merged["spawn_area"]
    if not isinstance(sa_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "spawn_area 必须是对象")
    r = _check_required_keys(sa_raw, {"x", "y", "table_z"}, "spawn_area")
    if not r.ok:
        return fail(r.code, r.message)
    rx = _interval(sa_raw["x"], -1.0, 1.0, "spawn_area.x")
    ry = _interval(sa_raw["y"], -1.0, 1.0, "spawn_area.y")
    rz = _number(sa_raw["table_z"], 0.2, 0.6, "spawn_area.table_z")
    for rr in (rx, ry, rz):
        if not rr.ok:
            return fail(rr.code, rr.message)
    spawn = SpawnArea(rx.data, ry.data, rz.data)

    arm_raw = merged["arm"]
    if not isinstance(arm_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "arm 必须是对象")
    r = _check_required_keys(arm_raw, {"shoulder", "l1", "l2", "q_limits", "approach_z"}, "arm")
    if not r.ok:
        return fail(r.code, r.message)
    rs = _vec(arm_raw["shoulder"], 3, -1.0, 1.0, "arm.shoulder")
    rl1 = _number(arm_raw["l1"], 0.1, 0.6, "arm.l1")
    rl2 = _number(arm_raw["l2"], 0.1, 0.6, "arm.l2")
    rz = _number(arm_raw["approach_z"], 0.02, 0.3, "arm.approach_z")
    for rr in (rs, rl1, rl2, rz):
        if not rr.ok:
            return fail(rr.code, rr.message)
    ql_raw = arm_raw["q_limits"]
    if not isinstance(ql_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "arm.q_limits 必须是对象")
    r = _check_required_keys(ql_raw, {"base", "shoulder", "elbow"}, "arm.q_limits")
    if not r.ok:
        return fail(r.code, r.message)
    q_limits: dict[str, list[float]] = {}
    for name in ("base", "shoulder", "elbow"):
        rr = _interval(ql_raw[name], -4.0, 4.0, f"arm.q_limits.{name}")
        if not rr.ok:
            return fail(rr.code, rr.message)
        q_limits[name] = rr.data
    arm = ArmConfig(rs.data, rl1.data, rl2.data, q_limits, rz.data)

    bins_raw = merged["bins"]
    if not isinstance(bins_raw, list) or len(bins_raw) != len(VALID_CLASSES):
        return fail(ErrCode.E_CONFIG_INVALID,
                    f"bins 必须是长度 {len(VALID_CLASSES)} 的数组")
    bins: list[BinConfig] = []
    seen: set[str] = set()
    for i, item in enumerate(bins_raw):
        if not isinstance(item, dict):
            return fail(ErrCode.E_CONFIG_INVALID, f"bins[{i}] 必须是对象")
        r = _check_required_keys(item, {"class", "center", "half", "floor_z", "top_z"},
                                 f"bins[{i}]")
        if not r.ok:
            return fail(r.code, r.message)
        cls = item["class"]
        if cls not in VALID_CLASSES or cls in seen:
            return fail(ErrCode.E_CONFIG_INVALID,
                        f"bins[{i}].class 非法或重复: {cls}")
        seen.add(cls)
        rc = _vec(item["center"], 2, -1.0, 1.0, f"bins[{i}].center")
        rh = _vec(item["half"], 2, 0.03, 0.30, f"bins[{i}].half")
        rf = _number(item["floor_z"], 0.2, 0.8, f"bins[{i}].floor_z")
        rt = _number(item["top_z"], 0.2, 0.8, f"bins[{i}].top_z")
        for rr in (rc, rh, rf, rt):
            if not rr.ok:
                return fail(rr.code, rr.message)
        if rt.data <= rf.data:
            return fail(ErrCode.E_CONFIG_INVALID, f"bins[{i}].top_z 必须高于 floor_z")
        bins.append(BinConfig(cls, rc.data, rh.data, rf.data, rt.data))
    if seen != set(VALID_CLASSES):
        return fail(ErrCode.E_CONFIG_INVALID,
                    f"bins 必须覆盖 {len(VALID_CLASSES)} 个类别各一次")

    ctrl_raw = merged["control"]
    if not isinstance(ctrl_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "control 必须是对象")
    # 旧配置中的无效参数只允许读取，不进入运行期配置。
    r = _check_required_keys(ctrl_raw, {"kp", "kd", "settle_steps"}, "control",
                             optional={"phase_timeout_s"})
    if not r.ok:
        return fail(r.code, r.message)
    rkp = _number(ctrl_raw["kp"], 1.0, 1000.0, "control.kp")
    rkd = _number(ctrl_raw["kd"], 0.0, 200.0, "control.kd")
    rst = _integer(ctrl_raw["settle_steps"], 10, 500, "control.settle_steps")
    for rr in (rkp, rkd, rst):
        if not rr.ok:
            return fail(rr.code, rr.message)
    control = ControlConfig(rkp.data, rkd.data, rst.data)

    gr_raw = merged["grasp"]
    if not isinstance(gr_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "grasp 必须是对象")
    r = _check_required_keys(gr_raw, {"carry_tol", "finger_travel"}, "grasp",
                             optional={"radius"})
    if not r.ok:
        return fail(r.code, r.message)
    rc = _number(gr_raw["carry_tol"], 0.001, 0.05, "grasp.carry_tol")
    rf = _number(gr_raw["finger_travel"], 0.005, 0.05, "grasp.finger_travel")
    for rr in (rc, rf):
        if not rr.ok:
            return fail(rr.code, rr.message)
    grasp = GraspConfig(rc.data, rf.data)

    rec_raw = merged["recording"]
    if not isinstance(rec_raw, dict):
        return fail(ErrCode.E_CONFIG_INVALID, "recording 必须是对象")
    r = _check_required_keys(rec_raw, {"enabled", "fps", "width", "height", "max_seconds"},
                             "recording")
    if not r.ok:
        return fail(r.code, r.message)
    if not isinstance(rec_raw["enabled"], bool):
        return fail(ErrCode.E_CONFIG_INVALID, "recording.enabled 必须是布尔")
    fps = _integer(rec_raw["fps"], 1, 30, "recording.fps")
    width = _integer(rec_raw["width"], 320, 1920, "recording.width")
    height = _integer(rec_raw["height"], 240, 1080, "recording.height")
    secs = _integer(rec_raw["max_seconds"], 1, 60, "recording.max_seconds")
    for rr in (fps, width, height, secs):
        if not rr.ok:
            return fail(rr.code, rr.message)
    if fps.data * secs.data > 120:
        return fail(ErrCode.E_CONFIG_INVALID,
                    "recording.fps * max_seconds 不得超过帧上限 120")
    recording = RecordingConfig(rec_raw["enabled"], fps.data, width.data,
                                height.data, secs.data)

    gd = _validate_generation(merged["generation"])
    if not gd.ok:
        return fail(gd.code, gd.message)

    rd = _validate_dashboard(merged["dashboard"])
    if not rd.ok:
        return fail(rd.code, rd.message)

    vd = _validate_visual(merged["visual"])
    if not vd.ok:
        return fail(vd.code, vd.message)

    rp = resolve_project_path(merged["output_dir"])
    if not rp.ok:
        return fail(rp.code, rp.message)

    return ok(AppConfig(
        config_version=SUPPORTED_VERSION,
        seed=seed,
        dt=dt,
        fruits=fruits,
        spawn_area=spawn,
        arm=arm,
        bins=bins,
        control=control,
        grasp=grasp,
        recording=recording,
        output_dir=str(merged["output_dir"]),
        generation=gd.data,
        output_path=rp.data,
        dashboard=rd.data,
        visual=vd.data,
    ))
