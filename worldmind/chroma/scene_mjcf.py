"""MJCF 字符串生成、场景构建与仿真句柄填充（CHG-001 拆分自 scene.py）。

零外部资产、零网络请求：全部几何体由字符串在运行时生成。相机 xyaxes、
weld 的 solimp/solref/relpose、自由关节阻尼 3.0 等不变量一律按原值保留。
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import mujoco
import numpy as np

from .config import VALID_CLASSES, AppConfig
from .errors import ErrCode, Result, fail, ok
from .scene_model import (
    FRUIT_SPECS,
    Fruit,
    SceneBundle,
    SimHandle,
    generate_fruits,
    sample_positions_for_fruits,
)


_InitialStateWriter = Callable[[list[dict[str, Any]]], Result[None]]


def _fmt(v: float) -> str:
    return f"{v:.8f}"


def _v3(values: list[float] | np.ndarray) -> str:
    return " ".join(_fmt(float(v)) for v in values[:3])


def _v4(values: list[float]) -> str:
    return " ".join(_fmt(float(v)) for v in values[:4])


def _quat_toward(pos: list[float], target: list[float]) -> str:
    """把 MJCF 灯光默认的 -Z 方向旋到 pos→target；与相机 xyaxes 算法互相独立。

    返回 w x y z 四元数，用于把 <light> 放入带朝向的 body（MuJoCo 4.0.1 的
    <light> 本身不接受 quat/direction/color，只接受 diffuse/specular）。
    """
    a = np.array([0.0, 0.0, -1.0])
    b = np.asarray(target, dtype=float) - np.asarray(pos, dtype=float)
    norm = float(np.linalg.norm(b))
    if norm < 1e-8:
        return "1 0 0 0"
    b = b / norm
    cross = np.cross(a, b)
    dot = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if dot <= -1.0 + 1e-9:                       # 反向：绕 X 轴 180°
        return "0 1 0 0"
    s = float(np.linalg.norm(cross))
    if s < 1e-9:                                 # 同向：单位四元数
        return "1 0 0 0"
    axis = cross / s
    half = 0.5 * float(np.arccos(dot))
    return " ".join(_fmt(v) for v in
                    [np.cos(half), axis[0] * np.sin(half),
                     axis[1] * np.sin(half), axis[2] * np.sin(half)])


def _visual_geom(name: str, shape: str, size: str, material: str,
                 *, pos: str | None = None, fromto: str | None = None,
                 quat: str | None = None) -> str:
    """细节几何：零密度、零碰撞，只用于渲染，绝不参与动力学/接触。"""
    attrs = [f'name="{name}"', f'type="{shape}"', f'size="{size}"',
             f'material="{material}"']
    if pos:
        attrs.append(f'pos="{pos}"')
    if fromto:
        attrs.append(f'fromto="{fromto}"')
    if quat:
        attrs.append(f'quat="{quat}"')
    attrs.append('density="0"')
    attrs.append('contype="0"')
    attrs.append('conaffinity="0"')
    return "<geom " + " ".join(attrs) + "/>"


# 圆柱默认轴向为局部 +Z；下面两个四元数把它转到 +X / +Y（只用于纯视觉圆盘/法兰）。
_QUAT_Z_TO_X = "0.70710678 0 0.70710678 0"
_QUAT_Z_TO_Y = "0.70710678 0.70710678 0 0"


def _build_xml(cfg: AppConfig, fruits: list[Fruit]) -> str:
    a = cfg.arm
    sx, sy, sz = a.shoulder
    l1, l2 = a.l1, a.l2
    ql = a.q_limits
    parts: list[str] = []

    parts.append('<mujoco model="fruit-sort-sim">')
    parts.append('<compiler angle="radian" coordinate="local"/>')
    parts.append(
        f'<option timestep="{_fmt(cfg.dt)}" gravity="0 0 -9.81" '
        'integrator="Euler" iterations="20" ls_iterations="20"/>'
    )
    # CHG-002：减弱默认头灯（ambient 0.09，避免冲掉浅阴影），主照明交给配置灯光。
    parts.append(
        '<visual><global azimuth="120" elevation="-25"/>'
        '<headlight ambient="0.09 0.09 0.09" '
        'diffuse="0.18 0.18 0.18" specular="0.04 0.04 0.04"/></visual>'
    )

    # 材质全部来自 visual 配置；仍为零贴图、零外部资产、字符串内联。
    vis = cfg.visual
    parts.append('<asset>')
    material_names = {
        "ground": "mat_ground", "table": "mat_table", "arm": "mat_arm",
        "joint": "mat_joint", "bin": "mat_bin", "stem": "mat_stem",
        # CHG-005：机械臂细节材质
        "arm_dark": "mat_arm_dark", "arm_light": "mat_arm_light",
        "metal": "mat_metal", "rubber": "mat_rubber",
        "joint_accent": "mat_joint_accent",
    }
    for cls in VALID_CLASSES:
        material_names[cls] = f"mat_{cls}"
        material_names[f"bin_{cls}"] = f"mat_bin_{cls}"
    for key, mat_name in material_names.items():
        m = vis.materials[key]
        parts.append(
            f'<material name="{mat_name}" rgba="{_v4(m.color)}" '
            f'specular="{_fmt(m.specular)}" shininess="{_fmt(m.shininess)}"/>'
        )
    parts.append('</asset>')

    parts.append('<worldbody>')

    # CHG-002：配置灯光。MuJoCo 4.0.1 的 <light> 不接受 quat/color/direction，
    # 因此把灯放进一个朝向 pos→target 的无质量 body，用 diffuse/specular 表达颜色。
    for name, light in sorted(vis.lights.items()):
        cast = bool(light.castshadow) and bool(vis.shadows)
        spec = " ".join(_fmt(float(c) * 0.5) for c in light.color)
        parts.append(
            f'<body name="light_{name}_body" pos="{_v3(light.pos)}" '
            f'quat="{_quat_toward(light.pos, light.target)}">'
            f'<light name="light_{name}" '
            f'directional="{str(bool(light.directional)).lower()}" '
            f'intensity="{_fmt(light.intensity)}" '
            f'castshadow="{str(cast).lower()}" '
            f'diffuse="{_v3(light.color)}" specular="{spec}"/>'
            '</body>'
        )
    parts.append('<geom name="ground" type="plane" size="2 2 0.1" '
                 'material="mat_ground" contype="1" conaffinity="1"/>')
    table_top = float(cfg.spawn_area.table_z)
    table_half = 0.05
    parts.append(f'<geom name="table" type="box" pos="0 0 {_fmt(table_top - table_half)}" '
                 f'size="0.55 0.45 {_fmt(table_half)}" '
                 'material="mat_table" contype="1" conaffinity="1"/>')

    # 机械臂立柱：圆柱立柱 + 台面底法兰 + 四颗地脚螺栓（纯视觉，不参与接触）。
    col_half = max(0.01, (sz - table_top) / 2.0)
    parts.append(
        f'<geom name="support" type="cylinder" '
        f'pos="0 0 {_fmt(table_top + col_half)}" size="0.030 {_fmt(col_half)}" '
        'material="mat_arm_dark" contype="0" conaffinity="0"/>')
    if vis.fruit_detail:
        parts.append(_visual_geom("support_flange", "cylinder", "0.075 0.008",
                                  "mat_metal",
                                  pos=f"0 0 {_fmt(table_top + 0.008)}"))
        for k, (bx, by) in enumerate(((0.052, 0.052), (-0.052, 0.052),
                                      (0.052, -0.052), (-0.052, -0.052))):
            parts.append(_visual_geom(
                f"support_bolt_{k}", "cylinder", "0.006 0.005", "mat_metal",
                pos=f"{_fmt(bx)} {_fmt(by)} {_fmt(table_top + 0.020)}"))

    # 三个类别箱：底板参与碰撞，四壁纯视觉（落箱判定以坐标+速度为准）。
    bin_mat = {cls: f"mat_bin_{cls}" for cls in VALID_CLASSES}
    for b in cfg.bins:
        bx, by = b.center
        hx, hy = b.hx, b.hy
        thick = 0.005
        parts.append(
            f'<geom name="bin_floor_{b.cls}" type="box" '
            f'pos="{_fmt(bx)} {_fmt(by)} {_fmt(b.floor_z - thick)}" '
            f'size="{_fmt(hx)} {_fmt(hy)} {_fmt(thick)}" '
            f'material="{bin_mat[b.cls]}" contype="1" conaffinity="1"/>'
        )
        wall_h = (b.top_z - b.floor_z) / 2
        wall_z = b.floor_z + wall_h
        for k, (wx, wy, wsize) in enumerate((
            (bx, by - hy, (hx, thick, wall_h)),
            (bx, by + hy, (hx, thick, wall_h)),
            (bx - hx, by, (thick, hy, wall_h)),
            (bx + hx, by, (thick, hy, wall_h)),
        )):
            parts.append(
                f'<geom name="bin_wall_{b.cls}_{k}" type="box" '
                f'pos="{_fmt(wx)} {_fmt(wy)} {_fmt(wall_z)}" '
                f'size="{_fmt(wsize[0])} {_fmt(wsize[1])} {_fmt(wsize[2])}" '
                f'material="{bin_mat[b.cls]}" contype="0" conaffinity="0"/>'
            )

    # 机械臂：base(Z 偏航) -> shoulder(绕 -Y) -> elbow(绕 -Y) -> grasp_anchor。
    # 关节轴取 0 -1 0，使正关节角抬高连杆，与 6.3.2 的 IK 公式一致。
    # CHG-005：主连杆/关节轴/限位一字不改，只追加零密度、零碰撞的纯视觉细节件。
    detail = bool(vis.fruit_detail)
    parts.append(
        f'<body name="base" pos="{_fmt(sx)} {_fmt(sy)} {_fmt(sz)}">'
        f'<joint name="j_base" type="hinge" axis="0 0 1" '
        f'range="{_fmt(ql["base"][0])} {_fmt(ql["base"][1])}" damping="0"/>'
        f'<geom type="cylinder" size="0.045 0.02" material="mat_joint" '
        f'contype="0" conaffinity="0"/>'
        + (_visual_geom("base_cap", "cylinder", "0.052 0.006", "mat_arm_light",
                        pos="0 0 0.013")
           # 底座壳体 / 金属环 / 肩部双耳圆盘 + 轴盖
           + _visual_geom("base_shell", "cylinder", "0.058 0.022",
                          "mat_arm_dark", pos="0 0 -0.012")
           + _visual_geom("base_ring", "cylinder", "0.050 0.005", "mat_metal",
                          pos="0 0 0.021")
           + _visual_geom("shoulder_ear_r", "cylinder", "0.030 0.007",
                          "mat_arm_light", pos="0 0.034 0",
                          quat=_QUAT_Z_TO_Y)
           + _visual_geom("shoulder_ear_l", "cylinder", "0.030 0.007",
                          "mat_arm_light", pos="0 -0.034 0",
                          quat=_QUAT_Z_TO_Y)
           + _visual_geom("shoulder_cap_r", "cylinder", "0.014 0.004",
                          "mat_joint_accent", pos="0 0.042 0",
                          quat=_QUAT_Z_TO_Y)
           + _visual_geom("shoulder_cap_l", "cylinder", "0.014 0.004",
                          "mat_joint_accent", pos="0 -0.042 0",
                          quat=_QUAT_Z_TO_Y)
           if detail else "")
    )
    parts.append(
        f'<body name="shoulder" pos="0 0 0">'
        f'<joint name="j_shoulder" type="hinge" axis="0 -1 0" '
        f'range="{_fmt(ql["shoulder"][0])} {_fmt(ql["shoulder"][1])}" damping="0"/>'
        f'<geom type="capsule" fromto="0 0 0 {_fmt(l1)} 0 0" size="0.018" '
        f'material="mat_arm" contype="0" conaffinity="0"/>'
        + (_visual_geom("shoulder_ball", "sphere", "0.026", "mat_joint")
           + _visual_geom("shoulder_shroud", "capsule",
                          f'0.023 {_fmt(l1 * 0.55)}', "mat_arm_light",
                          fromto=f'0.02 0 0 {_fmt(l1 * 0.78)} 0 0')
           # 大臂两侧加强板（贴壁薄筋）+ 线缆护套
           + _visual_geom("upper_plate_r", "box",
                          f'{_fmt(l1 * 0.34)} 0.0025 0.007', "mat_arm_dark",
                          pos=f'{_fmt(l1 * 0.46)} 0.020 0')
           + _visual_geom("upper_plate_l", "box",
                          f'{_fmt(l1 * 0.34)} 0.0025 0.007', "mat_arm_dark",
                          pos=f'{_fmt(l1 * 0.46)} -0.020 0')
           + _visual_geom("upper_cable", "capsule", "0.0055 0.0",
                          "mat_rubber",
                          fromto=f'0.03 -0.028 0.014 '
                                 f'{_fmt(l1 * 0.88)} -0.022 0.020')
           if detail else "")
    )
    parts.append(
        f'<body name="elbow" pos="{_fmt(l1)} 0 0">'
        f'<joint name="j_elbow" type="hinge" axis="0 -1 0" '
        f'range="{_fmt(ql["elbow"][0])} {_fmt(ql["elbow"][1])}" damping="0"/>'
        f'<geom type="capsule" fromto="0 0 0 {_fmt(l2 - 0.04)} 0 0" size="0.015" '
        f'material="mat_arm" contype="0" conaffinity="0"/>'
        + (_visual_geom("elbow_ball", "sphere", "0.022", "mat_joint")
           # 肘部壳体 + 轴盖 + 小臂加强板 + 小臂线缆
           + _visual_geom("elbow_housing", "cylinder", "0.026 0.024",
                          "mat_arm_dark", quat=_QUAT_Z_TO_Y)
           + _visual_geom("elbow_cap_r", "cylinder", "0.013 0.004",
                          "mat_metal", pos="0 0.026 0", quat=_QUAT_Z_TO_Y)
           + _visual_geom("elbow_cap_l", "cylinder", "0.013 0.004",
                          "mat_metal", pos="0 -0.026 0", quat=_QUAT_Z_TO_Y)
           + _visual_geom("fore_plate_r", "box",
                          f'{_fmt(l2 * 0.30)} 0.0025 0.006', "mat_arm_dark",
                          pos=f'{_fmt(l2 * 0.42)} 0.017 0')
           + _visual_geom("fore_plate_l", "box",
                          f'{_fmt(l2 * 0.30)} 0.0025 0.006', "mat_arm_dark",
                          pos=f'{_fmt(l2 * 0.42)} -0.017 0')
           + _visual_geom("fore_cable", "capsule", "0.0045 0.0", "mat_rubber",
                          fromto=f'0.02 0.024 0.010 '
                                 f'{_fmt(l2 * 0.70)} 0.018 0.014')
           if detail else "")
    )
    # 夹持中心：无质量锚点，weld 约束挂在这里，避免与水果碰撞；腕部法兰/掌部基座
    # 均为零密度零碰撞视觉件，不改变锚点位置与 weld 相对位姿。
    parts.append(
        f'<body name="grasp_anchor" pos="{_fmt(l2)} 0 0">'
        '<site name="grasp_site" size="0.004" rgba="0.1 0.9 0.9 1"/>'
        + (_visual_geom("wrist_flange", "cylinder", "0.022 0.006", "mat_metal",
                        pos="-0.032 0 0", quat=_QUAT_Z_TO_X)
           + _visual_geom("wrist_housing", "cylinder", "0.020 0.008",
                          "mat_arm_dark", pos="-0.018 0 0", quat=_QUAT_Z_TO_X)
           + _visual_geom("palm_base", "box", "0.005 0.044 0.016",
                          "mat_arm_dark", pos="-0.006 0 0")
           if detail else "")
        + '</body>'
    )
    # 两指纯视觉（不参与接触），沿局部 Y 滑动：两指 body 的 y 基准 ±0.045，
    # 与 slide 轴同向，闭合时两指相向收拢（slide 轴、行程与 finger_travel 不变）。
    for side, sign in (("l", -1.0), ("r", 1.0)):
        inner = -sign                     # 内侧（朝向夹持中心）方向
        claw = (_visual_geom(f"finger_root_{side}", "box", "0.008 0.007 0.013",
                             "mat_arm_light", pos="-0.014 0 0")
                + _visual_geom(f"finger_body_{side}", "box",
                               "0.016 0.005 0.009", "mat_arm_light",
                               pos="0.016 0 0")
                + _visual_geom(f"finger_pad_{side}", "box", "0.012 0.002 0.007",
                               "mat_rubber",
                               pos=f"0.014 {_fmt(inner * 0.0075)} 0")
                + _visual_geom(f"finger_tip_{side}", "box", "0.004 0.005 0.007",
                               "mat_metal", pos="0.036 0 0")
                if detail else "")
        parts.append(
            f'<body name="finger_{side}" pos="{_fmt(l2)} {_fmt(sign * 0.045)} 0">'
            f'<joint name="j_finger_{side}" type="slide" axis="0 1 0" '
            f'range="-0.05 0.05"/>'
            f'<geom type="box" size="0.012 0.006 0.020" material="mat_arm_dark" '
            f'contype="0" conaffinity="0"/>{claw}</body>'
        )
    parts.append('</body>')  # elbow
    parts.append('</body>')  # shoulder
    parts.append('</body>')  # base

    # 水果：固定顺序、固定 ID、自由关节。
    for f in fruits:
        x, y, z = f.initial_pos
        if f.shape == "capsule":
            # 胶囊绕 Y 转 90° 横放于 X 方向。
            geom = (f'<geom name="geom_{f.fruit_id}" type="capsule" '
                    f'size="{_fmt(f.geom_size[0])} {_fmt(f.geom_size[1])}" '
                    'quat="0.70710678 0 0.70710678 0" '
                    f'material="mat_{f.cls}" density="900" '
                    'contype="1" conaffinity="1"/>')
        else:
            geom = (f'<geom name="geom_{f.fruit_id}" type="sphere" '
                    f'size="{_fmt(f.geom_size[0])}" '
                    f'material="mat_{f.cls}" density="900" '
                    'contype="1" conaffinity="1"/>')
        # 视觉细节：只在主碰撞 geom 之外追加零密度/零碰撞几何；主 geom 原样保留。
        detail = ""
        if vis.fruit_detail:
            hz = float(FRUIT_SPECS[f.cls]["half_z"])
            if f.shape == "capsule":
                # banana：三段胶囊拼出轻微弧形，主胶囊不动。
                banana_quat = "0.70710678 0 0.70710678 0"
                for k, (dx, dz) in enumerate(((-0.030, -0.005),
                                              (0.000, 0.003),
                                              (0.030, -0.005))):
                    detail += _visual_geom(
                        f"banana_arc_{f.fruit_id}_{k}", "capsule",
                        "0.019 0.018", f"mat_{f.cls}",
                        pos=f"{_fmt(dx)} 0 {_fmt(dz)}", quat=banana_quat)
            elif f.cls == "apple":
                detail = (
                    _visual_geom(f"stem_{f.fruit_id}", "cylinder", "0.003 0.010",
                                 "mat_stem", pos=f"0 0 {_fmt(hz + 0.004)}")
                    + _visual_geom(f"leaf_{f.fruit_id}", "box",
                                   "0.010 0.005 0.002", "mat_stem",
                                   pos=f"0.012 0 {_fmt(hz + 0.011)}",
                                   quat="0.94 0 0.34 0")
                )
            elif f.cls in ("orange", "mandarin", "pomelo"):
                detail = _visual_geom(
                    f"navel_{f.fruit_id}", "sphere", "0.006", "mat_stem",
                    pos=f"0 0 {_fmt(hz)}")
                if f.cls == "pomelo":
                    for k, dx in enumerate((-0.014, 0.014)):
                        detail += _visual_geom(
                            f"pomelo_ridge_{f.fruit_id}_{k}", "sphere",
                            "0.005", "mat_stem",
                            pos=f"{_fmt(dx)} 0 {_fmt(hz * 0.75)}")
            elif f.cls in ("plum", "pear", "peach"):
                detail = _visual_geom(
                    f"stem_{f.fruit_id}", "cylinder", "0.0025 0.008",
                    "mat_stem", pos=f"0 0 {_fmt(hz + 0.004)}")
                if f.cls == "peach":
                    detail += _visual_geom(
                        f"peach_leaf_{f.fruit_id}", "box",
                        "0.010 0.005 0.002", "mat_stem",
                        pos=f"0.011 0 {_fmt(hz + 0.010)}",
                        quat="0.94 0 0.34 0")
            elif f.cls == "grape":
                for k, (dx, dy) in enumerate(((-0.010, 0.008),
                                              (0.010, 0.008), (0.0, -0.011))):
                    detail += _visual_geom(
                        f"grape_bead_{f.fruit_id}_{k}", "sphere", "0.011",
                        f"mat_{f.cls}",
                        pos=f"{_fmt(dx)} {_fmt(dy)} {_fmt(hz * 0.7)}")
            elif f.cls == "kiwi":
                detail = _visual_geom(
                    f"kiwi_core_{f.fruit_id}", "sphere", "0.008",
                    "mat_stem", pos=f"0 0 {_fmt(hz)}")
                for k, ang in enumerate((0.0, 1.57, 3.14, 4.71)):
                    detail += _visual_geom(
                        f"kiwi_seed_{f.fruit_id}_{k}", "sphere", "0.003",
                        "mat_stem",
                        pos=f"{_fmt(0.016 * math.cos(ang))} "
                            f"{_fmt(0.016 * math.sin(ang))} {_fmt(hz * 0.85)}")
        parts.append(
            f'<body name="{f.body_name}" pos="{_fmt(x)} {_fmt(y)} {_fmt(z)}">'
            f'<freejoint name="free_{f.fruit_id}"/>{geom}{detail}</body>'
        )

    # 离屏渲染相机：pos/look/fovy 来自 visual 配置，俯视工作台，机械臂与三个箱同框。
    # MuJoCo 4.0.1 的 camera 元素不接受 lookat 属性，仍由 xyaxes 显式给出（算法不变）。
    cam_pos = np.asarray(vis.camera.pos, dtype=float)
    cam_look = np.asarray(vis.camera.look, dtype=float)
    forward = cam_look - cam_pos
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0]))
    right = right / np.linalg.norm(right)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)
    parts.append(
        '<camera name="demo_cam" '
        f'pos="{_fmt(cam_pos[0])} {_fmt(cam_pos[1])} {_fmt(cam_pos[2])}" '
        f'xyaxes="{_fmt(right[0])} {_fmt(right[1])} {_fmt(right[2])} '
        f'{_fmt(up[0])} {_fmt(up[1])} {_fmt(up[2])}" '
        f'fovy="{_fmt(vis.camera.fovy)}"/>'
    )
    parts.append('</worldbody>')

    # 三路力矩执行器：自定义 PD（kp/kd 来自配置）写入 ctrl。
    parts.append('<actuator>')
    for name, joint in (("a_base", "j_base"), ("a_shoulder", "j_shoulder"),
                        ("a_elbow", "j_elbow")):
        parts.append(
            f'<motor name="{name}" joint="{joint}" ctrllimited="true" '
            'ctrlrange="-200 200"/>'
        )
    parts.append('</actuator>')

    # 每个水果一个 weld；relpose 为零位移+单位四元数，即质心与夹持中心重合。
    # 约束默认关闭，由 controller.grasp 在到位后激活。
    parts.append('<equality>')
    for f in fruits:
        parts.append(
            f'<weld name="weld_{f.fruit_id}" body1="grasp_anchor" '
            f'body2="{f.body_name}" solimp="0.9 0.95 0.001" '
            'solref="0.02 1" relpose="0 0 0 1 0 0 0"/>'
        )
    parts.append('</equality>')
    parts.append('</mujoco>')
    return "\n".join(parts)



def _initial_state(fruits: list[Fruit],
                   positions: dict[str, np.ndarray]) -> list[dict[str, Any]]:
    return [
        {
            "fruit_id": f.fruit_id,
            "class": f.cls,
            "color": f.color,
            "shape": f.shape,
            "initial_qpos": [
                float(v) for v in positions.get(f.fruit_id, f.initial_pos)
            ],
        }
        for f in fruits
    ]


def build_scene(cfg: AppConfig, *, seed: int | None = None,
                counts: dict[str, int] | None = None) -> Result[SceneBundle]:
    """生成 MJCF 字符串与水果注册表；不构造模型（由 reset_simulation 完成）。"""
    try:
        fruits = generate_fruits(cfg, seed=seed, counts=counts)
        xml = _build_xml(cfg, fruits)
    except (ValueError, TypeError, KeyError) as exc:
        return fail(ErrCode.E_SCENE_BUILD, f"MJCF 生成失败: {exc}")

    fruit_by_id = {f.fruit_id: f for f in fruits}
    initial_state = _initial_state(fruits, {})
    return ok(SceneBundle(xml, fruits, fruit_by_id, list(cfg.bins), initial_state))


def reset_simulation(bundle: SceneBundle, cfg: AppConfig) -> Result[SimHandle]:
    """由 MJCF 字符串构造 mjModel / mjData，填充所有运行期 id。"""
    try:
        model = mujoco.MjModel.from_xml_string(bundle.model_xml)
        data = mujoco.MjData(model)
    except Exception as exc:  # MuJoCo 抛出的是自有异常类型
        return fail(ErrCode.E_SCENE_BUILD, f"MuJoCo 模型构造失败: {exc}")

    def jid(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name))

    def aid(name: str) -> int:
        return int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name))

    joint_ids = {name: jid(f"j_{name}") for name in
                 ("base", "shoulder", "elbow")}
    actuator_ids = {name: aid(f"a_{name}") for name in
                    ("base", "shoulder", "elbow")}
    finger_ids = {side: jid(f"j_finger_{side}") for side in ("l", "r")}
    finger_qadr = {
        side: int(model.jnt_qposadr[finger_ids[side]]) for side in ("l", "r")
    }
    if any(v < 0 for v in list(joint_ids.values()) + list(actuator_ids.values())
           + list(finger_ids.values())):
        return fail(ErrCode.E_SCENE_BUILD, "MJCF 中缺少必需的关节或执行器")

    grasp_site_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE,
                                          "grasp_site"))
    if grasp_site_id < 0:
        return fail(ErrCode.E_SCENE_BUILD, "MJCF 中缺少 grasp_site")

    weld_ids: dict[str, int] = {}
    fruit_qadr: dict[str, int] = {}
    fruit_vadr: dict[str, int] = {}
    for f in bundle.fruits:
        wid = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_EQUALITY,
                                    f"weld_{f.fruit_id}"))
        j = jid(f"free_{f.fruit_id}")
        if wid < 0 or j < 0:
            return fail(ErrCode.E_SCENE_BUILD,
                        f"MJCF 中缺少 {f.fruit_id} 的 weld/freejoint")
        weld_ids[f.fruit_id] = wid
        fruit_qadr[f.fruit_id] = int(model.jnt_qposadr[j])
        fruit_vadr[f.fruit_id] = int(model.jnt_dofadr[j])
        f.mj_body_id = int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY,
                                             f.body_name))

    # 自由关节加线性/角阻尼，保证释放后速度快速收敛（verify_in_bin 阈值 0.05）。
    for vadr in fruit_vadr.values():
        model.dof_damping[vadr:vadr + 6] = 3.0

    # 所有 weld 初始关闭。
    data.eq_active[:] = 0
    model.eq_active0[:] = 0
    mujoco.mj_forward(model, data)

    return ok(SimHandle(
        bundle=bundle,
        cfg=cfg,
        model=model,
        data=data,
        joint_ids=joint_ids,
        actuator_ids=actuator_ids,
        finger_ids=finger_ids,
        finger_qadr=finger_qadr,
        grasp_site_id=grasp_site_id,
        weld_ids=weld_ids,
        fruit_qadr=fruit_qadr,
        fruit_vadr=fruit_vadr,
    ))


# --------------------------------------------------------------------------
# CHG-004：运行期布局编辑（拖动 / 随机重排）
# --------------------------------------------------------------------------
def fruit_positions(sim: SimHandle) -> dict[str, list[float]]:
    """从 qpos 读取全部水果坐标，供看板做只读展示。"""
    out: dict[str, list[float]] = {}
    for fid, adr in sim.fruit_qadr.items():
        out[fid] = [round(float(v), 4) for v in
                    np.asarray(sim.data.qpos[adr:adr + 3], dtype=float)]
    return out


def _write_fruit_pos(sim: SimHandle, fruit: Fruit, pos: np.ndarray) -> None:
    adr = sim.fruit_qadr[fruit.fruit_id]
    sim.data.qpos[adr:adr + 3] = pos
    sim.data.qpos[adr + 3:adr + 7] = np.array([1.0, 0.0, 0.0, 0.0])
    vadr = sim.fruit_vadr[fruit.fruit_id]
    sim.data.qvel[vadr:vadr + 6] = 0.0
    sim.data.eq_active[sim.weld_ids[fruit.fruit_id]] = 0


def reset_fruits(sim: SimHandle) -> None:
    """把所有水果恢复到 initial_pos，并清除夹持/速度/weld 状态。"""
    for fruit in sim.bundle.fruits:
        _write_fruit_pos(sim, fruit, fruit.initial_pos)
    sim.carry_fruit_id = None
    sim.carry_degraded = False
    mujoco.mj_forward(sim.model, sim.data)


def sync_initial_state(bundle: SceneBundle) -> None:
    """布局变化后同步 initial_state.json 的内存数据源。"""
    bundle.initial_state = _initial_state(bundle.fruits, {})


def _apply_layout(sim: SimHandle, positions: dict[str, np.ndarray],
                  save_initial_state: _InitialStateWriter | None) -> Result[None]:
    initial_state = _initial_state(sim.bundle.fruits, positions)
    if save_initial_state is not None:
        written = save_initial_state(initial_state)
        if not written.ok:
            return written

    for fruit in sim.bundle.fruits:
        fruit.initial_pos = positions.get(fruit.fruit_id, fruit.initial_pos)
    reset_fruits(sim)
    sim.bundle.initial_state = initial_state
    return ok(None)


def apply_random_layout(
    cfg: AppConfig, sim: SimHandle, seed: int | None = None, *,
    save_initial_state: _InitialStateWriter | None = None,
) -> Result[dict[str, Any]]:
    """随机重排当前场景的水果位置；数量与类别保持不变。"""
    try:
        new_pos = sample_positions_for_fruits(cfg, sim.bundle.fruits, seed)
    except (KeyError, ValueError, TypeError) as exc:
        return fail(ErrCode.E_SCENE_BUILD, f"随机重排失败: {exc}")
    applied = _apply_layout(sim, new_pos, save_initial_state)
    if not applied.ok:
        return fail(applied.code, applied.message)
    return ok({"fruit_xyz": fruit_positions(sim),
               "counts": dict(cfg.fruits), "reason": "rearrange"})


def apply_move(
    sim: SimHandle, fruit_id: str, x: Any, y: Any, *,
    save_initial_state: _InitialStateWriter | None = None,
) -> Result[dict[str, Any]]:
    """把一颗水果移到给定 XY；越界、过近、未知 ID 一律拒绝。"""
    fruit = sim.bundle.fruit_by_id.get(fruit_id)
    if fruit is None:
        return fail(ErrCode.E_CONFIG_INVALID, f"未知水果 ID: {fruit_id}")
    if isinstance(x, bool) or isinstance(y, bool) or \
            not isinstance(x, (int, float)) or not isinstance(y, (int, float)):
        return fail(ErrCode.E_CONFIG_INVALID, "拖动坐标必须是数字")
    px, py = float(x), float(y)
    if not (math.isfinite(px) and math.isfinite(py)):
        return fail(ErrCode.E_CONFIG_INVALID, "拖动坐标必须是有限数值")

    cfg = sim.cfg
    x0, x1 = cfg.spawn_area.x
    y0, y1 = cfg.spawn_area.y
    spacing = cfg.generation.min_spacing
    radius = cfg.generation.min_radius
    if not (x0 <= px <= x1 and y0 <= py <= y1):
        return fail(ErrCode.E_CONFIG_INVALID,
                    f"拖动坐标越界: x={px}, y={py}")
    if math.hypot(px, py) < radius:
        return fail(ErrCode.E_CONFIG_INVALID, "拖动目标超出机械臂可达区域")

    for other in sim.bundle.fruits:
        if other.fruit_id == fruit_id:
            continue
        op = other.initial_pos
        if math.hypot(px - float(op[0]), py - float(op[1])) < spacing:
            return fail(ErrCode.E_CONFIG_INVALID,
                        f"拖动目标与 {other.fruit_id} 过近")
    z = cfg.spawn_area.table_z + float(FRUIT_SPECS[fruit.cls]["half_z"])
    pos = np.array([px, py, z], dtype=float)
    applied = _apply_layout(sim, {fruit_id: pos}, save_initial_state)
    if not applied.ok:
        return fail(applied.code, applied.message)
    return ok({"fruit_xyz": fruit_positions(sim),
               "counts": dict(cfg.fruits), "reason": "move",
               "fruit_id": fruit_id})
