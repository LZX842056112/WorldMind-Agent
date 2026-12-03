"""控制器门面（facade）：对外名字不变，内部转调 kinematics / motion。

CHG-001 拆分：IK 与关节位姿工具在 `controller_kinematics`；相位轨迹、
weld/D2、落箱校验在 `controller_motion`。相位常量与 IK 公式原样保留，
调用方（sorter / tests）的 `from controller import ...` 无需修改。
"""

from __future__ import annotations

from .controller_kinematics import (  # noqa: F401  （对外再导出）
    JointPose,
    _current_pose,
    _fruit_pos,
    _fruit_vel,
    _joint_addr,
    _site_pos,
    solve_ik,
)
from .controller_motion import (  # noqa: F401  （对外再导出）
    APPROACH_S,
    CARRY_S,
    DESCEND_S,
    FINGER_CLOSE_S,
    FINGER_OPEN_S,
    GRASP_S,
    LIFT_S,
    MAX_TORQUE,
    NEUTRAL_POSE,
    PHASE_TOTAL_S,
    RELEASE_S,
    RETRACT_S,
    GraspState,
    PlaceState,
    _animate_fingers,
    _finger_pose,
    _hold,
    _hold_steps,
    _move_to_pose,
    _set_fingers,
    _step,
    _steps,
    _write_fingers,
    grasp,
    place,
    reset_arm,
    reset_fruit,
    verify_in_bin,
)

__all__ = [
    "solve_ik", "grasp", "place", "verify_in_bin", "reset_arm", "reset_fruit",
    "JointPose", "GraspState", "PlaceState",
    "APPROACH_S", "DESCEND_S", "GRASP_S", "LIFT_S", "CARRY_S", "RELEASE_S",
    "RETRACT_S", "PHASE_TOTAL_S", "MAX_TORQUE", "NEUTRAL_POSE",
]
