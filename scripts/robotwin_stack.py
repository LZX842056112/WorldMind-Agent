"""Run one RoboTwin 2.0 stack_blocks_two expert episode."""

import argparse
import importlib
import json
import os
import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

TASK = "stack_blocks_two"
PROFILE = "demo_clean"
EMBODIMENT = "aloha-agilex"


def load_stack_config(root: Path) -> dict[str, Any]:
    import yaml

    def read_yaml(path: Path) -> dict[str, Any]:
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(config, dict):
            raise ValueError(f"配置应为映射。{path}")
        return config

    profiles = root / "env_cfg" / "task_config"
    config = read_yaml(profiles / f"{PROFILE}.yml")
    if config.get("embodiment") != [EMBODIMENT]:
        raise ValueError(f"{PROFILE} 必须使用 {EMBODIMENT}。")

    registry = read_yaml(profiles / "_embodiment_config.yml")
    robot_directory = (root / registry[EMBODIMENT]["file_path"]).resolve()
    robot = read_yaml(robot_directory / "config.yml")
    for field in ("urdf_path", "srdf_path"):
        description = robot.get(field)
        if description:
            path = robot_directory / description
            if not path.is_file():
                raise FileNotFoundError(path)

    config.update(
        task_name=TASK,
        task_config=PROFILE,
        embodiment_name=EMBODIMENT,
        left_robot_file=str(robot_directory),
        right_robot_file=str(robot_directory),
        left_embodiment_config=robot,
        right_embodiment_config=deepcopy(robot),
        dual_arm_embodied=True,
        render_freq=0,
        save_data=False,
        save_freq=None,
        eval_mode=False,
        need_plan=True,
    )
    return config


def run_episode(task: Any, config: dict[str, Any], seed: int, frames: Path | None = None) -> dict[str, Any]:
    try:
        task.setup_demo(now_ep_num=0, seed=seed, **config)
        if frames is not None:
            frames.mkdir(parents=True)
            task.save_camera_rgb(str(frames / "before.png"))
        task.play_once()
        goal_met = bool(task.check_success())
        plan_success = bool(task.plan_success)
        report = {
            "task_id": TASK,
            "profile": PROFILE,
            "seed": seed,
            "plan_success": plan_success,
            "goal_met": goal_met,
            "success": plan_success and goal_met,
            "block_centers_m": {
                "red": [float(value) for value in task.block1.get_pose().p],
                "green": [float(value) for value in task.block2.get_pose().p],
            },
        }
        if frames is not None:
            task.save_camera_rgb(str(frames / "after.png"))
        return report
    finally:
        task.close_env()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--frames", type=Path, help="用新目录保存执行前后的头部相机画面。")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed 的范围为 0 到 4294967295。")

    root = args.robotwin_root.resolve()
    frames = args.frames.resolve() if args.frames is not None else None
    try:
        config = load_stack_config(root)
        task_path = root / "envs" / f"{TASK}.py"
        if not task_path.is_file():
            raise FileNotFoundError(task_path)
        sys.path.insert(0, str(root))
        os.chdir(root)
        task_module = importlib.import_module(f"envs.{TASK}")
        report = run_episode(getattr(task_module, TASK)(), config, args.seed, frames)
    except Exception as failure:
        print(f"RoboTwin {type(failure).__name__}: {failure}", file=sys.stderr)
        return 2

    print(json.dumps(report, ensure_ascii=False))
    return 0 if report["success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
