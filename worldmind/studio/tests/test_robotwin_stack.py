from types import SimpleNamespace

import pytest


class StackTask:
    def __init__(self, plan_success: bool, goal_met: bool) -> None:
        self.plan_success = plan_success
        self.goal_met = goal_met
        self.calls: list[str] = []
        self.block1 = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0.0, -0.13, 0.765]))
        self.block2 = SimpleNamespace(get_pose=lambda: SimpleNamespace(p=[0.0, -0.13, 0.815]))

    def setup_demo(self, *, seed: int, now_ep_num: int, **config) -> None:
        assert seed == 42
        assert now_ep_num == 0
        assert config["task_name"] == "stack_blocks_two"
        self.calls.append("setup")

    def play_once(self) -> None:
        self.calls.append("execute")

    def check_success(self) -> bool:
        self.calls.append("check")
        return self.goal_met

    def close_env(self) -> None:
        self.calls.append("close")


@pytest.mark.parametrize(
    ("plan_success", "goal_met", "expected"),
    [(True, True, True), (True, False, False), (False, True, False)],
)
def test_baseline_requires_the_official_goal_and_a_successful_plan(plan_success, goal_met, expected):
    from scripts.robotwin_stack import run_episode

    task = StackTask(plan_success, goal_met)
    report = run_episode(task, {"task_name": "stack_blocks_two"}, 42)

    assert report["success"] is expected
    assert report["goal_met"] is goal_met
    assert report["block_centers_m"]["green"][2] == pytest.approx(0.815)
    assert task.calls == ["setup", "execute", "check", "close"]


def test_stack_profile_requires_the_robot_description(tmp_path):
    from scripts.robotwin_stack import load_stack_config

    profiles = tmp_path / "env_cfg" / "task_config"
    profiles.mkdir(parents=True)
    (profiles / "demo_clean.yml").write_text("embodiment: [aloha-agilex]\n", encoding="utf-8")
    (profiles / "_embodiment_config.yml").write_text(
        "aloha-agilex:\n  file_path: assets/embodiments/aloha-agilex\n",
        encoding="utf-8",
    )
    robot = tmp_path / "assets" / "embodiments" / "aloha-agilex"
    robot.mkdir(parents=True)
    (robot / "config.yml").write_text("urdf_path: urdf/aloha.urdf\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match=r"aloha\.urdf"):
        load_stack_config(tmp_path)
