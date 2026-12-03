import math
import random
from dataclasses import dataclass, replace
from typing import Protocol

from .catalog import TASKS, Goal, Item, Point, Side
from .rendering import render_camera
from .schemas import Evaluation

ACTION_WIDTH = 14
CHUNK_SIZE = 48
Action = tuple[float, ...]
_SIDES: tuple[Side, Side] = ("left", "right")
_TOLERANCE = 0.012
_MOVE_STEP = 0.085
_CLEARANCE = 0.50


@dataclass(frozen=True)
class Arm:
    position: Point
    closed: bool = False


@dataclass(frozen=True)
class Body:
    item: Item
    position: Point
    held_by: Side | None = None


@dataclass(frozen=True)
class Scene:
    task_id: str
    left: Arm
    right: Arm
    bodies: tuple[Body, ...]
    pressed: bool = False
    handed_over: bool = False


@dataclass(frozen=True)
class Observation:
    task_id: str
    robot_state: Action
    image: bytes
    mock_scene: Scene | None = None


@dataclass(frozen=True)
class Prediction:
    actions: tuple[Action, ...]
    preview: bytes | None


class WorldModel(Protocol):
    def predict(self, observation: Observation, instruction: str) -> Prediction: ...


class SimulationEnv(Protocol):
    def reset(self, task_id: str, seed: int) -> None: ...
    def observe(self) -> Observation: ...
    def step(self, action: Action) -> None: ...
    def evaluate(self) -> Evaluation: ...
    def close(self) -> None: ...


def validate_chunk(actions: tuple[Action, ...]) -> str | None:
    if len(actions) != CHUNK_SIZE or any(len(action) != ACTION_WIDTH for action in actions):
        return "动作序列必须包含 48 步，每步 14 个数值。"

    for action in actions:
        if any(type(value) not in (int, float) or not -1.0 <= value <= 1.0 for value in action):
            return "动作包含无效数值或超出仿真边界。"
        for offset in (0, 7):
            if any(not 0.0 <= value <= 1.0 for value in action[offset:offset + 3]):
                return "机械臂位置超出工作区。"
            if action[offset + 6] not in (0.0, 1.0):
                return "夹爪状态必须为开或闭。"
    return None


def _arm(scene: Scene, side: Side) -> Arm:
    return scene.left if side == "left" else scene.right


def _body(scene: Scene, item_id: str) -> Body:
    return next(body for body in scene.bodies if body.item.id == item_id)


def _near(first: Point, second: Point) -> bool:
    return math.dist(first, second) <= _TOLERANCE


def _goal_met(scene: Scene, goal: Goal) -> bool:
    body = _body(scene, goal.item)
    if goal.kind == "press":
        return scene.pressed
    if goal.kind == "handover":
        return scene.handed_over and body.held_by == "right" and _near(body.position, goal.target)
    return body.held_by is None and _near(body.position, goal.target)


def _advance(scene: Scene, action: Action) -> Scene:
    arms = {
        "left": Arm((action[0], action[1], action[2]), bool(action[6])),
        "right": Arm((action[7], action[8], action[9]), bool(action[13])),
    }
    bodies = {body.item.id: body for body in scene.bodies}
    for item_id, body in bodies.items():
        if body.held_by is not None:
            arm = arms[body.held_by]
            bodies[item_id] = replace(body, position=arm.position, held_by=body.held_by if arm.closed else None)

    for side in _SIDES:
        arm = arms[side]
        if not arm.closed or _arm(scene, side).closed:
            continue
        nearby = [
            body for body in bodies.values()
            if body.item.movable and body.held_by is None and _near(arm.position, body.position)
        ]
        if nearby:
            body = min(nearby, key=lambda candidate: math.dist(arm.position, candidate.position))
            bodies[body.item.id] = replace(body, position=arm.position, held_by=side)

    goals = TASKS[scene.task_id].goals
    pressed = scene.pressed or any(
        goal.kind == "press" and arms[goal.arm].closed and _near(arms[goal.arm].position, goal.target)
        for goal in goals
    )
    handed_over = scene.handed_over or any(
        goal.kind == "handover"
        and _body(scene, goal.item).held_by == "left"
        and bodies[goal.item].held_by == "right"
        and _near(bodies[goal.item].position, goal.target)
        for goal in goals
    )
    return Scene(
        scene.task_id, arms["left"], arms["right"], tuple(bodies.values()),
        pressed=pressed, handed_over=handed_over,
    )


class MockEnv:
    def __init__(self) -> None:
        self.scene: Scene | None = None

    def reset(self, task_id: str, seed: int) -> None:
        rng = random.Random(seed)
        bodies = []
        for item in TASKS[task_id].items:
            x, y, z = item.position
            position = item.position
            if item.movable:
                position = (x + rng.uniform(-0.025, 0.025), y + rng.uniform(-0.025, 0.025), z)
            bodies.append(Body(item, position))
        self.scene = Scene(
            task_id,
            Arm((0.15, 0.29, 0.52)),
            Arm((0.85, 0.29, 0.52)),
            tuple(bodies),
        )
    def _current_scene(self) -> Scene:
        if self.scene is None:
            raise RuntimeError("Reset the mock environment before observing it.")
        return self.scene

    def observe(self) -> Observation:
        scene = self._current_scene()
        return Observation(scene.task_id, _encode(scene.left, scene.right), render_camera(scene), scene)

    def step(self, action: Action) -> None:
        self.scene = _advance(self._current_scene(), action)

    def evaluate(self) -> Evaluation:
        scene = self._current_scene()
        goals = TASKS[scene.task_id].goals
        completed = sum(_goal_met(scene, goal) for goal in goals)
        return Evaluation(success=completed == len(goals), goals_completed=completed, goals_total=len(goals))

    def close(self) -> None:
        self.scene = None


def _move(arm: Arm, destination: Point, *, closed: bool) -> Arm:
    x, y, z = arm.position
    dest_x, dest_y, _ = destination
    target = destination
    if math.hypot(dest_x - x, dest_y - y) > 0.00001:
        target = (x, y, _CLEARANCE) if z < _CLEARANCE else (dest_x, dest_y, z)

    distance = math.dist(arm.position, target)
    if distance <= _MOVE_STEP:
        return Arm(target, closed)
    ratio = _MOVE_STEP / distance
    return Arm(
        (
            x + (target[0] - x) * ratio,
            y + (target[1] - y) * ratio,
            z + (target[2] - z) * ratio,
        ),
        closed,
    )


def _place_or_grab(arm: Arm, body: Body, goal: Goal) -> Arm:
    if body.held_by == goal.arm:
        if arm.position == goal.target:
            return Arm(arm.position)
        return _move(arm, goal.target, closed=True)
    if arm.position == body.position:
        return Arm(arm.position, closed=True)
    return _move(arm, body.position, closed=False)


def _next_pose(scene: Scene, goal: Goal) -> tuple[Arm, Arm]:
    if goal.kind == "press":
        right = Arm(scene.right.position, closed=True) if scene.right.position == goal.target else _move(
            scene.right, goal.target, closed=False,
        )
        return scene.left, right

    body = _body(scene, goal.item)
    if goal.kind == "handover":
        if body.held_by is None:
            if scene.left.position == body.position:
                return Arm(scene.left.position, closed=True), scene.right
            return _move(scene.left, body.position, closed=False), scene.right
        if scene.left.position != goal.target:
            return _move(scene.left, goal.target, closed=True), scene.right
        if scene.right.position != goal.target:
            return scene.left, _move(scene.right, goal.target, closed=False)
        return Arm(scene.left.position), Arm(scene.right.position, closed=True)

    arm = _place_or_grab(_arm(scene, goal.arm), body, goal)
    return (arm, scene.right) if goal.arm == "left" else (scene.left, arm)


def _encode(left: Arm, right: Arm) -> Action:
    return (*left.position, 0.0, 0.0, 0.0, float(left.closed), *right.position, 0.0, 0.0, 0.0, float(right.closed))


class MockWorldModel:
    def predict(self, observation: Observation, instruction: str) -> Prediction:
        preview = observation.mock_scene
        if preview is None:
            raise ValueError("The mock model requires a mock scene.")
        actions: list[Action] = []
        goals = TASKS[observation.task_id].goals
        for _ in range(CHUNK_SIZE):
            goal = next((candidate for candidate in goals if not _goal_met(preview, candidate)), None)
            pose = (preview.left, preview.right) if goal is None else _next_pose(preview, goal)
            action = _encode(*pose)
            actions.append(action)
            preview = _advance(preview, action)
        return Prediction(tuple(actions), render_camera(preview, prediction=True))
