import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

Point = tuple[float, float, float]
Color = tuple[int, int, int]
Side = Literal["left", "right"]
WORKCELL_TASK = "unified_workcell"

RED = (216, 87, 73)
BLUE = (77, 140, 225)
GREEN = (58, 174, 143)
GOLD = (227, 165, 70)
VIOLET = (138, 121, 209)


@dataclass(frozen=True)
class Item:
    id: str
    shape: str
    color: Color
    position: Point
    movable: bool = True


@dataclass(frozen=True)
class Goal:
    item: str
    target: Point
    kind: Literal["place", "handover", "press"] = "place"
    arm: Side = "left"


@dataclass(frozen=True)
class Task:
    id: str
    label: str
    description: str
    instruction: str
    aliases: tuple[str, ...]
    items: tuple[Item, ...]
    goals: tuple[Goal, ...]


TASKS = {
    task.id: task
    for task in (
        Task(
            WORKCELL_TASK,
            "推移、堆叠和分拣",
            "推移橙色积木，将绿色积木叠在上面，再把苹果和李子分入各自的箱子。",
            "推移橙色积木，堆叠绿色积木，再分拣苹果和李子。",
            ("混合工作站", "推移、堆叠和分拣", "push stack and sort"),
            (),
            (),
        ),
        Task(
            "stack_blocks_two",
            "堆叠两个积木",
            "把红色积木放在蓝色积木上。",
            "将红色积木放到蓝色积木上。",
            (
                "请堆叠两个积木", "将两个积木堆叠起来", "堆两个积木",
                "把红色积木放到蓝色积木上", "把红色积木放在蓝色积木上",
                "stack two blocks", "stack two cubes", "put the red block on the blue block",
            ),
            (
                Item("blue", "cube", BLUE, (0.63, 0.53, 0.055), False),
                Item("red", "cube", RED, (0.29, 0.44, 0.055)),
            ),
            (Goal("red", (0.63, 0.53, 0.165)),),
        ),
        Task(
            "stack_blocks_three",
            "堆叠三个积木",
            "以蓝色积木为底，依次放上绿色和红色积木。",
            "堆叠三个积木。",
            ("请堆叠三个积木", "堆三个积木", "stack three blocks", "stack three cubes"),
            (
                Item("blue", "cube", BLUE, (0.63, 0.53, 0.055), False),
                Item("green", "cube", GREEN, (0.37, 0.68, 0.055)),
                Item("red", "cube", RED, (0.26, 0.34, 0.055)),
            ),
            (Goal("green", (0.63, 0.53, 0.165)), Goal("red", (0.63, 0.53, 0.275))),
        ),
        Task(
            "place_object_basket",
            "将物体放入篮子",
            "抓取黄色物体，然后放入篮子。",
            "将物体放入篮子。",
            ("把物体放入篮子", "把物体放进篮子", "place the object in the basket", "put the object in the basket"),
            (
                Item("basket", "basket", GREEN, (0.68, 0.54, 0.065), False),
                Item("object", "cube", GOLD, (0.29, 0.46, 0.055)),
            ),
            (Goal("object", (0.68, 0.54, 0.095)),),
        ),
        Task(
            "handover_block",
            "双臂交接积木",
            "用左臂取起积木，再交给右臂。",
            "使用双臂交接积木。",
            ("交接积木", "把积木从左手交给右手", "handover a block", "hand the block from the left arm to the right arm"),
            (Item("block", "cube", VIOLET, (0.28, 0.48, 0.055)),),
            (Goal("block", (0.50, 0.47, 0.43), "handover", "right"),),
        ),
        Task(
            "place_dual_shoes",
            "将两只鞋放入鞋盒",
            "把两只鞋分别放入鞋盒。",
            "将两只鞋放入鞋盒。",
            ("双鞋入盒", "把两只鞋放进鞋盒", "place both shoes in the shoebox", "put both shoes in the shoebox"),
            (
                Item("box", "shoebox", (132, 148, 167), (0.59, 0.59, 0.06), False),
                Item("left_shoe", "shoe", VIOLET, (0.25, 0.46, 0.045)),
                Item("right_shoe", "shoe", BLUE, (0.79, 0.33, 0.045)),
            ),
            (
                Goal("left_shoe", (0.53, 0.59, 0.065)),
                Goal("right_shoe", (0.65, 0.59, 0.065), arm="right"),
            ),
        ),
        Task(
            "press_stapler",
            "按压订书机",
            "用右臂按下订书机的上盖。",
            "按压订书机。",
            ("操作订书机", "按下订书机", "press the stapler", "press a stapler"),
            (Item("stapler", "stapler", RED, (0.58, 0.53, 0.06), False),),
            (Goal("stapler", (0.58, 0.53, 0.115), "press", "right"),),
        ),
    )
}

# A retry clause leaves the supported task and its goal unchanged.
_RETRY_CLAUSE = re.compile(
    r"(?:[。.!！,，;；]\s*|\s+)(?:如果(?:任务|执行)?失败|若(?:任务|执行)?失败|if (?:the task )?fails).*$"
)


def _instruction_key(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = _RETRY_CLAUSE.sub("", text)
    return re.sub(r"[\W_]+", "", text)


_INSTRUCTIONS = {
    _instruction_key(text): task
    for task in TASKS.values()
    for text in (task.id, task.label, task.instruction, *task.aliases)
}


def match_instruction(instruction: str) -> Task | None:
    return _INSTRUCTIONS.get(_instruction_key(instruction))
