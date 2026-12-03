from __future__ import annotations

from io import BytesIO
from typing import TYPE_CHECKING

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from .catalog import Color, Point

if TYPE_CHECKING:
    from .simulation import Arm, Body, Scene


WIDTH, HEIGHT = 960, 600
_SIZES = {
    "cube": (0.114, 0.114, 0.110),
    "basket": (0.23, 0.22, 0.13),
    "shoebox": (0.27, 0.20, 0.12),
    "shoe": (0.074, 0.142, 0.09),
    "stapler": (0.11, 0.22, 0.12),
}


def _project(point: Point) -> tuple[float, float]:
    x, y, z = point
    return 480 + (x - 0.5) * 570 + (y - 0.5) * 150, 351 + (y - 0.5) * 242 - (x - 0.5) * 90 - z * 304


def _blend(first: Color, second: Color, amount: float) -> Color:
    return (
        int(first[0] + (second[0] - first[0]) * amount),
        int(first[1] + (second[1] - first[1]) * amount),
        int(first[2] + (second[2] - first[2]) * amount),
    )


def _rectangle(x: float, y: float, z: float, width: float, depth: float) -> list[tuple[float, float]]:
    return [
        _project((x - width / 2, y - depth / 2, z)),
        _project((x + width / 2, y - depth / 2, z)),
        _project((x + width / 2, y + depth / 2, z)),
        _project((x - width / 2, y + depth / 2, z)),
    ]


def _cuboid(draw: ImageDraw.ImageDraw, center: Point, size: Point, color: Color) -> None:
    x, y, z = center
    width, depth, height = size
    bottom = _rectangle(x, y, z - height / 2, width, depth)
    top = _rectangle(x, y, z + height / 2, width, depth)
    edge = _blend(color, (229, 244, 252), 0.27)
    draw.polygon((top[0], top[3], bottom[3], bottom[0]), fill=_blend(color, (7, 18, 31), 0.51), outline=edge)
    draw.polygon((top[3], top[2], bottom[2], bottom[3]), fill=_blend(color, (7, 18, 31), 0.26), outline=edge)
    draw.polygon(top, fill=_blend(color, (232, 244, 252), 0.18), outline=edge)


def _table(draw: ImageDraw.ImageDraw) -> None:
    _cuboid(draw, (0.50, 0.50, -0.066), (1.18, 1.05, 0.118), (55, 72, 89))
    perimeter = _rectangle(0.50, 0.50, 0.001, 1.08, 0.96)
    draw.polygon(perimeter, fill=(47, 65, 83), outline=(88, 114, 131), width=1)
    for index in range(1, 10):
        coordinate = index / 10
        grid_color = (62, 83, 102) if index != 5 else (78, 100, 117)
        draw.line((_project((coordinate, 0.04, 0)), _project((coordinate, 0.96, 0))), fill=grid_color, width=1)
        draw.line((_project((0.01, coordinate, 0)), _project((0.99, coordinate, 0))), fill=grid_color, width=1)
    for x in (0.015, 0.985):
        for y in (0.04, 0.96):
            px, py = _project((x, y, 0.003))
            draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill=(140, 159, 170))


def _draw_body(draw: ImageDraw.ImageDraw, body: Body, *, pressed: bool) -> None:
    x, y, z = body.position
    shape, color = body.item.shape, body.item.color
    width, depth, height = _SIZES[shape]
    if shape in {"basket", "shoebox"}:
        _cuboid(draw, (x, y, 0.022), (width, depth, 0.036), _blend(color, (8, 21, 32), 0.30))
        rim = _rectangle(x, y, z + 0.037, width, depth)
        draw.line((*rim, rim[0]), fill=_blend(color, (235, 250, 255), 0.35), width=3)
        for px, py in rim:
            draw.line(((px, py), (px, py + 21)), fill=color, width=2)
    elif shape == "stapler":
        _cuboid(draw, (x, y, 0.022), (width * 1.12, depth, 0.033), (121, 135, 150))
        _cuboid(draw, (x, y - 0.01, 0.055 if pressed else 0.092), (width, depth * 0.92, 0.052), color)
    elif shape == "shoe":
        _cuboid(draw, (x, y, z - 0.018), (width, depth, 0.04), _blend(color, (22, 31, 46), 0.30))
        _cuboid(draw, (x, y - 0.021, z + 0.016), (width * 0.84, depth * 0.62, 0.052), color)
    else:
        _cuboid(draw, body.position, (width, depth, height), color)


def _draw_arm(draw: ImageDraw.ImageDraw, arm: Arm, *, left: bool) -> None:
    anchor = 0.075 if left else 0.925
    base = _project((anchor, 0.18, 0.04))
    shoulder = _project((anchor, 0.18, 0.42))
    wrist = _project(arm.position)
    elbow = _project(((anchor + arm.position[0]) / 2, 0.19, max(0.52, arm.position[2] + 0.14)))
    tip = (wrist[0], wrist[1] - 12)
    shell = (153, 172, 184) if left else (197, 210, 218)
    draw.ellipse((base[0] - 35, base[1] - 15, base[0] + 35, base[1] + 15), fill=(19, 30, 42), outline=(91, 113, 131), width=2)
    for start, end in ((base, shoulder), (shoulder, elbow), (elbow, tip)):
        outline = ((start[0] + 3, start[1] + 3), (end[0] + 3, end[1] + 3))
        draw.line(outline, fill=(12, 24, 36), width=26)
        draw.line((start, end), fill=shell, width=19)
        draw.line(((start[0] - 3, start[1] - 3), (end[0] - 3, end[1] - 3)), fill=(221, 231, 234), width=3)
    for px, py in (shoulder, elbow):
        draw.ellipse((px - 11, py - 11, px + 11, py + 11), fill=(49, 67, 84), outline=(146, 170, 182), width=2)
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=(95, 196, 181))
    gap = 6 if arm.closed else 13
    jaw = (164, 217, 200) if arm.closed else (216, 226, 232)
    draw.line(((wrist[0] - gap, tip[1]), (wrist[0] + gap, tip[1])), fill=shell, width=6)
    for dx in (-gap, gap):
        draw.line(((wrist[0] + dx, tip[1]), (wrist[0] + dx, wrist[1] + 4)), fill=jaw, width=4)


def render_camera(scene: Scene, *, prediction: bool = False) -> bytes:
    gradient = Image.linear_gradient("L").resize((WIDTH, HEIGHT))
    image = ImageOps.colorize(
        gradient,
        black=(35, 42, 61) if prediction else (31, 47, 63),
        white=(12, 19, 34) if prediction else (12, 23, 35),
    )
    draw = ImageDraw.Draw(image)
    for index in range(14):
        y = 264 + index * 22
        draw.line((0, y, WIDTH, y), fill=(40, 54, 69), width=1)
    for index in range(15):
        draw.line((WIDTH / 2 + (index - 7) * 42, 264, (index - 3) * 116, HEIGHT), fill=(38, 52, 68), width=1)

    ground_shadow = Image.new("L", image.size)
    ImageDraw.Draw(ground_shadow).ellipse((147, 337, 840, 570), fill=161)
    image.paste((7, 14, 23), mask=ground_shadow.filter(ImageFilter.GaussianBlur(25)))
    draw = ImageDraw.Draw(image)
    _table(draw)

    shadows = Image.new("L", image.size)
    shadow_draw = ImageDraw.Draw(shadows)
    for body in scene.bodies:
        px, py = _project((body.position[0], body.position[1], 0.002))
        radius = 36 if body.item.shape in {"basket", "shoebox"} else 24
        shadow_draw.ellipse((px - radius, py - 9, px + radius, py + 9), fill=104)
    image.paste((11, 21, 33), mask=shadows.filter(ImageFilter.GaussianBlur(5)))
    draw = ImageDraw.Draw(image)

    for body in sorted(scene.bodies, key=lambda item: (item.position[2], item.position[1])):
        _draw_body(draw, body, pressed=scene.pressed)
    _draw_arm(draw, scene.left, left=True)
    _draw_arm(draw, scene.right, left=False)
    for x, y, dx, dy in ((22, 22, 1, 1), (938, 22, -1, 1), (22, 578, 1, -1), (938, 578, -1, -1)):
        draw.line(((x, y + dy * 17), (x, y), (x + dx * 17, y)), fill=(95, 132, 154), width=2)

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=84)
    return buffer.getvalue()
