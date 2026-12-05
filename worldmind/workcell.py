"""Mixed manipulation using the WorldMind arm and ChromaPick bin rules."""
import argparse
from functools import lru_cache
from io import BytesIO
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from .chroma.classifier import FruitAttrs, classify
from .chroma.scene_model import FRUIT_SPECS
from .chroma.sorting_geometry import in_bin
from .multi import DEFAULT_MODEL, execute_skill
from .multiscene import MultiEnv, MultiObserver, nodes_from, scene_xml
from .run import save_json
from .scene import CLEAR_Z, guard
from .spec import at_goal, encode_action


FRUITS = {
    "fruit_apple": ("apple", (-.21, .0), ".88 .06 .09 1"),
    "fruit_plum": ("plum", (-.29, .15), ".53 .15 .75 1"),
}
BINS = {"apple": (.25, .09), "plum": (.25, .205)}
BIN_HALF = (.046, .048)
CHECKPOINT = Path(__file__).resolve().parents[1] / DEFAULT_MODEL
PLAN = (("push", "orange"), ("stack", "green"), *(("sort", name) for name in FRUITS))


def _workcell_xml():
    root = ET.fromstring(scene_xml())
    root.set("model", "worldmind_workcell")
    world = root.find("worldbody")
    hand = world.find(".//body[@name='hand']")
    constraints = ET.SubElement(root, "equality")
    for name, (kind, (x, y), color) in FRUITS.items():
        spec = FRUIT_SPECS[kind]
        fruit = ET.SubElement(world, "body", name=name, pos=f"{x} {y} {spec['half_z'] + .001}")
        ET.SubElement(fruit, "freejoint", name=f"{name}_free")
        ET.SubElement(fruit, "geom", name=f"{name}_geom", type=spec["shape"],
                      size=" ".join(map(str, spec["size"])), mass=".08", rgba=color)
        for body, anchor in ((hand, f"{name}_grasp"), (fruit, f"{name}_center")):
            ET.SubElement(body, "site", name=anchor, size=".001", rgba="0 0 0 0")
        ET.SubElement(constraints, "weld", name=f"{name}_weld", active="false",
                      site1=f"{name}_grasp", site2=f"{name}_center", solref=".02 1")
    hx, hy = BIN_HALF
    for kind, (x, y) in BINS.items():
        color = FRUITS[f"fruit_{kind}"][2]
        for i, (dx, dy, sx, sy) in enumerate(
            ((-hx, 0, .003, hy), (hx, 0, .003, hy),
             (0, -hy, hx, .003), (0, hy, hx, .003))
        ):
            ET.SubElement(world, "geom", name=f"{kind}_bin_wall_{i}", type="box",
                          pos=f"{x+dx} {y+dy} .012", size=f"{sx} {sy} .012", rgba=color)
    return ET.tostring(root, encoding="unicode")


class WorkcellEnv(MultiEnv):
    def __init__(self):
        super().__init__("nominal", xml=_workcell_xml(), extra_objects=FRUITS)
        self.bin_walls = {self.model.geom(f"{kind}_bin_wall_{i}").id
                          for kind in BINS for i in range(4)}

    def contacts(self):
        bilateral, unsafe = super().contacts()
        for contact in self.data.contact:
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & self.hand_geoms and pair & self.bin_walls:
                self.extra_contacts.add("fruit_bin")
        return bilateral, unsafe

    def velocity(self, name):
        adr = self.ids[name][3]
        return self.data.qvel[adr:adr + 3].copy()

    def hold_fruit(self, name):
        """Attach a fruit at its measured grasp pose using a MuJoCo constraint."""
        if not self.contacts()[0]:
            raise PlacementStopped("lost_grasp")
        self.mj.mj_kinematics(self.model, self.data)
        hand = self.data.body("hand")
        fruit = self.data.body(name)
        site = self.model.site(f"{name}_grasp")
        site.pos[:] = hand.xmat.reshape((3, 3)).T @ (fruit.xpos - hand.xpos)
        inverse = np.empty(4)
        self.mj.mju_negQuat(inverse, hand.xquat)
        self.mj.mju_mulQuat(site.quat, inverse, fruit.xquat)
        weld = self.model.eq(f"{name}_weld").id
        self.data.eq_active[weld] = True
        return weld


class WorkcellObserver(MultiObserver):
    def observe_all(self):
        positions = super().observe_all()
        # ChromaPick uses known simulator objects for the rule-based fruit task.
        positions.update((name, self.env.position(name)) for name in FRUITS)
        return positions

    def jpeg(self):
        from PIL import Image

        env = self.env
        env.mj.mj_kinematics(env.model, env.data)
        self.renderer.update_scene(env.data, camera=self.camera_ids[0])
        self.renderer.disable_depth_rendering()
        image = Image.fromarray(self.renderer.render())
        with BytesIO() as stream:
            image.save(stream, format="JPEG", quality=88)
            return stream.getvalue()


@lru_cache(maxsize=1)
def _model():
    import torch

    from .model import load_model

    torch.set_num_threads(1)
    return load_model(CHECKPOINT)


class PlacementStopped(RuntimeError):
    pass


class Workcell:
    def __init__(self, seed, check_active):
        self.env = WorkcellEnv()
        self.env.reset(seed)
        self.camera = WorkcellObserver(self.env)
        self.seed = seed
        self.check_active = check_active
        self.fusion = None

    def _skill(self, task, name, index):
        learned = name not in FRUITS
        return execute_skill(
            self.env, self.camera, task, name, seed=self.seed + index, max_steps=self.env.max_steps,
            policy="guarded-mpc" if learned else "guarded-scripted",
            model=_model() if learned else None, clear_after_push=task == "push",
            check_active=self.check_active, fusion=self.fusion if learned else None,
        )

    def _advance(self, position, grip, phase, trace):
        if self.check_active is not None:
            self.check_active()
        env = self.env
        positions = {name: env.position(name) for name in env.ids}
        nodes = nodes_from(positions, env)
        action = encode_action([*position, grip])
        action, mode, hits = guard(env.observe(), action, nodes, env.target)
        if action is None:
            raise PlacementStopped(mode)
        before = {"hand": env.data.qpos[:3].tolist(), **{n: env.position(n).tolist() for n in env.ids}}
        env.extra_contacts.clear()
        unsafe = env._advance(action)
        drift = max(float(np.linalg.norm(env.position(name) - start))
                    for name, start in env.other_start.items())
        info = {"unsafe": bool(unsafe), "extra_contacts": sorted(env.extra_contacts),
                "non_target_drift_m": drift}
        trace.append({"phase": phase, "action": action.tolist(), "guard": mode,
                      "blockers": hits, "time_s": float(env.data.time), "info": info,
                      "physical_before": before, "physical_after": {"hand": env.data.qpos[:3].tolist(), **{n: env.position(n).tolist() for n in env.ids}},
                      "observation_source": "simulator_state"})
        if unsafe or env.extra_contacts or drift > .025:
            raise PlacementStopped("physical_constraint")
        if grip and np.linalg.norm(env.position(env.target) - env.data.qpos[:3]) > .062:
            raise PlacementStopped("lost_grasp")

    def _move(self, destination, grip, phase, trace):
        for _ in range(36):
            env = self.env
            delta = np.asarray(destination) - env.data.qpos[:3]
            distance = np.linalg.norm(delta)
            if distance < .005 and np.linalg.norm(env.data.qvel[:3]) < .055:
                return
            target = env.data.qpos[:3] + delta * min(1., .045 / max(distance, 1e-9))
            self._advance(target, grip, phase, trace)
        raise PlacementStopped("placement_timeout")

    def _stacked(self):
        env = self.env
        gap = env.position("green") - env.position("orange")
        return bool(np.linalg.norm(gap[:2]) < .020 and abs(gap[2] - .05) < .006
                    and np.linalg.norm(env.velocity("green")) < .05)

    def _in_bin(self, name, label):
        return in_bin(self.env.position(name), self.env.velocity(name), BINS[label], BIN_HALF, (.020, .06))

    def _place(self, task, name, trace, label=None):
        env = self.env
        grip = .039
        weld = env.hold_fruit(name) if task == "sort" else None
        if task == "stack":
            support = env.position("orange")
            xy = support[:2]
            release_z = support[2] + .075
            env.placement_support = "orange"
        else:
            xy = BINS[label]
            release_z = .095
        try:
            self._move([*env.data.qpos[:2], CLEAR_Z], grip, "lift", trace)
            self._move([*xy, CLEAR_Z], grip, "transfer", trace)
            self._move([*xy, release_z], grip, "lower", trace)
            if weld is not None:
                env.data.eq_active[weld] = False
            for _ in range(5):
                self._advance([*xy, release_z], 0., "release", trace)
            self._move([*xy, CLEAR_Z], 0., "retreat", trace)
            if not (self._stacked() if task == "stack" else self._in_bin(name, label)):
                raise PlacementStopped("placement_missed")
        finally:
            env.placement_support = None
            if weld is not None:
                env.data.eq_active[weld] = False

    def perform(self, task, name, index):
        start = float(self.env.data.time)
        skill = self._skill("push" if task == "push" else "grasp", name, index)
        skill.update(task=task, start_time_s=start)
        if skill["success"] and task != "push":
            try:
                label = None
                if task == "sort":
                    spec = FRUIT_SPECS[FRUITS[name][0]]
                    label = classify(FruitAttrs(spec["color"], spec["shape"], name)).data
                    if label not in BINS:
                        raise PlacementStopped("unknown_fruit_bin")
                    skill["bin"] = label
                self._place(task, name, skill["trace"], label)
            except PlacementStopped as exc:
                skill.update(success=False, stop_reason=str(exc))
        skill.update(steps=len(skill["trace"]), end_time_s=float(self.env.data.time))
        return skill


def run_workcell(seed=42, *, on_stage=None, check_active=None):
    workcell = Workcell(seed, check_active)
    try:
        skills = []
        if on_stage is not None:
            on_stage(None, workcell.camera.jpeg())
        for index, (task, name) in enumerate(PLAN):
            skill = workcell.perform(task, name, index)
            skills.append(skill)
            if on_stage is not None:
                on_stage(skill, workcell.camera.jpeg())
            if not skill["success"]:
                break
        env = workcell.env
        trace = [row for skill in skills for row in skill["trace"]]
        goals = {"pushed": at_goal(env.position("orange"), env.goals["orange"]),
                 "stacked": workcell._stacked(),
                 "sorted": all(workcell._in_bin(name, kind) for name, (kind, _, _) in FRUITS.items())}
        return {
            "seed": seed, "scene": "worldmind_workcell",
            "success": len(skills) == len(PLAN) and all(s["success"] for s in skills) and all(goals.values()),
            "goals": goals, "skills": skills, "sim_time_s": float(env.data.time),
            "positions_m": {name: env.position(name).tolist() for name in env.ids},
            "unsafe_steps": sum(bool(row["info"]["unsafe"]) for row in trace),
            "extra_contact_steps": sum(bool(row["info"]["extra_contacts"]) for row in trace),
        }
    finally:
        workcell.camera.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")
    report = run_workcell(args.seed)
    save_json(args.out, report)
    print(json.dumps({key: report[key] for key in ("success", "goals", "unsafe_steps", "extra_contact_steps")}))
    return 0 if report["success"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
