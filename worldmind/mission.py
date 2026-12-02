"""Execute a validated skill plan with bounded recovery and SQLite experience."""

from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3
from uuid import uuid4

from . import __version__
from .agent import GRASP_LIFT_STEP_M
from .adaptive import adaptive_decision
from .env import ArmEnv
from .experience import (MIN_OBSERVATION_UPDATES, prepare_experience, recall_recovery,
                         recall_visual_recovery, record_visual_context, visual_context)
from .identify import FRICTION_GRID, MASS_GRID_KG, PhysicalIdentifier, parameters_hidden
from .language import validate_plan
from .run import run_episode
from .vision import RGBD_PROPOSAL_RADIUS, RGBD_SOURCE, STATE_SOURCE, uses_rgbd


def attempt_status(result):
    if result["success"]:
        return "success"
    if result.get("vision_lost"):
        return "vision_lost"
    if result.get("reflection") is not None:
        return "prediction_error"
    if result["failure"]:
        return "object_out_of_bounds"
    return "timeout"


def run_mission(steps, *, memory_path, domain="nominal", seed=42, policy="scripted",
                model=None, model_id=None, max_steps=100, prediction_error_limit=.04,
                recover=True, horizon=5, candidates=48, iterations=3, view=False, vision=False,
                parameter_mode='known'):
    steps = validate_plan(steps)
    if policy not in ("scripted", "mpc", "auto", "adaptive"):
        raise ValueError("Policy must be scripted, mpc, auto, or adaptive.")
    if policy in ("mpc", "adaptive") and model is None:
        raise ValueError("MPC requires a trained version-3 world-model checkpoint.")
    if not math.isfinite(prediction_error_limit) or prediction_error_limit <= 0:
        raise ValueError("Prediction error limit must be finite and positive.")

    if policy == "adaptive" and (parameter_mode != "online" or not model_id):
        raise ValueError("Adaptive policy requires online parameters and a checkpoint ID.")
    hidden = parameters_hidden(parameter_mode)
    vision = uses_rgbd(model, vision or hidden)
    env = ArmEnv(steps[0], domain, max_steps)
    env.reset(seed)
    identifier = PhysicalIdentifier(env.substeps) if parameter_mode == 'online' else None
    path = Path(memory_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    run_id = uuid4().hex
    skills = []
    with closing(sqlite3.connect(path, timeout=10)) as db:
        db.row_factory = sqlite3.Row
        prepare_experience(db)

        for position, task in enumerate(steps):
            context = None
            if skills:
                last_observation = result['trace'][-1]['ns']
                env.begin_grasp(last_observation[10:12] if vision else None)
                if (identifier is not None and identifier.updates >= MIN_OBSERVATION_UPDATES
                        and model is not None and model_id and policy != 'scripted'):
                    context = visual_context(last_observation, env.goal, identifier)

            parameters = [position, max_steps, prediction_error_limit, horizon, candidates, iterations]
            if vision:
                parameters.extend((RGBD_SOURCE, RGBD_PROPOSAL_RADIUS))
            if hidden:
                parameters.append(parameter_mode)
            if identifier is not None:
                parameters.extend((MASS_GRID_KG, FRICTION_GRID))
            if task == "grasp":
                parameters.append(GRASP_LIFT_STEP_M)
            settings = json.dumps(parameters)
            memory_match = None
            if policy == 'auto' and model is not None and model_id:
                if context is not None:
                    memory_match = recall_visual_recovery(db, task, model_id, settings, context)
                elif not hidden:
                    memory_match = recall_recovery(db, env, seed, model_id, settings)
            initial = "mpc" if policy != "scripted" and model is not None and memory_match is None else "scripted"
            skill = {"task": task, "memory_match": memory_match, "attempts": []}
            if policy == "adaptive":
                decision = adaptive_decision(db, task, model_id, settings, context,
                                             domain=domain, seed=seed)
                initial = decision["policy"]
                skill["policy_decision"] = decision
            skills.append(skill)
            # If adaptive selection starts with scripted, a failed attempt may
            # roll back and try MPC. Legacy auto retains its original behavior.
            snapshot = env.snapshot() if recover and (initial == "mpc" or policy == "adaptive") else None
            belief = identifier.checkpoint() if identifier is not None and snapshot is not None else None
            policies = (initial, "scripted" if initial == "mpc" else "mpc") if snapshot is not None else (initial,)

            for number, selected in enumerate(policies, 1):
                if number == 2:
                    skill["replan"] = {
                        "reason": skill["attempts"][-1]["status"],
                        "from_policy": initial,
                        "to_policy": selected,
                        "resume": "skill_start",
                    }
                    env.restore(snapshot)
                    if belief is not None:
                        identifier.restore(belief)

                result = run_episode(
                    env, seed, selected, model if selected == "mpc" else None,
                    horizon, candidates, iterations, view,
                    prediction_error_limit if selected == "mpc" else None, vision=vision,
                    parameter_mode=parameter_mode, identifier=identifier,
                )
                result["status"] = attempt_status(result)
                skill["attempts"].append(result)

                reflection = result.get("reflection")
                estimate = result.get("parameter_estimate")
                mass, friction = ((estimate["mass_kg"], estimate["friction"])
                                  if estimate is not None else (env.mass, env.friction))
                with db:
                    db.execute(
                        """INSERT INTO attempts (
                            run_id, task, attempt, domain, seed, model_id, settings, policy, status,
                            steps, mass, friction, prediction_error_m
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (run_id, task, number, domain, seed, model_id, settings, selected, result["status"],
                         result["steps"], mass, friction,
                         reflection["error_m"] if reflection is not None else result["cube_prediction_error"]),
                    )
                    if number == 1 and context is not None and selected == 'mpc':
                        record_visual_context(db, run_id, task, context)
                if result["success"]:
                    break

            if not result["success"]:
                break

    return {
        "run_id": run_id, "plan": list(steps), "domain": domain, "seed": seed,
        "observation": RGBD_SOURCE if vision else STATE_SOURCE,
        "parameter_mode": parameter_mode, "version": __version__,
        "execution": {"max_steps": max_steps, "horizon": horizon, "candidates": candidates,
                      "iterations": iterations, "prediction_error_limit": prediction_error_limit,
                      "recover": recover},
        "requested_policy": policy, "model_id": model_id, "skills": skills,
        "success": len(skills) == len(steps) and result["success"],
    }
