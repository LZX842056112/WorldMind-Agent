"""Compare online missions with and without access to prior recoveries."""

from contextlib import closing
from collections import Counter
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory

from . import __version__
from .mission import run_mission
from .vision import RGBD_SOURCE, uses_rgbd


DOMAINS = ("random", "ood")
PLAN = ("push", "grasp")


def mission_row(report):
    skills = []
    for skill in report["skills"]:
        attempts = [
            {key: attempt[key] for key in ("policy", "status", "steps", "unsafe_steps")}
            for attempt in skill["attempts"]
        ]
        row = {"task": skill["task"], "attempts": attempts, "memory_match": skill["memory_match"]}
        if "policy_decision" in skill:
            row["policy_decision"] = skill["policy_decision"]
        skills.append(row)
    return {"run_id": report["run_id"], "success": report["success"], "skills": skills}


def aggregate(missions):
    attempts = [attempt for mission in missions for skill in mission["skills"] for attempt in skill["attempts"]]
    return {
        "successes": sum(mission["success"] for mission in missions),
        "attempts": len(attempts),
        "failed_attempts": sum(attempt["status"] != "success" for attempt in attempts),
        "steps": sum(attempt["steps"] for attempt in attempts),
        "unsafe_steps": sum(attempt["unsafe_steps"] for attempt in attempts),
    }


def evaluate_memory(model, model_id, *, reference_seeds, test_seeds, max_steps=60,
                    prediction_error_limit=.04, horizon=3, candidates=24, iterations=2, compare_adaptive=False):
    reference_seeds, test_seeds = tuple(reference_seeds), tuple(test_seeds)
    if not reference_seeds or not test_seeds or min(reference_seeds) < 0 or min(test_seeds) < 0:
        raise ValueError("Provide non-empty sets of non-negative reference and test seeds.")
    if len(set(reference_seeds)) != len(reference_seeds) or len(set(test_seeds)) != len(test_seeds):
        raise ValueError("Seeds must be unique within each set.")
    if set(reference_seeds).intersection(test_seeds):
        raise ValueError("Reference and test seeds must not overlap.")
    uses_rgbd(model, requested=True)
    execution = {"max_steps": max_steps, "prediction_error_limit": prediction_error_limit,
                 "horizon": horizon, "candidates": candidates, "iterations": iterations}
    settings = dict(execution, model=model, model_id=model_id, parameter_mode="online")
    reference_runs, trials, summary = [], [], []

    with TemporaryDirectory() as tmp:
        reference, baseline, evaluation = (Path(tmp) / name for name in ("reference.db", "mpc.db", "auto.db"))
        for domain in DOMAINS:
            for seed in reference_seeds:
                report = run_mission(PLAN, memory_path=reference, domain=domain, seed=seed, policy="mpc", **settings)
                reference_runs.append(dict(mission_row(report), domain=domain, seed=seed))

        with closing(sqlite3.connect(reference)) as source:
            for domain in DOMAINS:
                pairs = []
                for seed in test_seeds:
                    without = run_mission(PLAN, memory_path=baseline, domain=domain, seed=seed, policy="mpc",
                                          **settings)
                    # Restore the same prior history before each auto trial.
                    with closing(sqlite3.connect(evaluation)) as target:
                        source.backup(target)
                    with_memory = run_mission(PLAN, memory_path=evaluation, domain=domain, seed=seed,
                                              policy="auto", **settings)
                    pair = {"domain": domain, "seed": seed, "mpc": mission_row(without),
                            "auto": mission_row(with_memory)}
                    if compare_adaptive:
                        # Both retrieval policies start with exactly the same frozen reference data.
                        for policy in ("adaptive", "scripted"):
                            with closing(sqlite3.connect(evaluation)) as target:
                                source.backup(target)
                            report = run_mission(PLAN, memory_path=evaluation, domain=domain, seed=seed,
                                                 policy=policy, **settings)
                            pair[policy] = mission_row(report)
                    pairs.append(pair)
                trials.extend(pairs)
                summary.append({
                    "domain": domain,
                    "cases": len(pairs),
                    "mpc": aggregate([pair["mpc"] for pair in pairs]),
                    "auto": aggregate([pair["auto"] for pair in pairs]),
                    "memory_hits": sum(any(skill["memory_match"] for skill in pair["auto"]["skills"])
                                       for pair in pairs),
                    "success_gains": sum(pair["auto"]["success"] and not pair["mpc"]["success"] for pair in pairs),
                    "success_losses": sum(pair["mpc"]["success"] and not pair["auto"]["success"] for pair in pairs),
                })
                if compare_adaptive:
                    row = summary[-1]
                    for policy in ("adaptive", "scripted"):
                        row[policy] = aggregate([pair[policy] for pair in pairs])
                        row[policy]["success_gains_vs_mpc"] = sum(pair[policy]["success"] and not pair["mpc"]["success"] for pair in pairs)
                        row[policy]["success_losses_vs_mpc"] = sum(pair["mpc"]["success"] and not pair[policy]["success"] for pair in pairs)
                    decisions = [skill["policy_decision"] for pair in pairs for skill in pair["adaptive"]["skills"]]
                    row["adaptive_decision_reasons"] = dict(Counter(d["reason"] for d in decisions))
                    row["adaptive_scripted_selections"] = sum(d["policy"] == "scripted" for d in decisions)

    return {
        "version": __version__, "model_id": model_id, "plan": list(PLAN), "observation": RGBD_SOURCE,
        "parameter_mode": "online", "execution": execution,
        "reference_seeds": reference_seeds, "test_seeds": test_seeds,
        "compare_adaptive": compare_adaptive,
        "reference": reference_runs, "trials": trials, "summary": summary,
    }
