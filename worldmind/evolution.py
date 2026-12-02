"""Train a separate checkpoint from difficult RGB-D missions and verify it on fresh scenes."""

from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp

import numpy as np

from . import __version__
from .data import load, windows
from .evaluation import DOMAINS, PLAN, aggregate, mission_row
from .mission import run_mission
from .model import load_model, train
from .run import save_json
from .vision import RGBD_SOURCE


COLUMNS = ("s", "a", "ns", "unsafe", "episode", "step")


def difficult_mission(report, error_limit):
    for skill in report["skills"]:
        for attempt in skill["attempts"]:
            if attempt["policy"] == "mpc":
                if attempt["status"] != "success":
                    return True
                if any((step.get("cube_prediction_error") or 0.) >= error_limit for step in attempt["trace"]):
                    return True
    return False


def observed_data(episodes):
    rows = {name: [] for name in COLUMNS}
    for episode, report in episodes:
        for skill in report["skills"]:
            for attempt in skill["attempts"]:
                for index, step in enumerate(attempt["trace"]):
                    info = step["info"]
                    if info.get("vision_lost"):
                        continue
                    values = (step["s"], step["a"], step["ns"], info["unsafe"], episode, index)
                    for name, value in zip(COLUMNS, values):
                        rows[name].append(value)
    result = {name: np.asarray(values) for name, values in rows.items()}
    result["observation"] = np.asarray(RGBD_SOURCE)
    return result


def rollout_rmse(model, data, indices):
    predicted = data["s"][indices[:, 0]]
    errors = []
    for steps in indices.T:
        predicted, _, _ = model.predict(predicted, data["a"][steps])
        residual = predicted[:, 10:13] - data["ns"][steps, 10:13]
        errors.append(float(np.sqrt(np.mean(np.sum(residual ** 2, axis=1)))))
    return errors


def selection_reason(incumbent_rmse, candidate_rmse, comparison):
    if not all(math.isfinite(value) for value in (*incumbent_rmse, *candidate_rmse)):
        return "nonfinite_rollout"
    if candidate_rmse[-1] >= incumbent_rmse[-1]:
        return "rollout_rmse_did_not_improve"
    for domain in comparison:
        baseline, candidate = domain["incumbent"], domain["candidate"]
        if candidate["successes"] < baseline["successes"] or candidate["unsafe_steps"] > baseline["unsafe_steps"]:
            return "control_regression"
    return "promoted"


def load_replay(data_path, metrics_path):
    data = load(data_path)
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    split_ids = metrics.get("split_episodes", [])
    if len(split_ids) != 3 or any(not split for split in split_ids):
        raise ValueError("Replay metrics must record the original training, validation, and test episodes.")
    flattened = [episode for split in split_ids for episode in split]
    if len(flattened) != len(set(flattened)) or set(flattened) != set(data["episode"]):
        raise ValueError("Replay splits must be disjoint and cover the replay dataset.")
    if str(data.get("observation")) != RGBD_SOURCE:
        raise ValueError("Replay training requires RGB-D observations.")
    return data, tuple(np.asarray(split, dtype=np.int64) for split in split_ids)


def evaluate_candidate(run, incumbent, incumbent_id, candidate, candidate_id, seeds, horizon):
    baseline_reports = []
    pairs = []
    for domain in DOMAINS:
        for seed in seeds:
            before = run(incumbent, incumbent_id, domain, seed)
            after = run(candidate, candidate_id, domain, seed)
            baseline_reports.append(before)
            pairs.append({"domain": domain, "seed": seed, "incumbent": mission_row(before),
                          "candidate": mission_row(after)})
    observed = observed_data(enumerate(baseline_reports))
    indices = windows(observed, range(len(baseline_reports)), horizon)
    original = rollout_rmse(incumbent, observed, indices)
    revised = rollout_rmse(candidate, observed, indices)
    summary = [{
        "domain": domain,
        **{name: aggregate([pair[name] for pair in pairs if pair["domain"] == domain])
           for name in ("incumbent", "candidate")},
    } for domain in DOMAINS]
    return {
        "windows": len(indices), "pairs": pairs, "summary": summary,
        "cube_position_rmse_m": {
            "incumbent": [x if math.isfinite(x) else None for x in original],
            "candidate": [x if math.isfinite(x) else None for x in revised],
        },
        "reason": selection_reason(original, revised, summary),
    }


def evolve(model_path, replay_path, replay_metrics, out_dir, *, collect_seeds, validation_seeds,
           hard_error_limit=.025, epochs=5, rollout=4, learning_rate=.0005, training_seed=42):
    collect_seeds, validation_seeds = tuple(collect_seeds), tuple(validation_seeds)
    for seeds in (collect_seeds, validation_seeds):
        if not seeds or min(seeds) < 0 or len(set(seeds)) != len(seeds):
            raise ValueError("Use distinct non-negative seeds for each non-empty scene set.")
    if set(collect_seeds).intersection(validation_seeds):
        raise ValueError("Collection and validation seeds must not overlap.")
    if min(epochs, rollout) < 1 or training_seed < 0:
        raise ValueError("Epochs and rollout length must be positive. Use a non-negative training seed.")
    if not math.isfinite(hard_error_limit) or hard_error_limit <= 0:
        raise ValueError("The hard-sample error threshold must be finite and positive.")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive.")

    model_path = Path(model_path).resolve()
    replay_path, replay_metrics = Path(replay_path).resolve(), Path(replay_metrics).resolve()
    checkpoint = model_path.read_bytes()
    incumbent = load_model(BytesIO(checkpoint))
    if hasattr(incumbent, "predict_context"):
        raise ValueError("Legacy evolution only supports version-3 checkpoints.")
    if incumbent.observation != RGBD_SOURCE:
        raise ValueError("Evolution requires an RGB-D checkpoint.")
    incumbent_id = sha256(checkpoint).hexdigest()
    replay, splits = load_replay(replay_path, replay_metrics)
    first_id = int(replay["episode"].max()) + 1

    output_root = Path(out_dir).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(mkdtemp(prefix="cycle-", dir=output_root))
    incumbent_record = {"path": str(model_path), "sha256": incumbent_id}
    execution = {"max_steps": 60, "horizon": 3, "candidates": 24, "iterations": 2,
                 "prediction_error_limit": .04, "parameter_mode": "online"}
    report = {
        "version": __version__, "incumbent": incumbent_record, "selected": incumbent_record,
        "candidate": None, "promoted": False, "reason": "no_hard_scenes",
        "collection_seeds": collect_seeds, "validation_seeds": validation_seeds,
        "replay": {"data": str(replay_path), "metrics": str(replay_metrics),
                   "training_episodes": splits[0].tolist()},
        "training_settings": {"epochs": epochs, "rollout": rollout, "learning_rate": learning_rate,
                              "seed": training_seed, "hard_error_limit_m": hard_error_limit},
        "execution": execution, "collection": [], "validation": None,
    }
    with TemporaryDirectory() as temporary:
        memory_path = Path(temporary) / "trials.sqlite3"

        def run(model, model_id, domain, seed):
            return run_mission(PLAN, memory_path=memory_path, policy="mpc", domain=domain, seed=seed,
                               model=model, model_id=model_id, **execution)

        hard_missions = []
        for domain in DOMAINS:
            for seed in collect_seeds:
                mission = run(incumbent, incumbent_id, domain, seed)
                hard = difficult_mission(mission, hard_error_limit)
                row = dict(mission_row(mission), domain=domain, seed=seed, hard=hard)
                if hard:
                    episode = first_id + len(hard_missions)
                    hard_missions.append((episode, mission))
                    row["episode"] = episode
                report["collection"].append(row)

        learned = observed_data(hard_missions)
        report["hard_scenes"] = len(hard_missions)
        report["hard_transitions"] = len(learned["s"])
        if hard_missions:
            np.savez_compressed(output / "hard_experience.npz", **learned)
            hard_ids = np.unique(learned["episode"])
            try:
                hard_windows = len(windows(learned, hard_ids, rollout))
            except ValueError:
                hard_windows = 0
            report["hard_windows"] = hard_windows
            report["reason"] = "no_complete_hard_windows"
            if hard_windows:
                mixed = {name: np.concatenate((replay[name], learned[name])) for name in COLUMNS}
                training_file = Path(temporary) / "training.npz"
                np.savez_compressed(training_file, **mixed, observation=replay["observation"])
                candidate_path = output / "candidate.pt"
                report["training"] = train(
                    training_file, candidate_path, epochs=epochs, horizon=rollout, seed=training_seed,
                    warm_start=BytesIO(checkpoint), learning_rate=learning_rate,
                    episode_splits=(np.concatenate((splits[0], hard_ids)), splits[1], splits[2]),
                )
                candidate_bytes = candidate_path.read_bytes()
                candidate_id = sha256(candidate_bytes).hexdigest()
                report["candidate"] = {"path": str(candidate_path), "sha256": candidate_id}
                report["validation"] = evaluate_candidate(
                    run, incumbent, incumbent_id, load_model(BytesIO(candidate_bytes)), candidate_id,
                    validation_seeds, rollout,
                )
                report["reason"] = report["validation"]["reason"]
                if report["reason"] == "promoted":
                    report.update(promoted=True, selected=report["candidate"])

    report["report_path"] = str(output / "report.json")
    save_json(report["report_path"], report)
    return report
