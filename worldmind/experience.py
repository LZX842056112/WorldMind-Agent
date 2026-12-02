"""SQLite recoveries indexed by known physics or by observable skill context."""

import json

import numpy as np


ATTEMPTS = """
CREATE TABLE IF NOT EXISTS attempts (
    run_id TEXT NOT NULL,
    task TEXT NOT NULL,
    attempt INTEGER NOT NULL,
    domain TEXT NOT NULL,
    seed INTEGER NOT NULL,
    model_id TEXT,
    settings TEXT NOT NULL,
    policy TEXT NOT NULL,
    status TEXT NOT NULL,
    steps INTEGER NOT NULL,
    mass REAL NOT NULL,
    friction REAL NOT NULL,
    prediction_error_m REAL,
    PRIMARY KEY (run_id, task, attempt)
)
"""


MIN_OBSERVATION_UPDATES = 3
# Five robot coordinates, three cube coordinates, and three goal coordinates, in metres.
POSITION_TOLERANCE = np.array([.025, .025, .020, .012, .012, .012, .012, .010, .015, .015, .015])
MIN_BELIEF_OVERLAP = .95

VISUAL_CONTEXTS = """
CREATE TABLE IF NOT EXISTS visual_contexts (
    run_id TEXT NOT NULL,
    task TEXT NOT NULL,
    context TEXT NOT NULL,
    PRIMARY KEY (run_id, task)
)
"""

RECOVERY_FILTER = """
    failed.attempt = 1 AND failed.policy = 'mpc'
    AND failed.status != 'success'
    AND recovered.attempt = 2 AND recovered.policy = 'scripted'
    AND recovered.status = 'success'
"""


def prepare_experience(db):
    db.execute(ATTEMPTS)
    db.execute(VISUAL_CONTEXTS)


def record_visual_context(db, run_id, task, context):
    db.execute("INSERT INTO visual_contexts (run_id, task, context) VALUES (?, ?, ?)",
               (run_id, task, json.dumps(context, allow_nan=False)))


def visual_context(state, goal, identifier):
    return {
        "geometry": np.concatenate((state[:5], state[10:13], goal)).tolist(),
        "belief": identifier.weights().tolist(),
        "updates": identifier.updates,
    }


def context_similarity(current, stored):
    """Accept a past context only if both pose and physical belief are similar."""
    if not isinstance(stored, dict):
        return None
    try:
        if not isinstance(stored["updates"], int) or stored["updates"] < MIN_OBSERVATION_UPDATES:
            return None
        geometry = np.asarray(stored["geometry"], dtype=float)
        belief = np.asarray(stored["belief"], dtype=float)
    except (KeyError, TypeError, ValueError, OverflowError):
        return None
    if geometry.shape != POSITION_TOLERANCE.shape or belief.shape != (len(current["belief"]),):
        return None
    if not np.isfinite(geometry).all() or not np.isfinite(belief).all():
        return None
    if np.any(belief < 0) or not np.isclose(belief.sum(), 1.):
        return None

    position_distance = np.abs(geometry - current["geometry"]) / POSITION_TOLERANCE
    if np.max(position_distance) > 1.:
        return None
    overlap = min(1., float(np.sqrt(belief * current["belief"]).sum()))
    if overlap < MIN_BELIEF_OVERLAP:
        return None
    return float(np.linalg.norm(position_distance) / np.sqrt(len(position_distance))), overlap


def recall_visual_recovery(db, task, model_id, settings, context):
    if context["updates"] < MIN_OBSERVATION_UPDATES:
        return None
    rows = db.execute(
        f"""
        SELECT failed.run_id, failed.seed, failed.status, observed.context
        FROM attempts AS failed
        JOIN attempts AS recovered USING (run_id, task)
        JOIN visual_contexts AS observed USING (run_id, task)
        WHERE {RECOVERY_FILTER} AND failed.task = ? AND failed.model_id = ? AND failed.settings = ?
        ORDER BY failed.rowid DESC
        LIMIT 128
        """,
        (task, model_id, settings),
    )
    best_match, best_score = None, float("inf")
    for row in rows:
        try:
            stored = json.loads(row["context"])
        except (TypeError, json.JSONDecodeError):
            continue
        similarity = context_similarity(context, stored)
        if similarity is None:
            continue
        distance, overlap = similarity
        score = distance + (1. - overlap)
        if score < best_score:
            best_score = score
            best_match = {
                "run_id": row["run_id"], "seed": row["seed"], "status": row["status"],
                "source": "rgbd_observation", "belief_overlap": overlap,
                "normalized_pose_distance": distance, "observed_updates": context["updates"],
            }
    return best_match


def recall_recovery(db, env, seed, model_id, settings):
    """Find a successful scripted recovery in a similar physical setting."""
    row = db.execute(
        f"""
        SELECT failed.run_id, failed.seed, failed.status, failed.mass, failed.friction
        FROM attempts AS failed
        JOIN attempts AS recovered USING (run_id, task)
        WHERE failed.task = ? AND failed.domain = ? AND failed.model_id = ? AND failed.settings = ?
          AND {RECOVERY_FILTER}
          AND abs(failed.mass - ?) <= .02 AND abs(failed.friction - ?) <= .15
        ORDER BY (failed.seed = ?) DESC,
                 abs(failed.mass - ?) / .02 + abs(failed.friction - ?) / .15,
                 failed.rowid DESC
        LIMIT 1
        """,
        (env.task, env.domain, model_id, settings, env.mass, env.friction, seed, env.mass, env.friction),
    ).fetchone()
    return dict(row) if row is not None else None
