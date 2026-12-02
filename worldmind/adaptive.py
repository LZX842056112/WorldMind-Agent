"""Conservative, observable-context policy selection. No simulator truth used."""
import json
import numpy as np
from .experience import MIN_OBSERVATION_UPDATES, POSITION_TOLERANCE

MIN_CASES = 3
POSE_SCALE = 2.0
MIN_OVERLAP = .85
MIN_FAILURE_RATE = .75
MIN_RECOVERY_RATE = .80


def vector_context(context):
    try:
        g = np.asarray(context['geometry'], dtype=float)
        b = np.asarray(context['belief'], dtype=float)
        updates = context['updates']
        if (not isinstance(updates, int) or updates < MIN_OBSERVATION_UPDATES
                or g.shape != POSITION_TOLERANCE.shape or b.ndim != 1 or not b.size
                or not np.isfinite(g).all() or not np.isfinite(b).all()
                or np.any(b < 0) or not np.isclose(b.sum(), 1.)):
            return None
        return g, b
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


def adaptive_decision(db, task, model_id, settings, context, *, domain, seed):
    """Use distinct prior scenes, including MPC successes. Exclude current scene.

    A scripted recovery is evidence conditional on MPC failure, not a causal
    estimate of scripted performance. Thresholds are exploratory, not calibrated.
    """
    decision = {'policy': 'mpc', 'reason': 'insufficient_observations', 'support': 0,
                'failures': 0, 'recoveries': 0, 'failure_rate': None,
                'recovery_rate': None, 'neighbors': [], 'eligible_scenes': 0,
                'thresholds': {'min_cases': MIN_CASES, 'pose_scale': POSE_SCALE,
                               'min_overlap': MIN_OVERLAP, 'min_failure_rate': MIN_FAILURE_RATE,
                               'min_recovery_rate': MIN_RECOVERY_RATE}}
    current = vector_context(context)
    if current is None or not model_id:
        return decision
    g, b = current
    rows = db.execute('''
        SELECT a.run_id, a.domain, a.seed, a.status, c.context,
               r.status AS recovery_status, r.policy AS recovery_policy
        FROM attempts a JOIN visual_contexts c USING (run_id, task)
        LEFT JOIN attempts r ON r.run_id=a.run_id AND r.task=a.task AND r.attempt=2
        WHERE a.attempt=1 AND a.policy='mpc' AND a.task=? AND a.model_id=? AND a.settings=?
          AND NOT (a.domain=? AND a.seed=?)
        ORDER BY a.rowid DESC
    ''', (task, model_id, settings, domain, seed))
    seen = set()
    for row in rows:
        key = (row['domain'], row['seed'])
        if key in seen:
            continue
        seen.add(key)
        try:
            stored = vector_context(json.loads(row['context']))
        except (TypeError, json.JSONDecodeError):
            continue
        if stored is None or stored[1].shape != b.shape:
            continue
        decision['eligible_scenes'] += 1
        distance = np.abs(g - stored[0]) / POSITION_TOLERANCE
        overlap = min(1., float(np.sqrt(b * stored[1]).sum()))
        if np.max(distance) > POSE_SCALE or overlap < MIN_OVERLAP:
            continue
        failed = row['status'] != 'success'
        recovered = failed and row['recovery_policy'] == 'scripted' and row['recovery_status'] == 'success'
        decision['neighbors'].append({'run_id': row['run_id'], 'domain': row['domain'],
                                      'seed': row['seed'], 'status': row['status'],
                                      'recovered': bool(recovered), 'belief_overlap': overlap,
                                      'max_normalized_pose_distance': float(np.max(distance))})
    n = decision['support'] = len(decision['neighbors'])
    f = decision['failures'] = sum(x['status'] != 'success' for x in decision['neighbors'])
    r = decision['recoveries'] = sum(x['recovered'] for x in decision['neighbors'])
    decision['failure_rate'] = f / n if n else None
    decision['recovery_rate'] = r / f if f else None
    if n < MIN_CASES:
        decision['reason'] = 'insufficient_support'
    elif f / n < MIN_FAILURE_RATE:
        decision['reason'] = 'mpc_success_evidence'
    elif r / f < MIN_RECOVERY_RATE:
        decision['reason'] = 'insufficient_recovery_evidence'
    else:
        decision.update(policy='scripted', reason='local_recovery_evidence')
    return decision
