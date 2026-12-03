"""State and action contract; no simulator dependency."""
import numpy as np
DYNAMIC = 23
STATE = 29
ACTION = 4
NOMINAL_PARAMETERS = (.08, 1.0)
LOW = np.array([-.33, -.25, .030, 0], np.float32)
HIGH = np.array([.33, .25, .32, .039], np.float32)
# s = qpos[:5], qvel[:5], cube xyz, quaternion wxyz, cube qvel[6], goal xyz, mass, friction, task


def at_goal(p, g, held=False):
    """Check the horizontal tolerance and, for a free cube, tabletop height."""
    offset_xy = np.asarray(p)[:2] - np.asarray(g)[:2]
    return bool(np.linalg.norm(offset_xy) < .04 and (held or p[2] < .06))


def encode_action(target):
    return np.clip(2 * (np.asarray(target) - LOW) / (HIGH - LOW) - 1, -1, 1).astype(np.float32)

def decode_action(action):
    a = np.asarray(action, np.float32)
    if a.shape != (ACTION,) or not np.isfinite(a).all():
        raise ValueError('Expected finite action[4]')
    return LOW + (np.clip(a, -1, 1) + 1) * (HIGH - LOW) / 2
