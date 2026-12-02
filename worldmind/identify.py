"""Online mass and friction identification from visual and joint observations."""

from itertools import product

import numpy as np

from .env import ArmEnv
from .spec import NOMINAL_PARAMETERS, decode_action


PARAMETER_MODES = ("known", "nominal", "online")
MASS_GRID_KG = (.045, .06, .08, .10, .12, .145, .175, .20)
FRICTION_GRID = (.35, .45, .55, .65, .80, 1., 1.15, 1.30)
MIN_OBSERVED_MOTION_M = .0015
CUBE_POSITION_SCALE_M = .008
JOINT_POSITION_SCALE_M = .004
POSITION_CORRECTION = .65


def parameters_hidden(mode):
    if mode not in PARAMETER_MODES:
        raise ValueError(f"Unknown physical parameter mode: {mode!r}")
    return mode != "known"


class PhysicalIdentifier:
    def __init__(self, substeps):
        self.substeps = substeps
        self.grid = np.array(list(product(MASS_GRID_KG, FRICTION_GRID)))
        spread = np.array([.065, .45])
        self.log_weights = -.5 * np.sum(((self.grid - NOMINAL_PARAMETERS) / spread) ** 2, axis=1)
        self.updates = 0
        self.started = False
        self.candidates = []
        for mass, friction in self.grid:
            candidate = ArmEnv(max_steps=1, substeps=substeps)
            candidate.configure_physics(mass, friction)
            self.candidates.append(candidate)

    def initialize_motion(self, state):
        if self.started:
            return
        for candidate in self.candidates:
            model, data, mj = candidate.model, candidate.data, candidate.mj
            mj.mj_resetData(model, data)
            data.qpos[:5] = state[:5]
            data.qpos[5:8] = state[10:13]
            data.qpos[8:12] = state[13:17]
            data.qvel[:5] = state[5:10]
            data.qvel[5:11] = state[17:23]
            data.ctrl[:] = state[:5]
            mj.mj_forward(model, data)
        self.started = True

    def checkpoint(self):
        return self.log_weights.copy(), self.updates

    def restore(self, checkpoint):
        weights, self.updates = checkpoint
        self.log_weights = weights.copy()
        self.started = False

    def weights(self):
        weights = np.exp(self.log_weights - self.log_weights.max())
        return weights / weights.sum()

    def estimate(self):
        if not self.updates:
            return NOMINAL_PARAMETERS
        mass, friction = self.weights() @ self.grid
        return float(mass), float(friction)

    def summary(self):
        mass, friction = self.estimate()
        weights = self.weights()
        center = weights @ self.grid
        spread = np.sqrt(weights @ np.square(self.grid - center))
        return {
            "mass_kg": mass, "friction": friction, "updates": self.updates,
            "mass_grid_sd_kg": float(spread[0]), "friction_grid_sd": float(spread[1]),
        }

    def update(self, state, action, observed):
        self.initialize_motion(state)
        target = decode_action(action)
        control = [*target[:3], target[3], target[3]]
        informative = bool(np.linalg.norm(observed[10:13] - state[10:13]) >= MIN_OBSERVED_MOTION_M)
        losses = []
        for candidate in self.candidates:
            model, data, mj = candidate.model, candidate.data, candidate.mj
            # Correct the position drift with RGB-D while retaining each candidate's cube velocity.
            data.qpos[5:8] += POSITION_CORRECTION * (state[10:13] - data.qpos[5:8])
            data.qpos[:5] = state[:5]
            data.qvel[:5] = state[5:10]
            data.ctrl[:] = control
            mj.mj_step(model, data, nstep=self.substeps)
            if informative:
                cube_error = (data.qpos[5:8] - observed[10:13]) / CUBE_POSITION_SCALE_M
                joint_error = (data.qpos[:5] - observed[:5]) / JOINT_POSITION_SCALE_M
                losses.append(cube_error @ cube_error + joint_error @ joint_error)
        if informative:
            residuals = np.asarray(losses)
            valid = np.isfinite(residuals)
            if not valid.any():
                return False
            # Cap a single transition's contribution when a candidate diverges.
            relative = np.full_like(residuals, 30.)
            relative[valid] = np.minimum(residuals[valid] - residuals[valid].min(), 30.)
            self.log_weights -= .5 * relative
            self.log_weights -= self.log_weights.max()
            self.updates += 1
        return informative

