"""Geometric landing checks shared by the fruit and mixed workcells."""
import numpy as np


def in_bin(position, velocity, center, half_extents, height_range):
    return bool(
        np.all(np.abs(np.asarray(position[:2]) - center) <= half_extents)
        and height_range[0] <= position[2] <= height_range[1]
        and np.linalg.norm(velocity) < .05
    )
