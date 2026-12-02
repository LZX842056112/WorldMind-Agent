"""Fixed-camera RGB-D observations for the orange cube in the MuJoCo scene."""

import numpy as np

from .spec import STATE


STATE_SOURCE = "state"
RGBD_SOURCE = "rgbd-v1"
RGBD_PROPOSAL_RADIUS = .02
CAMERAS = ("vision_left", "vision_right", "vision_front")
IMAGE_SIZE = 160
CUBE_HALF_SIZE = .025


class CubeNotVisible(RuntimeError):
    """No camera returned enough points to locate the cube."""


def uses_rgbd(model, requested=False):
    source = getattr(model, "observation", STATE_SOURCE)
    if requested and model is not None and source != RGBD_SOURCE:
        raise ValueError("RGB-D MPC requires a checkpoint trained on RGB-D observations.")
    return requested or source == RGBD_SOURCE


def cube_points(rgb, depth, rotation, origin, fovy):
    """Back-project orange pixels using metric depth and camera calibration."""
    red, green, blue = rgb.astype(np.int16).transpose(2, 0, 1)
    orange = (red - green >= 32) & (green - blue >= 12) & (red >= 70)
    row, col = np.where(orange & np.isfinite(depth) & (depth > 0))
    height, width = depth.shape
    focal = height / (2 * np.tan(np.deg2rad(fovy / 2)))
    z = depth[row, col]
    points = np.column_stack(((col + .5 - width / 2) * z / focal,
                              (height / 2 - row - .5) * z / focal, -z))
    return points @ rotation.T + origin


class RGBDObserver:
    def __init__(self, env):
        self.env = env
        self.camera_ids = tuple(env.model.camera(name).id for name in CAMERAS)
        self.scene_option = env.mj.MjvOption()
        self.scene_option.sitegroup[:] = 0  # Draw the physical scene without the translucent goal marker.
        self.renderer = env.mj.Renderer(env.model, height=IMAGE_SIZE, width=IMAGE_SIZE)
        self.previous_position = None
        self.previous_time = None

    def close(self):
        self.renderer.close()

    def capture(self, camera_id):
        self.renderer.update_scene(self.env.data, camera=camera_id, scene_option=self.scene_option)
        self.renderer.disable_depth_rendering()
        rgb = self.renderer.render()
        self.renderer.enable_depth_rendering()
        return rgb, self.renderer.render()

    def locate_cube(self):
        # Align rendered geometry with the current integration state, including after a restore.
        self.env.mj.mj_kinematics(self.env.model, self.env.data)
        clouds = []
        for camera_id in self.camera_ids:
            rgb, depth = self.capture(camera_id)
            data, model = self.env.data, self.env.model
            points = cube_points(rgb, depth, data.cam_xmat[camera_id].reshape(3, 3),
                                 data.cam_xpos[camera_id], model.cam_fovy[camera_id])
            points = points[points[:, 2] >= -.004]
            if len(points) >= 3:
                clouds.append(points)
        if not clouds:
            raise CubeNotVisible("RGB-D cameras lost sight of the cube.")
        points = np.concatenate(clouds)
        median = np.median(points, axis=0)
        points = points[np.linalg.norm(points - median, axis=1) <= .068]
        if len(points) < 3:
            raise CubeNotVisible("RGB-D cube observations disagree.")
        lo, hi = points.min(axis=0), points.max(axis=0)
        center = .5 * (lo + hi)
        center[2] = max(.024, hi[2] - CUBE_HALF_SIZE)
        return center

    def observe(self, parameters=None):
        position = self.locate_cube()
        env = self.env
        timestamp = env.data.time
        state = np.zeros(STATE, np.float32)
        state[:5] = env.data.qpos[:5]
        state[5:10] = env.data.qvel[:5]
        state[10:13] = position
        state[13] = 1  # This encoder reports position. The orientation slots have a fixed identity value.
        if self.previous_time is not None and timestamp > self.previous_time:
            state[17:20] = (position - self.previous_position) / (timestamp - self.previous_time)
        state[23:26] = env.goal
        mass, friction = (env.mass, env.friction) if parameters is None else parameters
        state[26:] = [mass, friction, float(env.task == "grasp")]
        self.previous_position, self.previous_time = position, timestamp
        return state

