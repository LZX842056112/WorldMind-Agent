"""Finite-state task agent shared by scripted and MPC policies."""
import numpy as np
from .spec import encode_action


GRASP_LIFT_STEP_M = .025


class TaskAgent:
    def __init__(self, task):
        self.task=task; self.phase='approach'; self.count=0
    def update(self,s):
        # Transitions depend only on real observations, not imagined success.
        self.count+=1
        target=reference(s,self.phase)
        near=np.linalg.norm(s[:3]-target[:3])<.018
        if self.phase=='approach' and near: self.phase='descend'; self.count=0
        elif self.phase=='descend' and near: self.phase='close' if self.task=='grasp' else 'push'; self.count=0
        elif self.phase=='close' and self.count>=6: self.phase='lift'; self.count=0
        elif self.phase=='lift' and self.count>=20 and s[12]<.08: self.phase='approach'; self.count=0
        elif self.phase=='push' and s[0]>s[10]+.02: self.phase='approach'; self.count=0
        return self.phase

def reference(s, phase):
    """Vectorized physical control target [x,y,z,finger displacement]."""
    s=np.asarray(s); cube=s[...,10:13]; goal=s[...,23:26]
    push=s[...,28]<.5
    delta=goal[...,:2]-cube[...,:2]; norm=np.linalg.norm(delta,axis=-1,keepdims=True)
    direction=delta/np.maximum(norm,1e-6)
    direction=np.where(norm<.008,np.array([1.,0.]),direction)
    behind=cube[...,:2]-.063*direction
    xy=np.where(push[...,None],behind,cube[...,:2]); z=np.full_like(cube[...,2],.16); grip=np.where(push,.039,0.)
    if phase in ('descend','close'):
        z=np.full_like(z,.032)
        if phase=='close': grip=np.full_like(grip,.039)
    elif phase=='push':
        # The pads first contact the cube about 5 cm behind its center.
        contact = cube[..., :2] - .050 * direction
        advance = np.clip(norm - .015, 0, .065)
        # Hold the hand still once the cube is inside the goal tolerance.
        xy = np.where(norm < .030, s[..., :2], contact + advance * direction)
        z=np.full_like(z,.032); grip=np.full_like(grip,.039)
    elif phase=='lift':
        xy = goal[..., :2]
        # A single jump to the final height can break contact with a heavy, slippery cube.
        z = np.minimum(.205, s[..., 2] + GRASP_LIFT_STEP_M)
        grip = np.full_like(grip, .039)
    return np.concatenate([xy,z[...,None],grip[...,None]],axis=-1).astype(np.float32)

def scripted(s,phase): return encode_action(reference(s,phase))
