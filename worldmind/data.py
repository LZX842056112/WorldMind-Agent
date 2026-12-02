"""Collect full episodes and create split-safe rollout windows."""
from contextlib import closing, nullcontext
from pathlib import Path
import numpy as np
from .env import ArmEnv
from .agent import TaskAgent, scripted
from .vision import CubeNotVisible, RGBDObserver, RGBD_SOURCE

def collect(path, episodes=120, seed=42, max_steps=100, task="both", domain="random", *, vision=False):
    if episodes < 6:
        raise ValueError("At least six episodes required")
    rng = np.random.default_rng(seed)
    rows = {key: [] for key in ("s", "a", "ns", "unsafe", "episode", "step")}
    for ep in range(episodes):
        chained = vision and task == "both" and ep % 2 == 0
        if task == "both":
            index = ep // 2 if vision else ep
            skills = ("push", "grasp") if chained else (("push", "grasp")[index % 2],)
        else:
            skills = (task,)

        env = ArmEnv(skills[0], domain, max_steps)
        state = env.reset(seed + ep)
        noise_scale = .07 if chained or ep % 4 == 1 else .18
        for index, name in enumerate(skills):
            if index:
                env.begin_grasp(state[10:12])
            agent = TaskAgent(name)
            succeeded = False
            with (closing(RGBDObserver(env)) if vision else nullcontext()) as camera:
                if camera is not None:
                    state = camera.observe()
                for t in range(max_steps):
                    phase = agent.update(state)
                    action = scripted(state, phase)
                    if ep % 4:
                        action = np.clip(action + rng.normal(0, noise_scale, 4), -1, 1).astype(np.float32)
                    next_state, done, info = env.step(action)
                    if camera is not None:
                        try:
                            next_state = camera.observe()
                        except CubeNotVisible:
                            # End the sequence before the missing measurement.
                            break
                    # Both skills stay in one data split; the step reset also ends a rollout window.
                    for key, value in zip(rows, (state, action, next_state, info["unsafe"], ep, t)):
                        rows[key].append(value)
                    state = next_state
                    if done:
                        succeeded = info["success"]
                        break
            if not succeeded:
                break

    if len(set(rows["episode"])) < 6:
        raise ValueError("Fewer than six episodes had valid transitions.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = {key: np.asarray(values) for key, values in rows.items()}
    if vision:
        data["observation"] = np.asarray(RGBD_SOURCE)
    np.savez_compressed(output, **data)
    return len(rows["s"])


def load(path):
    with np.load(path,allow_pickle=False) as f: return {k:f[k] for k in f.files}

def split_episodes(data,seed=42):
    rng=np.random.default_rng(seed); ids=np.unique(data['episode']); rng.shuffle(ids)
    n=len(ids); a=max(1,int(.7*n)); b=min(n-1,max(a+1,int(.85*n)))
    if n<3: raise ValueError('Need >=3 episodes')
    return ids[:a],ids[a:b],ids[b:]

def windows(data,ids,horizon):
    starts=[]
    for ep in ids:
        idx=np.flatnonzero(data['episode']==ep)
        for j in range(len(idx)-horizon+1):
            w=idx[j:j+horizon]
            if np.all(np.diff(w)==1) and np.all(np.diff(data['step'][w])==1): starts.append(w)
    if not starts: raise ValueError('No complete rollout windows; reduce horizon or collect more data')
    return np.asarray(starts)
