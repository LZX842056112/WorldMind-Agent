"""Execute and evaluate policies using identical seeded scenarios."""
from pathlib import Path
import json,csv,time
import numpy as np
from .env import ArmEnv
from .identify import PhysicalIdentifier, parameters_hidden
from .spec import NOMINAL_PARAMETERS
from .agent import TaskAgent,scripted
from .planning import CEM, predict_step
from .vision import CubeNotVisible, RGBDObserver, RGBD_PROPOSAL_RADIUS, RGBD_SOURCE, uses_rgbd

def save_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(obj,indent=2,ensure_ascii=False),encoding='utf-8')

def run(task,domain,seed,policy='scripted',model=None,max_steps=100,horizon=5,candidates=48,iterations=3,view=False, *, vision=False, parameter_mode="known"):
    env = ArmEnv(task, domain, max_steps)
    env.reset(seed)
    return run_episode(env, seed, policy, model, horizon, candidates, iterations, view,
                       vision=vision, parameter_mode=parameter_mode)


def run_episode(env, seed, policy="scripted", model=None, horizon=5, candidates=48, iterations=3,
                view=False, prediction_error_limit=None, *, vision=False, parameter_mode="known", identifier=None):
    task, domain = env.task, env.domain
    hidden = parameters_hidden(parameter_mode)
    vision = uses_rgbd(model, vision or hidden)
    if identifier is not None and parameter_mode != "online":
        raise ValueError("An identifier requires online parameter mode.")
    if parameter_mode == "online" and identifier is None:
        identifier = PhysicalIdentifier(env.substeps)
    parameters = (identifier.estimate() if identifier is not None else NOMINAL_PARAMETERS) if hidden else None
    truth = env.observe()
    state = truth
    agent = TaskAgent(task)
    rng = np.random.default_rng(seed + 100000)
    planner = None
    if policy == "mpc":
        if model is None:
            raise ValueError("MPC requires trained model")
        # Restrict RGB-D action adjustments to stay below the skill transition tolerance.
        planner = CEM(model, horizon, candidates, iterations, seed + 100000,
                      proposal_radius=RGBD_PROPOSAL_RADIUS if vision else None)

    context = None  # Reset for every real skill attempt.
    trace, errors, times = [], [], []
    unsafe = 0
    consecutive_errors = 0
    reflection = None
    viewer = camera = None
    vision_lost = False
    localization_errors, identification_times = [], []
    try:
        if vision:
            camera = RGBDObserver(env)
            state = camera.observe(parameters)
            localization_errors.append(np.linalg.norm(state[10:13] - truth[10:13]))
            if identifier is not None:
                identifier.initialize_motion(state)
        if view:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(env.model, env.data)
        for _ in range(env.max_steps):
            if viewer is not None and not viewer.is_running():
                raise KeyboardInterrupt("Viewer closed")

            phase = agent.update(state)
            start = time.perf_counter()
            if planner is not None:
                action = planner.plan(state, phase, context)
            elif policy == "random":
                action = rng.uniform(-1, 1, 4).astype(np.float32)
            else:
                action = scripted(state, phase)
            times.append((time.perf_counter() - start) * 1000)
            prediction = None
            if model is not None:
                predicted, _, _, next_context = predict_step(model, state[None], action[None], context)
                prediction = predicted[0]

            if viewer is not None:
                with viewer.lock():
                    next_truth, done, info = env.step(action)
            else:
                next_truth, done, info = env.step(action)

            next_state = next_truth
            updated = False
            if camera is not None:
                try:
                    next_state = camera.observe(parameters)
                    localization_errors.append(np.linalg.norm(next_state[10:13] - next_truth[10:13]))
                except CubeNotVisible:
                    next_state = state
                    vision_lost = True
                    info = {**info, 'vision_lost': True}
            if identifier is not None and not vision_lost:
                start = time.perf_counter()
                updated = identifier.update(state, action, next_state)
                identification_times.append((time.perf_counter() - start) * 1000)
                parameters = identifier.estimate()
                next_state[26:28] = parameters
            unsafe += int(info["unsafe"])
            trace.append({"phase": phase, "s": state.tolist(), "a": action.tolist(),
                          "ns": next_state.tolist(), "info": info})
            if identifier is not None:
                trace[-1]["parameter_update"] = updated
            state = next_state
            if model is not None and not vision_lost:
                context = next_context  # Only executed state/action updates real context.
            if prediction is not None and not vision_lost:
                error = float(np.linalg.norm(prediction[10:13] - state[10:13]))
                finite = bool(np.isfinite(error))
                if finite:
                    errors.append(error)
                if prediction_error_limit is not None:
                    trace[-1]["cube_prediction_error"] = error if finite else None
                    consecutive_errors = consecutive_errors + 1 if finite and error > prediction_error_limit else 0
                    if not done and (not finite or consecutive_errors >= 2):
                        reflection = {
                            "step": len(trace),
                            "phase": phase,
                            "error_m": error if finite else None,
                            "limit_m": prediction_error_limit,
                        }

            if viewer is not None:
                viewer.sync()
                time.sleep(.05)
            if done or reflection is not None or vision_lost:
                break
    finally:
        try:
            if viewer is not None:
                viewer.close()
        finally:
            if camera is not None:
                camera.close()

    result = {
        "task": task, "domain": domain, "seed": seed, "policy": policy,
        "success": info["success"] and not vision_lost,
        "failure": info["failure"] or vision_lost, "timeout": info["timeout"],
        "steps": len(trace), "unsafe_steps": unsafe, "distance": info["distance"],
        "decision_ms": float(np.mean(times)),
        "cube_prediction_error": float(np.mean(errors)) if errors else None,
        "mass": env.mass, "friction": env.friction, "trace": trace,
    }
    if vision:
        result.update(observation=RGBD_SOURCE, vision_lost=vision_lost,
                      localization_rmse_m=float(np.sqrt(np.mean(np.square(localization_errors)))))
    if hidden:
        result["parameter_mode"] = parameter_mode
        result["parameter_estimate"] = identifier.summary() if identifier is not None else {
            "mass_kg": NOMINAL_PARAMETERS[0], "friction": NOMINAL_PARAMETERS[1], "updates": 0,
        }
        result["identification_ms"] = float(np.mean(identification_times)) if identification_times else 0.
    if prediction_error_limit is not None:
        result["reflection"] = reflection
    return result


def benchmark(model,episodes,seed,out,max_steps=100,**kwargs):
    if episodes<1: raise ValueError('Positive episodes required')
    rows=[]; summaries=[]
    vision = uses_rgbd(model, parameters_hidden(kwargs.get("parameter_mode", "known")))
    for task in ('push','grasp'):
        for domain in ('random','ood'):
            for policy in ('random','scripted','mpc'):
                group=[]
                for ep in range(episodes):
                    r=run(task,domain,seed+ep,policy,model if policy=='mpc' else None,max_steps,vision=vision,**kwargs); r.pop('trace'); rows.append(r); group.append(r)
                p=float(np.mean([r['success'] for r in group])); n=len(group); z=1.96; center=(p+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
                summaries.append({'task':task,'domain':domain,'policy':policy,'n':n,'success_rate':p,'wilson95':[max(0.,center-half),min(1.,center+half)],'mean_steps':float(np.mean([r['steps'] for r in group])),'mean_unsafe_steps':float(np.mean([r['unsafe_steps'] for r in group])),'mean_decision_ms':float(np.mean([r['decision_ms'] for r in group]))})
                if "parameter_estimate" in group[0]:
                    summaries[-1].update(
                        mean_mass_error_kg=float(np.mean([abs(r["parameter_estimate"]["mass_kg"] - r["mass"]) for r in group])),
                        mean_friction_error=float(np.mean([abs(r["parameter_estimate"]["friction"] - r["friction"]) for r in group])),
                        mean_identification_ms=float(np.mean([r["identification_ms"] for r in group])),
                    )
    save_json(out,{'summary':summaries,'episodes':rows}); p=Path(out).with_suffix('.csv')
    with p.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    return summaries

def plot_trace(result,path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    s=np.array([x['s'] for x in result['trace']]+[result['trace'][-1]['ns']]); p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    fig=plt.figure(); ax=fig.add_subplot(projection='3d'); ax.plot(*s[:,:3].T,label='gripper'); ax.plot(*s[:,10:13].T,label='cube estimate' if result.get('observation')==RGBD_SOURCE else 'cube'); ax.scatter(*s[0,23:26],label='goal'); ax.set(xlabel='X (m)',ylabel='Y (m)',zlabel='Z (m)',title=f"{result['task']} / {result['policy']} / success={result['success']}"); ax.legend(); fig.savefig(p,dpi=150,bbox_inches='tight'); plt.close(fig)
