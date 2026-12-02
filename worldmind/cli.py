import argparse,json
import hashlib
from io import BytesIO
from pathlib import Path
import pickle
import sqlite3
import torch
from . import __version__
from .data import collect
from .evaluation import evaluate_memory
from .identify import PARAMETER_MODES
from .model import train,load_model
from .run import run,benchmark,save_json,plot_trace
from .language import ollama_plan, parse_instruction
from .mission import run_mission


def read_checkpoint(path):
    checkpoint = path.read_bytes()
    return load_model(BytesIO(checkpoint)), hashlib.sha256(checkpoint).hexdigest()


def add_agent_command(subparsers):
    parser = subparsers.add_parser("agent", help="Plan and execute a natural-language simulation task")
    parser.add_argument("instruction", help="Chinese or English task instruction")
    parser.add_argument("--llm-model", help="Model name in local Ollama")
    parser.add_argument("--llm-format", choices=("tools", "json"), default="tools",
                        help="Use native tool calls or a structured JSON plan")
    parser.add_argument("--domain", choices=("nominal", "random", "ood"), default="nominal")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy", choices=("scripted", "mpc", "auto", "adaptive"), default="auto")
    parser.add_argument("--model", type=Path, help="Trained version-3 or version-4 world-model checkpoint")
    parser.add_argument("--memory", type=Path, default=Path("local/experience.sqlite3"))
    parser.add_argument("--out", type=Path, default=Path("local/mission.json"))
    parser.add_argument("--prediction-error-limit", type=float, default=.04, metavar="METRES")
    parser.add_argument("--no-recovery", action="store_true", help="Run each skill once")
    parser.add_argument("--view", action="store_true", help="Open the MuJoCo viewer during each attempt")
    parser.add_argument("--vision", action="store_true", help="Use RGB-D camera observations")
    return parser


def run_agent_command(args, parser):
    try:
        paths = [args.memory.resolve(), args.out.resolve()]
        if args.model is not None:
            paths.append(args.model.resolve())
        if len(set(paths)) != len(paths):
            raise ValueError("The report, experience database, and checkpoint must use different paths.")
        if args.llm_format == "json" and not args.llm_model:
            raise ValueError("--llm-format json requires --llm-model.")
        if args.policy in ("mpc", "adaptive") and args.model is None:
            raise ValueError("--policy mpc or adaptive requires --model.")
        if args.model is not None and args.policy == "scripted":
            raise ValueError("Use --policy mpc, auto, or adaptive with --model.")

        model = model_id = None
        if args.model is not None:
            model, model_id = read_checkpoint(args.model)
        if args.llm_model:
            steps = ollama_plan(args.instruction, args.llm_model, output_format=args.llm_format)
        else:
            steps = parse_instruction(args.instruction)
        result = run_mission(
            steps, memory_path=args.memory, domain=args.domain, seed=args.seed,
            policy=args.policy, model=model, model_id=model_id, max_steps=args.max_steps,
            prediction_error_limit=args.prediction_error_limit, recover=not args.no_recovery,
            horizon=args.horizon, candidates=args.candidates, iterations=args.iterations, view=args.view,
            vision=args.vision, parameter_mode=args.parameters,
        )
        result.update(instruction=args.instruction, planner="ollama" if args.llm_model else "rules",
                      llm_model=args.llm_model, llm_format=args.llm_format if args.llm_model else None,
                      model_path=str(args.model) if args.model is not None else None)
        save_json(args.out, result)
    except (ValueError, RuntimeError, OSError, EOFError, pickle.UnpicklingError, sqlite3.Error) as exc:
        parser.error(str(exc))

    summary = {
        "version": result["version"], "run_id": result["run_id"], "planner": result["planner"], "plan": result["plan"],
        "observation": result["observation"], "parameter_mode": result["parameter_mode"],
        "success": result["success"], "report": str(args.out), "memory": str(args.memory),
        "skills": [{
            "task": skill["task"],
            "memory_match": skill["memory_match"],
            "policy_decision": skill.get("policy_decision"),
            "attempts": [{k: attempt[k] for k in ("policy", "status", "steps", "unsafe_steps", "parameter_estimate")
                          if k in attempt}
                         for attempt in skill["attempts"]],
        } for skill in result["skills"]],
    }
    print(json.dumps(summary, indent=2))
    if not result["success"]:
        raise SystemExit(1)


def add_memory_evaluation_command(subparsers):
    parser = subparsers.add_parser("evaluate-memory", help="Compare MPC and online recovery memory on unseen scenes")
    parser.add_argument("--model", type=Path, required=True, help="Trained RGB-D world-model checkpoint")
    parser.add_argument("--compare-adaptive", action="store_true", help="Also compare adaptive selection and scripted-only baseline")
    parser.add_argument("--reference-seed", type=int, default=12400)
    parser.add_argument("--reference-episodes", type=int, default=8, help="Reference scenes per domain")
    parser.add_argument("--seed", type=int, default=12500, help="First test seed")
    parser.add_argument("--episodes", type=int, default=8, help="Paired test scenes per domain")
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--candidates", type=int, default=24)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--prediction-error-limit", type=float, default=.04, metavar="METRES")
    parser.add_argument("--out", type=Path, default=Path("local/memory_evaluation.json"))
    return parser


def run_memory_evaluation_command(args, parser):
    try:
        if args.out.resolve() == args.model.resolve():
            raise ValueError("The report and checkpoint must use different paths.")
        model, model_id = read_checkpoint(args.model)
        result = evaluate_memory(
            model, model_id,
            reference_seeds=range(args.reference_seed, args.reference_seed + args.reference_episodes),
            test_seeds=range(args.seed, args.seed + args.episodes),
            max_steps=args.max_steps, horizon=args.horizon, candidates=args.candidates, iterations=args.iterations,
            prediction_error_limit=args.prediction_error_limit, compare_adaptive=args.compare_adaptive,
        )
        result["model_path"] = str(args.model)
        save_json(args.out, result)
    except (ValueError, RuntimeError, OSError, EOFError, pickle.UnpicklingError, sqlite3.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(result["summary"], indent=2))


def main():
    p=argparse.ArgumentParser(description=f'WorldMind-Agent V{__version__} CPU MuJoCo'); sub=p.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('collect'); c.add_argument('--episodes',type=int,default=120); c.add_argument('--seed',type=int,default=42); c.add_argument('--max-steps',type=int,default=100); c.add_argument('--task',choices=['both','push','grasp'],default='both'); c.add_argument('--out',default='local/data.npz')
    t=sub.add_parser('train'); t.add_argument('--data',default='local/data.npz'); t.add_argument('--out',default='local/model.pt'); t.add_argument('--epochs',type=int,default=15); t.add_argument('--hidden',type=int,default=96); t.add_argument('--members',type=int,default=3); t.add_argument('--rollout',type=int,default=4); t.add_argument('--seed',type=int,default=42)
    r=sub.add_parser('run'); r.add_argument('--task',choices=['push','grasp'],default='push'); r.add_argument('--domain',choices=['nominal','random','ood'],default='random'); r.add_argument('--policy',choices=['random','scripted','mpc'],default='scripted'); r.add_argument('--seed',type=int,default=20000); r.add_argument('--out',default='local/trace.json'); r.add_argument('--plot',default='local/trace.png'); r.add_argument('--view',action='store_true')
    b=sub.add_parser('benchmark'); b.add_argument('--episodes',type=int,default=10); b.add_argument('--seed',type=int,default=30000); b.add_argument('--out',default='local/benchmark.json')
    c.add_argument("--vision", action="store_true", help="Collect RGB-D observation features")
    c.add_argument("--domain", choices=("nominal", "random", "ood"), default="random")
    r.add_argument("--vision", action="store_true", help="Use RGB-D camera observations")
    mission = add_agent_command(sub)
    memory_evaluation = add_memory_evaluation_command(sub)
    for control in (r, b, mission):
        control.add_argument('--parameters', choices=PARAMETER_MODES, default='known',
                             help='Use known, fixed nominal, or online RGB-D physical parameters')
    for x in (r,b):
        x.add_argument('--model',default='local/model.pt'); x.add_argument('--max-steps',type=int,default=100); x.add_argument('--horizon',type=int,default=5); x.add_argument('--candidates',type=int,default=48); x.add_argument('--iterations',type=int,default=3)
    mission.add_argument("--max-steps", type=int, default=100)
    mission.add_argument("--horizon", type=int, default=5)
    mission.add_argument("--candidates", type=int, default=48)
    mission.add_argument("--iterations", type=int, default=3)
    a=p.parse_args(); torch.set_num_threads(1)
    if a.cmd == "agent":
        run_agent_command(a, mission)
        return
    if a.cmd == "evaluate-memory":
        run_memory_evaluation_command(a, memory_evaluation)
        return
    if a.cmd=='collect':
        print('transitions:', collect(a.out, a.episodes, a.seed, a.max_steps, a.task, a.domain, vision=a.vision))
    elif a.cmd=='train': print(json.dumps(train(a.data,a.out,a.epochs,a.hidden,a.members,a.rollout,a.seed),indent=2))
    else:
        model=load_model(a.model) if a.cmd=='benchmark' or a.policy=='mpc' else None
        settings=dict(horizon=a.horizon,candidates=a.candidates,iterations=a.iterations,parameter_mode=a.parameters)
        if a.cmd=='run':
            try:
                result = run(a.task, a.domain, a.seed, a.policy, model, a.max_steps, view=a.view, vision=a.vision, **settings)
            except (ValueError, RuntimeError) as exc:
                r.error(str(exc))
            save_json(a.out, result)
            plot_trace(result, a.plot)
            print(json.dumps({k: v for k, v in result.items() if k != 'trace'}, indent=2))
        else:
            try:
                summaries = benchmark(model, a.episodes, a.seed, a.out, a.max_steps, **settings)
            except (ValueError, RuntimeError) as exc:
                b.error(str(exc))
            print(json.dumps(summaries, indent=2))
