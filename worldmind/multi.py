"""Multi-object missions using the existing target-conditioned GRU and scene constraints."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from .scene import CLEAR_Z,graph,parse,guard,corridor_blockers
from .multiscene import MultiEnv,MultiObserver,nodes_from
from .vision import CubeNotVisible,RGBD_SOURCE,RGBD_PROPOSAL_RADIUS
from .agent import TaskAgent,scripted
from .planning import CEM,predict_step
from .spec import NOMINAL_PARAMETERS,at_goal,encode_action
from .run import save_json

DEFAULT_MODEL='artifacts/v13_candidate.pt'


def execute_skill(env, camera, task, target, *, policy, model, seed, max_steps,
                  clear_after_push=False, viewer=None, check_active=None, fusion=None):
    """Run one push or grasp on the caller's existing MuJoCo scene."""
    result={'task':task,'target':target,'success':False,'steps':0,'trace':[],'stop_reason':None}
    try: pos=camera.observe_all()
    except CubeNotVisible as e:
        result['stop_reason']=str(e)
        return result
    guarded = policy.startswith('guarded-')
    guarded_push = guarded and task == 'push'
    env.select(target, task, pos[target], clear_after_push=clear_after_push)
    camera.reset_history()
    # Nominal estimates for all methods: no ground-truth physical parameter leakage.
    state=camera.project(pos,NOMINAL_PARAMETERS); context=None
    nodes=nodes_from(pos,env); result['initial_graph']=graph(nodes)
    agent=TaskAgent(task); planner=CEM(model,3,24,2,seed,proposal_radius=RGBD_PROPOSAL_RADIUS, sequence_cost=fusion) if 'mpc' in policy else None
    if guarded_push:
        hits=corridor_blockers(nodes,target,pos[target],env.goal)
        if hits:
            result.update(stop_reason='blocked_push_corridor',blockers=hits)
            return result
    retreating = False
    settle_steps = 0
    for _ in range(max_steps):
        if check_active is not None:
            check_active()
        if viewer is not None and not viewer.is_running(): raise KeyboardInterrupt('Viewer closed')
        start=time.perf_counter()
        if retreating:
            phase = 'retreat'
            action = encode_action([*state[:2], CLEAR_Z, 0.])
        else:
            phase=agent.update(state)
            if guarded_push and phase=='push':
                hits=corridor_blockers(nodes,target,state[10:13],env.goal)
                if hits:
                    result.update(stop_reason='blocked_push_corridor',blockers=hits); break
                if settle_steps < 3 and at_goal(state[10:13], env.goal):
                    phase = 'settle'
            if phase == 'settle':
                # Hold still while physics checks that the cube stays at the goal.
                action = encode_action([*state[:3], np.mean(state[3:5])])
                settle_steps += 1
            else:
                settle_steps = 0
                if fusion is not None and planner is not None: fusion.bind(nodes,target)
                action=planner.plan(state,phase,context) if planner is not None else scripted(state,phase)
        mode='disabled'; hits=[]
        if guarded: action,mode,hits=guard(state,action,nodes,target)
        if action is None:
            result.update(stop_reason=mode,blockers=hits); break
        if planner is not None: predicted,_,_,next_context=predict_step(model,state[None],action[None],context)
        elapsed=(time.perf_counter()-start)*1000
        if viewer is not None:
            with viewer.lock(): truth,done,info=env.step(action)
            viewer.sync()
        else: truth,done,info=env.step(action)
        # Actual contact/drift checks are independent of the learned model.
        row={'phase':phase,'action':action.tolist(),'guard':mode,'blockers':hits,'info':info,'decision_ms':elapsed,'state':state.tolist()}
        result['trace'].append(row); result['steps']+=1
        if info['unsafe'] or info['extra_contacts'] or info['non_target_drift_m']>.025:
            result['stop_reason']='physical_constraint'; break
        retreating = retreating or info.get('retreat_required', False)
        try: pos=camera.observe_all()
        except CubeNotVisible as e:
            result['stop_reason']=str(e); break
        next_state=camera.project(pos,NOMINAL_PARAMETERS); nodes=nodes_from(pos,env)
        row['next_state']=next_state.tolist(); row['graph']=graph(nodes)
        if planner is not None:
            row['prediction_error_m']=float(np.linalg.norm(predicted[0,10:13]-next_state[10:13])); context=next_context
        state=next_state
        if done:
            result['success']=bool(info['success']); result['stop_reason']='success' if info['success'] else ('failure' if info['failure'] else 'timeout'); break
    if result['stop_reason'] is None: result['stop_reason']='timeout'
    return result


def mission(instruction,seed=0,domain='random',layout='lanes',policy='guarded-mpc',model=None,max_steps=100,view=False,*,goal_controller=None):
    if policy not in ('scripted','guarded-scripted','mpc','guarded-mpc'): raise ValueError('Unknown policy')
    if 'mpc' in policy and (model is None or model.observation!=RGBD_SOURCE): raise ValueError('MPC requires an RGB-D checkpoint')
    skills=parse(instruction) if goal_controller is None else None
    requested=len(skills) if skills is not None else goal_controller.requested
    guarded=policy.startswith('guarded-')
    env=MultiEnv(domain,layout,max_steps); env.reset(seed)
    camera=viewer=None; results=[]; reason=None
    try:
        camera=MultiObserver(env)
        if view:
            import mujoco.viewer
            viewer=mujoco.viewer.launch_passive(env.model,env.data)
        for index in range(len(skills) if skills is not None else goal_controller.max_skills):
            if goal_controller is not None:
                try: pos=camera.observe_all()
                except CubeNotVisible as e:
                    reason=str(e); break
                choice=goal_controller.choose(pos,nodes_from(pos,env),env.data.qpos[:3],results)
                if choice is None:
                    reason=goal_controller.reason; break
                task,target=choice
            else:
                task,target=skills[index]
            result = execute_skill(
                env, camera, task, target, policy=policy, model=model,
                seed=seed + index, max_steps=max_steps, viewer=viewer,
                clear_after_push=guarded and task == 'push' and index + 1 < requested,
            )
            results.append(result)
            if not result['success']: break
        if goal_controller is None:
            success=len(results)==len(skills) and all(x['success'] for x in results)
        else:
            success=False
            if reason is None and (not results or results[-1]['success']):
                try:
                    pos=camera.observe_all()
                    success=goal_controller.complete(pos,nodes_from(pos,env),results)
                    reason='goal_satisfied' if success else 'skill_budget_exhausted'
                except CubeNotVisible as e: reason=str(e)
            elif reason=='goal_satisfied': success=True
            elif reason is None: reason=results[-1]['stop_reason']
        report={'version':'1.5.0' if goal_controller is not None else '1.4.0','seed':seed,'domain':domain,'layout':layout,'policy':policy,'instruction':instruction,'parameter_mode':'nominal','success':success,'skills':results,'completed_skills':sum(x['success'] for x in results),'requested_skills':requested}
        if goal_controller is not None:
            report.update(goal_stop_reason=reason,planning=goal_controller.logs)
        return report
    finally:
        try:
            if viewer is not None: viewer.close()
        finally:
            if camera is not None: camera.close()


def summarize(result):
    traces=[r for skill in result['skills'] for r in skill['trace']]
    return {k:result[k] for k in ('seed','domain','layout','policy','success','completed_skills','requested_skills')} | {
        'steps':len(traces),'unsafe_steps':sum(int(r['info']['unsafe']) for r in traces),
        'extra_contact_steps':sum(bool(r['info']['extra_contacts']) for r in traces),
        'max_non_target_drift_m':max((r['info']['non_target_drift_m'] for r in traces),default=0.),
        'guard_overrides':sum(r['guard'] not in ('clear','disabled') for r in traces),
        'mean_decision_ms':float(np.mean([r['decision_ms'] for r in traces])) if traces else None,
        'stop_reason':result['skills'][-1]['stop_reason'] if result['skills'] else None}


def benchmark(model,episodes,seed,out):
    if episodes<1: raise ValueError('Positive episodes required')
    rows=[]
    for domain in ('random','ood'):
        for layout in ('lanes','blocked'):
            for policy in ('scripted','guarded-scripted','mpc','guarded-mpc'):
                for i in range(episodes):
                    result=mission('push orange; push green; grasp green',seed+i,domain,layout,policy,model if 'mpc' in policy else None)
                    rows.append(summarize(result))
    groups=[]
    for key in sorted({(r['domain'],r['layout'],r['policy']) for r in rows}):
        rs=[r for r in rows if (r['domain'],r['layout'],r['policy'])==key]
        groups.append(dict(zip(('domain','layout','policy'),key))|{'n':len(rs),'successes':sum(r['success'] for r in rs),'blocked_corridor':sum(r['stop_reason']=='blocked_push_corridor' for r in rs),'unsafe_steps':sum(r['unsafe_steps'] for r in rs),'extra_contact_steps':sum(r['extra_contact_steps'] for r in rs),'mean_completed_skills':float(np.mean([r['completed_skills'] for r in rs])),'mean_steps':float(np.mean([r['steps'] for r in rs]))})
    report={'seed':seed,'episodes_per_group':episodes,'groups':groups,'rows':rows,'note':'Blocked layout is an obstruction-rejection test, not a success-rate target.'}; save_json(out,report);return report


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('run'); a.add_argument('instruction'); a.add_argument('--domain',choices=['nominal','random','ood'],default='random'); a.add_argument('--layout',choices=['lanes','blocked'],default='lanes'); a.add_argument('--policy',choices=['scripted','guarded-scripted','mpc','guarded-mpc'],default='guarded-mpc'); a.add_argument('--view',action='store_true');a.add_argument('--max-steps',type=int,default=100)
    b=sub.add_parser('benchmark');b.add_argument('--episodes',type=int,default=2)
    v=sub.add_parser('verify',help='Run nominal three-skill mission and blocked-corridor acceptance')
    for c in (a,b,v):
        c.add_argument('--model',default=DEFAULT_MODEL); c.add_argument('--seed',type=int,default=300000); c.add_argument('--out',required=True)
    args=p.parse_args(argv)
    model=None
    if args.cmd in ('benchmark','verify') or 'mpc' in args.policy:
        import torch
        from .model import load_model
        torch.set_num_threads(1); model=load_model(args.model)
    if args.cmd=='run':
        result=mission(args.instruction,args.seed,args.domain,args.layout,args.policy,model,args.max_steps,args.view)
        if model is not None: result['model_sha256']=hashlib.sha256(Path(args.model).read_bytes()).hexdigest()
        save_json(args.out,result);print(json.dumps(summarize(result),indent=2));return 0 if result['success'] else 2
    if args.cmd=='verify':
        rows=[]
        for policy in ('guarded-scripted','guarded-mpc'):
            for layout in ('lanes','blocked'):
                r=mission('push orange; push green; grasp green',args.seed,'nominal',layout,policy,model if 'mpc' in policy else None)
                row=summarize(r)
                clean=row['unsafe_steps']==0 and row['extra_contact_steps']==0 and row['max_non_target_drift_m']<=.025
                row['pass']=bool(clean and (r['success'] if layout=='lanes' else (row['stop_reason']=='blocked_push_corridor' and row['steps']==0)))
                rows.append(row)
        report={'rows':rows,'all_gates_passed':all(r['pass'] for r in rows),'model_sha256':hashlib.sha256(Path(args.model).read_bytes()).hexdigest()}
        save_json(args.out,report);print(json.dumps(report,indent=2));return 0 if report['all_gates_passed'] else 2
    report=benchmark(model,args.episodes,args.seed,args.out)
    report['model_sha256']=hashlib.sha256(Path(args.model).read_bytes()).hexdigest();save_json(args.out,report)
    print(json.dumps(report['groups'],indent=2));return 0

if __name__=='__main__':
    raise SystemExit(main())
