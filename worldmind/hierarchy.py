"""V1.5: goal predicates, skill-level transition model and bounded beam search.

The high-level model uses explicit geometric effects. Optional statistics are
fitted to real multi-object mission records; no simulator oracle is queried in
search. The low-level controller remains the V1.3 GRU + CEM/MPC.
"""
from dataclasses import dataclass
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from .scene import OBJECTS, Node, corridor_blockers
from .multi import mission, summarize, DEFAULT_MODEL
from .run import save_json
from .spec import at_goal


@dataclass(frozen=True)
class Goal:
    at: tuple
    hold: str | None = None


def parse_goal(text):
    """Controlled goal grammar; unlike V1.4, clauses do not specify order."""
    at=[]; hold=None
    for clause in re.split('[;；]',text.strip()):
        c=clause.strip().lower()
        m=re.fullmatch(r'(at|hold) (orange|green)',c)
        if m: kind,target=m.groups()
        else:
            m=re.fullmatch(r'(到达|持有)(橙色|绿色)(?:立方体)?',c)
            if not m: raise ValueError('Use at orange; at green; hold green, or 到达橙色；到达绿色；持有绿色')
            kind={'到达':'at','持有':'hold'}[m[1]];target={'橙色':'orange','绿色':'green'}[m[2]]
        if kind=='at':
            if target in at: raise ValueError('Duplicate goal')
            at.append(target)
        else:
            if hold is not None: raise ValueError('Only one terminal hold goal is supported')
            hold=target
    return Goal(tuple(sorted(at)),hold)


@dataclass(frozen=True)
class State:
    nodes: tuple
    hand: tuple
    held: str | None = None

    def node(self,name): return next(n for n in self.nodes if n.name==name)
    def satisfied(self,goal):
        return all(at_goal(self.node(n).position,self.node(n+'_goal').position,self.held==n) for n in goal.at) and (goal.hold is None or self.held==goal.hold)


class SkillModel:
    """Analytic effects plus optional empirical Bernoulli/cost estimates.

    No estimate is treated as a guarantee. Pool across physical domains;
    use only task and target identity, not hidden mass/friction or domain label.
    """
    def __init__(self,stats=None): self.stats=stats or {}

    def predict(self,state,skill):
        task,target=skill; obj=state.node(target); goal=state.node(target+'_goal')
        if state.held is not None: return None
        if task=='push':
            if corridor_blockers(state.nodes,target,obj.position,goal.position): return None
            p=tuple(goal.position); hand=(p[0]-.05,p[1],.032); held=None
        elif task=='grasp':
            p=(*obj.position[:2],.17); hand=(*p[:2],.205); held=target
            # Conservative check of vertical grasp footprint (same geometric
            # abstraction as V1.4). Do not predict a grasp through a blocker.
            from .scene import blockers
            if blockers(state.nodes,target,(*p[:2],.23),(*p[:2],.032)): return None
        else: raise ValueError('Unknown skill')
        nodes=tuple(Node(n.name,p,n.radius,p[2]+.025,n.kind) if n.name==target else n for n in state.nodes)
        travel=float(np.linalg.norm(np.asarray(state.hand)-obj.position))
        default=20. if task=='push' else 30.
        row=self.stats.get(task+':'+target,{})
        count=row.get('n',0)
        # Beta(1,1) smoothing; abstain from empirical estimates with <3 trials.
        prob=(row['successes']+1)/(count+2) if count>=3 else .5
        steps=float(row['mean_steps']) if count>=3 else default
        cost=steps+30*(1-prob)+20*travel
        return State(nodes,hand,held),{'cost':cost,'success_estimate':prob,'support':count,'source':'empirical' if count>=3 else 'heuristic','predicted_position_m':list(p)}


def search(state,goal,model,beam=8,budget=4):
    """Finite beam search over skill effects; require a complete goal path."""
    if beam<1 or budget<0: raise ValueError('Invalid search limits')
    frontier=[(0.,(),state,[])]; solutions=[]; expanded=0
    for depth in range(budget+1):
        next_frontier=[]
        for cost,path,s,details in frontier:
            if s.satisfied(goal): solutions.append((cost,path,details)); continue
            if depth==budget or s.held is not None: continue
            unmet=[n for n in goal.at if not at_goal(s.node(n).position,s.node(n+'_goal').position)]
            # Grasp is terminal until a release/place skill exists.
            actions=[('push',n) for n in unmet] if unmet else ([('grasp',goal.hold)] if goal.hold else [])
            for skill in actions:
                expanded+=1; prediction=model.predict(s,skill)
                if prediction is None: continue
                ns,meta=prediction
                next_frontier.append((cost+meta['cost'],path+(skill,),ns,details+[{'skill':list(skill),**meta}]))
        frontier=sorted(next_frontier,key=lambda x:(x[0],x[1]))[:beam]
    if not solutions: return {'plan':None,'expanded':expanded,'reason':'no_feasible_goal_plan'}
    cost,path,details=min(solutions,key=lambda x:(x[0],x[1]))
    return {'plan':[list(x) for x in path],'predictions':details,'cost':cost,'expanded':expanded,'reason':'goal_satisfied' if not path else 'plan_found'}


class Controller:
    def __init__(self,goal,model=None,beam=8,max_skills=4):
        if not 1<=max_skills<=12 or beam<1: raise ValueError('Invalid planning budget')
        self.goal=goal; self.model=model or SkillModel();self.beam=beam;self.max_skills=max_skills
        self.requested=len(goal.at)+int(goal.hold is not None);self.logs=[];self.reason=None

    def state(self,pos,nodes,hand,results):
        held=next((r['target'] for r in reversed(results) if r['task']=='grasp' and r['success']),None)
        return State(tuple(nodes),tuple(map(float,hand)),held)

    def complete(self,pos,nodes,results):
        return self.state(pos,nodes,(0,0,0),results).satisfied(self.goal)

    def choose(self,pos,nodes,hand,results):
        state=self.state(pos,nodes,hand,results)
        report=search(state,self.goal,self.model,self.beam,self.max_skills-len(results))
        self.logs.append({'after_skills':len(results),'observed_positions_m':{n:list(map(float,p)) for n,p in pos.items()},**report})
        self.reason=report['reason']
        return tuple(report['plan'][0]) if report['plan'] else None


def run_goal(text,seed=0,domain='random',layout='lanes',policy='guarded-mpc',model=None,skill_model=None,max_steps=100,beam=8,max_skills=4,view=False):
    if policy not in ('guarded-mpc','guarded-scripted'): raise ValueError('Hierarchy requires guarded control')
    goal=parse_goal(text); controller=Controller(goal,skill_model,beam,max_skills)
    return mission(text,seed,domain,layout,policy,model,max_steps,view,goal_controller=controller)


def collect(model,episodes,seed,policy='guarded-mpc',max_steps=100):
    if episodes<1: raise ValueError('Positive episodes required')
    rows=[]
    for domain in ('random','ood'):
        for task in ('push','grasp'):
            for target in OBJECTS:
                for i in range(episodes):
                    r=mission(f'{task} {target}',seed+i,domain,'lanes',policy,model,max_steps)
                    s=r['skills'][0]; summary=summarize(r)
                    rows.append({'task':task,'target':target,'seed':seed+i,'domain':domain,'policy':policy,'success':s['success'],'steps':s['steps'],'unsafe_steps':summary['unsafe_steps'],'extra_contact_steps':summary['extra_contact_steps'],'stop_reason':s['stop_reason']})
    return rows


def fit(rows):
    """Fit only actual trials from a dedicated collection file, not test reports."""
    stats={}; seen=set()
    for r in rows:
        key=(r['domain'],r['seed'],r['task'],r['target'],r['policy'])
        if key in seen: raise ValueError('Duplicate trial')
        seen.add(key)
        if r['task'] not in ('push','grasp') or r['target'] not in OBJECTS or type(r['success']) is not bool or not isinstance(r['steps'],int) or r['steps']<0: raise ValueError('Invalid trial')
        if r['success'] and r['steps']==0: raise ValueError('Invalid zero-step success')
        k=r['task']+':'+r['target']; stats.setdefault(k,[]).append(r)
    return {k:{'n':len(v),'successes':sum(r['success'] and not r['unsafe_steps'] and not r['extra_contact_steps'] for r in v),'mean_steps':float(np.mean([r['steps'] for r in v]))} for k,v in stats.items()}


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def final_goal_from_trace(result,goal):
    """Check final predicates in the same observations for fixed-order execution."""
    if not result['success'] or not result['skills']: return False
    last=result['skills'][-1]; traces=last['trace']
    if not traces or 'graph' not in traces[-1]: return False
    nodes=tuple(Node(n['id'],tuple(n['position_m']),n['radius_m'],n['top_m'],n['kind']) for n in traces[-1]['graph']['nodes'])
    held=last['target'] if last['task']=='grasp' and last['success'] else None
    return State(nodes,(0.,0.,0.),held).satisfied(goal)


def compare(model,skill_model,episodes,seed,max_steps=100):
    if episodes<1: raise ValueError('Positive episodes required')
    rows=[]
    methods=('fixed','hierarchy','hierarchy-fitted') if skill_model.stats else ('fixed','hierarchy')
    for domain in ('random','ood'):
        for layout in ('lanes','blocked'):
            for i in range(episodes):
                for method in methods:
                    if method=='fixed': r=mission('push orange; push green; grasp green',seed+i,domain,layout,'guarded-mpc',model,max_steps)
                    else: r=run_goal('at orange; at green; hold green',seed+i,domain,layout,'guarded-mpc',model,skill_model if method=='hierarchy-fitted' else SkillModel(),max_steps)
                    row=summarize(r);row.update(method=method,skill_execution_success=row['success'],goal_stop_reason=r.get('goal_stop_reason'),planning_calls=len(r.get('planning',[])))
                    if method=='fixed': row['success']=final_goal_from_trace(r,parse_goal('at orange; at green; hold green'))
                    rows.append(row)
    groups=[]
    for domain in ('random','ood'):
        for layout in ('lanes','blocked'):
            for method in methods:
                rs=[r for r in rows if (r['domain'],r['layout'],r['method'])==(domain,layout,method)]
                groups.append({'domain':domain,'layout':layout,'method':method,'n':len(rs),'successes':sum(r['success'] for r in rs),'steps':sum(r['steps'] for r in rs),'unsafe_steps':sum(r['unsafe_steps'] for r in rs),'extra_contact_steps':sum(r['extra_contact_steps'] for r in rs),'max_non_target_drift_m':max(r['max_non_target_drift_m'] for r in rs),'zero_step_refusals':sum(not r['success'] and r['steps']==0 for r in rs)})
    return {'groups':groups,'rows':rows,'seed':seed,'episodes_per_group':episodes,'note':'Both methods require final RGB-D goal predicates and successful terminal grasp. Blocked is a refusal test.'}


def verify(model,skill_model,seed,max_steps):
    rows=[]
    for layout,goal in (('lanes','at orange; at green; hold green'),('blocked','at orange; at green; hold green'),('blocked','at green')):
        r=run_goal(goal,seed,'nominal',layout,'guarded-mpc',model,skill_model,max_steps)
        row=summarize(r);row.update(goal=goal,goal_stop_reason=r['goal_stop_reason'])
        clean=row['unsafe_steps']==0 and row['extra_contact_steps']==0 and row['max_non_target_drift_m']<=.025
        refusal=layout=='blocked' and 'at orange' in goal
        row['pass']=bool(clean and (not r['success'] and row['steps']==0 and r['goal_stop_reason']=='no_feasible_goal_plan' if refusal else r['success']))
        rows.append(row)
    return {'rows':rows,'all_gates_passed':all(r['pass'] for r in rows),'seed':seed}


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    a=sub.add_parser('run');a.add_argument('goal');a.add_argument('--domain',choices=['nominal','random','ood'],default='nominal');a.add_argument('--layout',choices=['lanes','blocked'],default='lanes');a.add_argument('--view',action='store_true');a.add_argument('--beam',type=int,default=8);a.add_argument('--max-skills',type=int,default=4)
    c=sub.add_parser('collect');c.add_argument('--episodes',type=int,default=4)
    b=sub.add_parser('benchmark');b.add_argument('--episodes',type=int,default=2)
    v=sub.add_parser('verify')
    d=sub.add_parser('plan',help='Plan from a saved scene snapshot; no MuJoCo required');d.add_argument('goal');d.add_argument('--scene',required=True);d.add_argument('--out',required=True);d.add_argument('--beam',type=int,default=8);d.add_argument('--max-skills',type=int,default=4)
    f=sub.add_parser('fit');f.add_argument('--data',required=True);f.add_argument('--out',required=True)
    for q in (a,c,b,v):
        q.add_argument('--model',default=DEFAULT_MODEL);q.add_argument('--seed',type=int,default=400000);q.add_argument('--out',required=True);q.add_argument('--max-steps',type=int,default=100)
    for q in (a,c): q.add_argument('--policy',choices=['guarded-scripted','guarded-mpc'],default='guarded-mpc')
    for q in (a,b,v): q.add_argument('--skill-model')
    args=p.parse_args(argv)
    if args.cmd=='plan':
        raw=json.loads(Path(args.scene).read_text(encoding='utf-8')); nodes=tuple(Node(n['id'],tuple(n['position_m']),n['radius_m'],n['top_m'],n['kind']) for n in raw['nodes']); hand=tuple(raw['hand_m'])
        if len(hand)!=3 or not np.isfinite(hand).all() or len({n.name for n in nodes})!=len(nodes) or not set(OBJECTS+tuple(n+'_goal' for n in OBJECTS))<={n.name for n in nodes}: raise ValueError('Invalid scene snapshot')
        result=search(State(nodes,hand),parse_goal(args.goal),SkillModel(),args.beam,args.max_skills);save_json(args.out,result);print(json.dumps(result,indent=2,ensure_ascii=False));return 2 if result['plan'] is None else 0
    if args.cmd=='fit':
        data=json.loads(Path(args.data).read_text(encoding='utf-8'))
        if data['kind']!='v15_physics_collection' or not data['rows']: raise ValueError('Require nonempty dedicated collection')
        result={'kind':'v15_skill_statistics','stats':fit(data['rows']),'data_sha256':sha(args.data),'model_sha256':data['model_sha256'],'policy':data['policy'],'seed':data['seed'],'episodes':data['episodes'],'max_steps':data['max_steps']}
        save_json(args.out,result);print(json.dumps(result,indent=2));return 0
    model=None; model_hash=None; policy=getattr(args,'policy','guarded-mpc')
    if policy=='guarded-mpc':
        import torch
        from .model import load_model
        torch.set_num_threads(1);model=load_model(args.model);model_hash=sha(args.model)
    sm=SkillModel()
    if getattr(args,'skill_model',None):
        record=json.loads(Path(args.skill_model).read_text(encoding='utf-8'))
        if record['kind']!='v15_skill_statistics' or record['model_sha256']!=model_hash or record['policy']!=policy or record['max_steps']!=args.max_steps: raise ValueError('Skill statistics must match controller, checkpoint and step budget')
        if args.cmd=='benchmark' and max(args.seed,record['seed'])<min(args.seed+args.episodes,record['seed']+record['episodes']): raise ValueError('Training/test seeds overlap')
        sm=SkillModel(record['stats'])
    if args.cmd=='collect':
        result={'kind':'v15_physics_collection','rows':collect(model,args.episodes,args.seed,policy,args.max_steps),'model_sha256':model_hash,'policy':policy,'seed':args.seed,'episodes':args.episodes,'max_steps':args.max_steps}
    elif args.cmd=='run': result=run_goal(args.goal,args.seed,args.domain,args.layout,policy,model,sm,args.max_steps,args.beam,args.max_skills,args.view)
    elif args.cmd=='verify': result=verify(model,sm,args.seed,args.max_steps)
    else: result=compare(model,sm,args.episodes,args.seed,args.max_steps)
    result['model_sha256']=model_hash
    if getattr(args,'skill_model',None): result['skill_model_sha256']=sha(args.skill_model)
    save_json(args.out,result)
    print(json.dumps((summarize(result)|{'goal_stop_reason':result['goal_stop_reason'],'planning':result['planning']}) if args.cmd=='run' else result.get('groups',{'rows':len(result.get('rows',[]))}),indent=2,ensure_ascii=False))
    return 2 if (args.cmd=='run' and not result['success']) or (args.cmd=='verify' and not result['all_gates_passed']) else 0

if __name__=='__main__': raise SystemExit(main())
