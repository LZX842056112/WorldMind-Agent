"""Goal-driven runtime for the existing mixed MuJoCo workcell.
Only register skills that have an actual workcell implementation.
"""
from dataclasses import dataclass
import re
import math
from itertools import permutations
from ..spec import at_goal

@dataclass(frozen=True)
class Skill:
    name: str
    target: str
    goal: str
    controller: str

    def precondition(self, state, missing):
        if self.name=="push" and state["goals"]["stack green orange"]: return False
        if self.name=="stack" and "at orange" in missing: return False
        return True

    def verify(self, state):
        return bool(state["goals"][self.goal])

    def execute(self, workcell, index):
        return workcell.perform(self.name, self.target, index)

SKILLS = {s.goal:s for s in (
    Skill('push','orange','at orange','gru-mpc'),
    Skill('stack','green','stack green orange','gru-mpc + rule placement'),
    Skill('sort','fruit_apple','sort apple','rule + weld'),
    Skill('sort','fruit_plum','sort plum','rule + weld'),
)}
ALIASES = {'到达橙色':'at orange','堆叠绿色到橙色':'stack green orange','分拣苹果':'sort apple','分拣李子':'sort plum'}

def parse_goals(text):
    text=text.strip()
    if text.lower().startswith('goal:'): text=text[5:]
    elif text.startswith('目标：'): text=text[3:]
    goals=tuple(ALIASES.get(x.strip(),x.strip().lower()) for x in re.split('[;；]',text))
    if not goals or len(set(goals))!=len(goals) or any(x not in SKILLS for x in goals):
        raise ValueError('Use goal: at orange; stack green orange; sort apple; sort plum')
    return tuple(sorted(goals))

def is_goal_request(text):
    return text.strip().lower().startswith('goal:') or text.strip().startswith('目标：')

def snapshot(w):
    e=w.env
    return {'positions_m':{n:e.position(n).tolist() for n in e.ids},
            'hand_m':e.data.qpos[:3].tolist(),
            'destinations_m':{'at orange':e.goals['orange'].tolist(),'stack green orange':e.position('orange').tolist(),'sort apple':[.25,.09,.23],'sort plum':[.25,.205,.23]},
            'goals':{'at orange':at_goal(e.position('orange'),e.goals['orange']),
                'stack green orange':w._stacked(), 'sort apple':w._in_bin('fruit_apple','apple'),
                'sort plum':w._in_bin('fruit_plum','plum')}, 'source':'simulator_state_for_verification'}

def plan(goals, state):
    """Choose next feasible skill, with support dependency and travel cost.
    Never push a support under an already stacked cube. Fail closed.
    """
    missing=set(goals)-{k for k,v in state['goals'].items() if v}
    if not missing: return []
    if 'at orange' in missing and state['goals']['stack green orange']:
        raise ValueError('Cannot push an occupied support')
    # Four registered skills: enumerate complete goal permutations, not unbounded search.
    options=[]
    for order in permutations(sorted(missing)):
        if 'at orange' in order and 'stack green orange' in order and order.index('at orange')>order.index('stack green orange'):continue
        hand=state['hand_m']; cost=0.
        for g in order:
            skill=SKILLS[g];p=state['positions_m'][skill.target]
            dest=state.get('destinations_m',{}).get(g,p)
            if g=='stack green orange' and 'at orange' in missing:dest=state.get('destinations_m',{}).get('at orange',dest)
            cost+=math.dist(hand,p)+math.dist(p,dest);hand=dest
        if SKILLS[order[0]].precondition(state,missing):options.append((cost,order))
    return list(min(options)[1]) if options else []

def run_goals(text, seed=42, *, on_stage=None, check_active=None, factory=None, fusion=None):
    goals=parse_goals(text)
    if not 0<=seed<2**32: raise ValueError('Invalid seed')
    if factory is None:
        from ..workcell import Workcell
        factory=Workcell
    w=factory(seed,check_active); skills=[]; planning=[]; reason=None
    if fusion is not None: w.fusion=fusion
    try:
        if on_stage: on_stage(None,w.camera.jpeg())
        for i in range(len(goals)):
            if check_active: check_active()
            state=snapshot(w)
            try: choices=plan(goals,state)
            except ValueError as e: reason=str(e); break
            planning.append({'state':state,'candidates':choices})
            if not choices:
                if not all(state["goals"][g] for g in goals): reason="no_feasible_goal_plan"
                break
            k=SKILLS[choices[0]]
            r=k.execute(w,i); r['goal']=k.goal; r['controller']=k.controller
            skills.append(r)
            if on_stage: on_stage(r,w.camera.jpeg())
            if not r['success']: reason=r.get('stop_reason') or 'skill_failed'; break
            if not k.verify(snapshot(w)): reason='verification_failed'; break
        state=snapshot(w); checks={g:state['goals'][g] for g in goals}
        trace=[t for s in skills for t in s['trace']]
        unsafe=sum(bool(t['info']['unsafe']) for t in trace)
        extra=sum(bool(t['info']['extra_contacts']) for t in trace)
        drift=max((float(t['info'].get('non_target_drift_m',0)) for t in trace),default=0.)
        return {'version':'3.0.0-rc1','seed':seed,'scene':'mixed_workcell','success':reason is None and all(checks.values()) and not unsafe and not extra and drift<=.025,
                'goals':checks,'skills':skills,'planning':planning,'positions_m':state['positions_m'],'stop_reason':reason,'sim_time_s':float(w.env.data.time),
                'experimental_fusion':fusion is not None,'fusion_calls':fusion.calls if fusion is not None else 0,'unsafe_steps':unsafe,'extra_contact_steps':extra,'max_non_target_drift_m':drift,'observation_provenance':'RGB-D cubes; known simulator fruit attributes; simulator verification'}
    finally: w.camera.close()
