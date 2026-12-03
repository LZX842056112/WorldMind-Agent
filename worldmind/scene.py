"""Small, explicit scene graph and deterministic language subset (no MuJoCo dependency)."""
from dataclasses import dataclass
import re
import numpy as np
from .spec import encode_action, decode_action

OBJECTS = ('orange', 'green')
HALF = .025
HAND_RADIUS = .075
CLEAR_Z = .23

@dataclass(frozen=True)
class Node:
    name: str
    position: tuple
    radius: float
    top: float
    kind: str = 'cube'

    def __post_init__(self):
        if len(self.position) != 3 or not np.isfinite(self.position).all() or not np.isfinite([self.radius,self.top]).all() or self.radius <= 0:
            raise ValueError('Invalid node geometry')


def graph(nodes):
    nodes = list(nodes)
    if len({n.name for n in nodes}) != len(nodes):
        raise ValueError('Duplicate node IDs')
    edges = []
    for a in nodes:
        for b in nodes:
            if a.name == b.name: continue
            delta = np.asarray(a.position)-b.position
            distance = float(np.linalg.norm(delta))
            rel = []
            for idx, positive, negative in [(0,'positive_x_of','negative_x_of'),(1,'positive_y_of','negative_y_of'),(2,'above','below')]:
                if delta[idx] > .02: rel.append(positive)
                elif delta[idx] < -.02: rel.append(negative)
            if distance < .15: rel.append('near')
            edges.append({'source':a.name,'target':b.name,'distance_m':distance,'relations':rel})
    return {'nodes':[{'id':n.name,'position_m':list(n.position),'radius_m':n.radius,'top_m':n.top,'kind':n.kind} for n in nodes],'edges':edges}


def parse(instruction):
    """Strict grammar. A grasp is terminal; no unimplemented release/stack."""
    chunks = re.split(r'[;；]', instruction.strip())
    skills = []
    for c in chunks:
        m = re.fullmatch(r'(push|grasp)\s+(orange|green)',c.strip().lower())
        if m:
            skills.append(m.groups()); continue
        m = re.fullmatch(r'(推动|抓取)(橙色|绿色)(?:立方体)?',c.strip())
        if not m: raise ValueError('Use push orange; push green; grasp green (grasp must be last)')
        skills.append(({'推动':'push','抓取':'grasp'}[m[1]], {'橙色':'orange','绿色':'green'}[m[2]]))
    if not 1 <= len(skills) <= 4 or any(t=='grasp' for t,_ in skills[:-1]):
        raise ValueError('Use 1–4 skills; grasp must be last')
    return skills


def segment_distance(p,q,c):
    p,q,c = map(lambda x: np.asarray(x,dtype=float), (p,q,c))
    d=q-p; length=float(d@d)
    t=np.clip(float((c-p)@d)/length,0,1) if length>1e-12 else 0.
    return float(np.linalg.norm(p+t*d-c))


def blockers(nodes,target,start,end,radius=HAND_RADIUS):
    """Conservative swept XY disk with vertical clearance. No collision guarantee."""
    return [n.name for n in nodes if n.name!=target and n.kind!='goal'
            and min(start[2],end[2])-.027 <= n.top+.006
            and segment_distance(start[:2],end[:2],n.position[:2]) <= radius+n.radius+.006]


def guard(state,action,nodes,target):
    """Lift before lateral transfer; refuse a blocked descent or push."""
    current=np.asarray(state[:3],dtype=float); desired=decode_action(action)
    hits=blockers(nodes,target,current,desired[:3])
    if not hits: return action,'clear',[]
    # Do not descend into a blocker. Lifting vertically is only allowed when
    # the starting footprint is clear; existing overlap must stop.
    if blockers(nodes,target,current,current): return None,'blocked_at_start',hits
    if desired[2] < .10 and current[2] < .10:
        return None,'blocked_low_motion',hits
    if current[2] < CLEAR_Z-.012:
        return encode_action([*current[:2],CLEAR_Z,desired[3]]),'lift_clearance',hits
    if np.linalg.norm(current[:2]-desired[:2])>.018:
        return encode_action([*desired[:2],CLEAR_Z,desired[3]]),'transfer_clearance',hits
    return None,'blocked_descent',hits


def corridor_blockers(nodes,target,start,goal):
    """A cube cannot be pushed through the swept volume of another object."""
    return blockers(nodes,target,start,goal,radius=HALF*2**.5)
