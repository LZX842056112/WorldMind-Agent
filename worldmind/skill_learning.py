"""V1.6 context-based skill costs and discovery of observed compositions."""
from collections import defaultdict
import numpy as np
from .hierarchy import SkillModel
from .scene import Node, OBJECTS

def features(nodes,hand,target):
    by={n.name:n for n in nodes}; p=np.asarray(by[target].position); g=np.asarray(by[target+'_goal'].position)
    other=next(n for n in OBJECTS if n!=target)
    return np.asarray([np.linalg.norm(p-np.asarray(hand)),np.linalg.norm(p[:2]-g[:2]),np.linalg.norm(p-np.asarray(by[other].position)),np.linalg.norm(p-np.asarray(by['obstacle'].position))])

def clean(s):
    return bool(s['success'] and s['trace'] and all(not r['info']['unsafe'] and not r['info']['extra_contacts'] and r['info']['non_target_drift_m']<=.025 for r in s['trace']))

def learn(missions):
    rows=[]; macros=defaultdict(set); seen=set()
    for m in missions:
        key=(m['seed'],m['domain'],m['layout'],m['instruction'],m['policy'])
        if key in seen: raise ValueError('Duplicate mission')
        seen.add(key); seq=[]
        for s in m['skills']:
            if s.get('initial_graph') and s['trace']:
                nodes=[Node(n['id'],tuple(n['position_m']),n['radius_m'],n['top_m'],n['kind']) for n in s['initial_graph']['nodes']]
                rows.append({'skill':[s['task'],s['target']],'features':features(nodes,s['trace'][0]['state'][:3],s['target']).tolist(),'success':clean(s),'steps':s['steps'],'seed':m['seed']})
            if clean(s):seq.append((s['task'],s['target']))
            else:break
        for start in range(len(seq)):
            for end in range(start+2,len(seq)+1):macros[tuple(seq[start:end])].add(m['seed'])
    return {'rows':rows,'macros':[{'skills':[list(s) for s in k],'distinct_seeds':len(v)} for k,v in sorted(macros.items()) if len(v)>=3]}

class ContextSkillModel(SkillModel):
    def __init__(self,rows): super().__init__();self.rows=rows
    def predict(self,state,skill):
        prediction=super().predict(state,skill)
        if prediction is None:return None
        ns,meta=prediction;f=features(state.nodes,state.hand,skill[1]);candidates=[]
        for r in self.rows:
            if tuple(r['skill'])==tuple(skill):
                distance=float(np.linalg.norm((f-r['features'])/.10))
                if distance<=1.5:candidates.append((distance,r))
        selected={}
        for d,r in sorted(candidates,key=lambda x:x[0]):selected.setdefault(r['seed'],(d,r))
        near=list(selected.values())[:8]
        if len(near)>=3:
            w=np.asarray([np.exp(-d*d/2) for d,r in near]);prob=(1+sum(v*r['success'] for v,(_,r) in zip(w,near)))/(2+w.sum());steps=float(np.average([r['steps'] for _,r in near],weights=w));meta.update(cost=steps+30*(1-prob)+20*f[0],success_estimate=float(prob),support=len(near),source='contextual')
        return ns,meta
