"""Uncertainty-based acquisition schedule using observed model disagreements.
Validation and test remain fixed; do not select on holdout results.
"""
import math
import numpy as np
import torch
from ..curriculum import ARMS

def choose(rows,arms=ARMS):
    if not arms:raise ValueError('Empty curriculum')
    options=[]
    for arm in arms:
        rs=[r for r in rows if tuple(r['arm'])==tuple(arm)]
        n=len(rs); u=[r['uncertainty_m'] for r in rs if r.get('uncertainty_m') is not None]
        if any(not math.isfinite(x) or x<0 for x in u):raise ValueError('Invalid uncertainty')
        score=(sum(not r['accepted'] for r in rs)+1)/(n+2)+math.sqrt(2*math.log(len(rows)+2)/(n+1))+(min(float(np.mean(u))/.05,3.) if u else 0.)
        options.append((n==0,score,arm))
    return max(options,key=lambda x:(x[0],x[1]))[2]

@torch.no_grad()
def disagreement(mission,scorer):
    import torch
    from .data import frame
    errors=[]
    for skill in mission['skills']:
        prev=skill.get('initial_graph')
        for row in skill['trace']:
            if prev is None or not all(k in row for k in ('graph','state','action','next_state')):break
            ids,p,f,m=frame(prev,row['state'][:3]);i=ids.index(skill['target']);a=torch.tensor([[row['action']]],dtype=torch.float32)
            gp,_=scorer.graph(dict(pos=torch.tensor(p)[None],features=torch.tensor(f)[None],mask=torch.ones(1,len(ids),dtype=torch.bool),moving=torch.tensor(m)[None],focus=torch.tensor([[float(j==i) for j in range(len(ids))]]),a=a))
            rp,_=scorer.rssm.imagine(torch.tensor([row['state']],dtype=torch.float32),a)
            errors.append(float((gp[0,0,i]-rp[0,0,10:13]).norm()));prev=row['graph']
    return float(np.mean(errors)) if errors else None

def collect(out,candidates,episodes=24,seed=900000,model=None):
    from ..hierarchy import run_goal
    from ..multi import DEFAULT_MODEL
    from ..curriculum import accepted
    from ..continual import digest
    from .fusion import FusionScorer
    from .research import write
    from ..model import load_model
    import torch
    from pathlib import Path
    if Path(out).exists():raise FileExistsError(out)
    if episodes<1 or not 900000<=seed<1000000 or seed+episodes>1000000:raise ValueError('Reserve training seeds 900000..999999')
    scorer=FusionScorer(candidates);rows=[];missions=[];model=model or DEFAULT_MODEL
    torch.set_num_threads(1); controller=load_model(model)
    for i in range(episodes):
        arm=choose(rows);domain,layout,goal=arm
        # Same existing physical goal executor and accepted() rules as V2.0.
        m=run_goal(goal,model=controller,domain=domain,layout=layout,seed=seed+i)
        rows.append({'arm':list(arm),'accepted':accepted(m),'uncertainty_m':disagreement(m,scorer),'seed':seed+i});missions.append(m)
    result={'kind':'v2_physical_collection','role':'train','model_sha256':digest(model),'max_steps':100,'missions':missions,'schedule':rows,'selection':'disagreement+failure+coverage'}
    write(out,result);return result
