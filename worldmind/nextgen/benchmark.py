"""Paired simulation evaluation and reproducible baseline diagnostics."""
import math
import numpy as np
import torch
from .runtime import run_goals
from .research import load
from .fusion import FusionScorer
from .data import batch,split_files
from ..continual import digest
from ..model import load_model
from ..planning import predict_step

GOALS=('goal: at orange; stack green orange; sort apple; sort plum','goal: sort plum; sort apple','goal: at orange; stack green orange')

def wilson(k,n):
    if not n:return [0.,1.]
    z=1.96;p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;w=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return [max(0.,c-w),min(1.,c+w)]

def paired(seed=1200000,episodes=2,candidates=None):
    if episodes<1 or seed<1200000 or seed+episodes*len(GOALS)>1300000:raise ValueError('Use reserved physical benchmark seeds >=1200000')
    rows=[]
    for i in range(episodes):
        for j,goal in enumerate(GOALS):
            key=seed+i*len(GOALS)+j
            for mode in (('gru','fusion') if candidates else ('gru',)):
                scorer=FusionScorer(candidates) if mode=='fusion' else None
                r=run_goals(goal,key,fusion=scorer);rows.append({'goal':goal,'seed':key,'mode':mode,'report':r})
    summaries={}
    for mode in sorted({r['mode'] for r in rows}):
        rr=[r['report'] for r in rows if r['mode']==mode];n=len(rr);k=sum(r['success'] for r in rr);lat=[t['decision_ms'] for r in rr for s in r['skills'] for t in s['trace'] if 'decision_ms' in t]
        summaries[mode]={'n':n,'successes':k,'wilson95':wilson(k,n),'unsafe_steps':sum(r['unsafe_steps'] for r in rr),'extra_contact_steps':sum(r['extra_contact_steps'] for r in rr),'steps':sum(sum(s['steps'] for s in r['skills']) for r in rr),'decision_p50_ms':float(np.percentile(lat,50)) if lat else None,'decision_p95_ms':float(np.percentile(lat,95)) if lat else None,'fusion_calls':sum(r['fusion_calls'] for r in rr)}
    discordance=None
    if candidates:
        a={(r['seed'],r['goal']):r['report']['success'] for r in rows if r['mode']=='gru'};b={(r['seed'],r['goal']):r['report']['success'] for r in rows if r['mode']=='fusion'};discordance={'gains':sum(not a[k] and b[k] for k in a),'losses':sum(a[k] and not b[k] for k in a)}
    return {'rows':rows,'summary':summaries,'paired_discordance':discordance,'deployment_authorized':False}

@torch.no_grad()
def baseline(paths,candidates,base,horizon=4):
    from pathlib import Path
    sets,prov=split_files(paths,horizon);test=sets[2];m=load_model(base);rssm=load(Path(candidates)/'rssm.pt','rssm');errors=[];full=[]
    for i in range(0,len(test),64):
        b=batch(test[i:i+64]);s=b['s'].numpy();ctx=None;ps=[]
        for a in b['a'].unbind(1):s,_,_,ctx=predict_step(m,s,a.numpy(),ctx);ps.append(s)
        p=torch.tensor(np.stack(ps,1));errors.append((p[...,10:13]-b['ns'][...,10:13]).square().sum(-1));r,_=rssm(b);target=b['ns'][...,:23]; pred=r[...,:23];q=torch.where((pred[...,13:17]*target[...,13:17]).sum(-1,keepdim=True)<0,-pred[...,13:17],pred[...,13:17]);pred=torch.cat((pred[...,:13],q,pred[...,17:]),-1);full.append((pred-target).square())
    return {'source':'historical same windows, GRU cold start; no architecture-matched training','base_sha256':digest(base),'datasets':prov,'gru_position_rmse_m':torch.cat(errors).mean(0).sqrt().tolist(),'rssm_state_component_rmse':torch.cat(full).mean(0).sqrt().tolist(),'windows':len(test)}
