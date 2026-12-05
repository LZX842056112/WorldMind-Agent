"""Fit and evaluate candidates on scene-disjoint collections. CPU only."""
import json
from pathlib import Path
import numpy as np
import torch
from .data import batch,split_files
from .models import GraphModel,FullRSSM,FeatureJEPA
from ..continual import digest

CLASSES={'graph':GraphModel,'rssm':FullRSSM,'jepa':FeatureJEPA}

def write(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x',encoding='utf-8') as f:json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False)

def load(path,kind):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['kind']!='kineweave-'+kind:raise ValueError('Wrong candidate type')
    m=CLASSES[kind]();m.load_state_dict(d['weights']);return m.eval()

@torch.no_grad()
def evaluate(m,kind,rows):
    # Per-object metric, not just average across moving nodes.
    m.eval(); totals={}; base={}; counts={}; pos=[]; baseline=[]; probs=[]; labels=[]
    for offset in range(0,len(rows),64):
        rr=rows[offset:offset+64];b=batch(rr)
        if kind=='graph':
            p,l=m(b); e=(p-b['next']).square().sum(-1); e0=(b['pos'][:,None]-b['next']).square().sum(-1)
            for i,r in enumerate(rr):
                for j,n in enumerate(r['ids']):
                    if not r['moving'][j]:continue
                    totals[n]=totals.get(n,0)+e[i,:,j].numpy();base[n]=base.get(n,0)+e0[i,:,j].numpy();counts[n]=counts.get(n,0)+1
        elif kind=='rssm':
            p,l=m(b); e=(p[...,10:13]-b['ns'][...,10:13]).square().sum(-1);e0=(b['s'][:,None,10:13]-b['ns'][...,10:13]).square().sum(-1);pos.append(e);baseline.append(e0)
        else:
            p=m(b);e=(p-b['ns'][...,10:13]).square().sum(-1);e0=(b['s'][:,None,10:13]-b['ns'][...,10:13]).square().sum(-1);pos.append(e);baseline.append(e0)
        if kind!='jepa':probs.append(l.sigmoid());labels.append(b['risk'])
    result={'windows':len(rows)}
    if kind=='graph':
        result['nodes']={n:{'rmse_m':np.sqrt(totals[n]/counts[n]).tolist(),'persistence_m':np.sqrt(base[n]/counts[n]).tolist(),'windows':counts[n]} for n in sorted(counts)}
        result['all_object_nonregression']=all(all(a<=b for a,b in zip(v['rmse_m'],v['persistence_m'])) for n,v in result['nodes'].items() if n!='hand')
        result['score']=float(np.mean([np.mean(v['rmse_m']) for n,v in result['nodes'].items() if n!='hand']))
    else:
        result['rmse_m']=torch.cat(pos).mean(0).sqrt().tolist();result['persistence_m']=torch.cat(baseline).mean(0).sqrt().tolist();result['score']=float(np.mean(result['rmse_m']))
    if probs:
        p=torch.cat(probs).flatten();y=torch.cat(labels).flatten();positive=int(y.sum());negative=len(y)-positive
        result['risk']={'positive_window_steps':positive,'negative_window_steps':negative,'brier':float((p-y).square().mean()),'calibration_supported':positive>0 and negative>0,
            'bins':[{'lower':i/5,'count':int(mask.sum()),'mean_probability':float(p[mask].mean()) if mask.any() else None,'positive_rate':float(y[mask].mean()) if mask.any() else None} for i in range(5) for mask in [(p>=i/5)&((p<(i+1)/5) if i<4 else (p<=1))]]}
    return result

@torch.no_grad()
def rssm_interval(m,rows,samples=24,seed=42):
    """Monte Carlo radial error score; calibrate on validation only."""
    center=[];radius=[];error=[]
    with torch.random.fork_rng():
        torch.manual_seed(seed)
        for offset in range(0,len(rows),32):
            b=batch(rows[offset:offset+32]); paths=torch.stack([m.imagine(b['s'],b['a'],True)[0][...,10:13] for _ in range(samples)])
            mu=paths.mean(0); spread=(paths-mu).norm(dim=-1).quantile(.9,dim=0).clamp_min(.001)
            error.append((mu-b['ns'][...,10:13]).norm(dim=-1));radius.append(spread);center.append(mu)
    return torch.cat(error),torch.cat(radius)

def fit_all(paths,out,epochs=12,horizon=4,seed=42):
    if epochs<1 or horizon<1:raise ValueError('Positive settings required')
    sets,provenance=split_files(paths,horizon); train,val,test=sets
    root=Path(out);root.mkdir(parents=True,exist_ok=False); torch.set_num_threads(1)
    result={'version':'3.0.0-rc1','source':'physical state/graph records; provenance by source collection','datasets':provenance,'horizon':horizon,'epochs':epochs,'seed':seed,'models':{},'deployment_authorized':False}
    for kind,cls in CLASSES.items():
        torch.manual_seed(seed);rng=np.random.default_rng(seed);m=cls();b=batch(train)
        if hasattr(m,'mean'):
            m.mean.copy_(b['s'].mean(0));m.scale.copy_(b['s'].std(0,unbiased=False).clamp_min(.02))
        if kind=='rssm':m.delta_scale.copy_((b['ns'][:,0,:23]-b['s'][:,:23]).std(0,unbiased=False).clamp_min(.005))
        opt=torch.optim.AdamW((p for p in m.parameters() if p.requires_grad),lr=.001);best=float('inf');hist=[];weights=None
        for ep in range(epochs):
            m.train()
            for ix in np.array_split(rng.permutation(len(train)),max(1,(len(train)+63)//64)):
                loss=m.loss(batch([train[i] for i in ix]));opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),5,error_if_nonfinite=True);opt.step()
                if kind=='jepa':m.ema()
            v=evaluate(m,kind,val)['score'];hist.append(v)
            if not np.isfinite(v):raise FloatingPointError('Invalid validation')
            if v<best:best=v;weights={k:v.detach().clone() for k,v in m.state_dict().items()}
        m.load_state_dict(weights);m.eval();path=root/(kind+'.pt');torch.save({'kind':'kineweave-'+kind,'weights':weights},path)
        r={'model_sha256':digest(path),'validation_history':hist,'validation':evaluate(m,kind,val),'holdout':evaluate(m,kind,test),'control_authorized':False}
        if kind=='rssm':
            e,rad=rssm_interval(m,val);q=(e/rad).quantile(.9,dim=0);e,rad=rssm_interval(m,test,seed=seed+1)
            r['interval_diagnostic']={'target_coverage':.9,'validation_scale':q.tolist(),'holdout_coverage':(e<=rad*q).float().mean(0).tolist(),'holdout_mean_radius_m':(rad*q).mean(0).tolist(),'note':'Empirical validation quantile, overlapping windows; not a coverage guarantee.'}
        result['models'][kind]=r;print(kind, r['holdout']['score'],flush=True)
    write(root/'report.json',result);return result
