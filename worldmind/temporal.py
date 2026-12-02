"""Deterministic GRU residual world model with explicit rollout context."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .model import Dynamics, canonical, load_model
from .spec import STATE, ACTION, DYNAMIC
from .data import load, windows
from .continual import validate, source, digest
from .vision import RGBD_SOURCE
from .run import save_json

class TemporalDynamics(Dynamics):
    def __init__(self, hidden=96, members=3, observation=RGBD_SOURCE, recurrent=48):
        super().__init__(hidden, members, observation)
        self.recurrent = recurrent
        self.cells = nn.ModuleList([nn.GRUCell(STATE + ACTION, recurrent) for _ in range(members)])
        self.heads = nn.ModuleList([nn.Linear(recurrent, DYNAMIC + 1) for _ in range(members)])
        for head in self.heads:
            nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)

    def features(self, s, a):
        return torch.cat(((s-self.mean)/self.scale, a), -1)

    def step_member(self, i, s, a, h):
        x = self.features(s,a)
        h = self.cells[i](x,h)
        out = self.nets[i](x) + self.heads[i](h)
        ns = canonical(torch.cat((s[...,:DYNAMIC]+out[...,:DYNAMIC]*self.delta_scale,s[...,DYNAMIC:]),-1))
        return ns,out[...,-1],h

    def initial_context(self, batch=1):
        return torch.zeros(self.members,batch,self.recurrent)

    @torch.no_grad()
    def predict_context(self,s,a,context=None):
        s=torch.as_tensor(s,dtype=torch.float32); a=torch.as_tensor(a,dtype=torch.float32)
        if s.ndim!=2 or s.shape[1]!=STATE or a.shape!=(len(s),ACTION): raise ValueError('Expected batched state/action')
        h=self.initial_context(len(s)) if context is None else context
        if h.shape==(self.members,1,self.recurrent): h=h.expand(-1,len(s),-1).contiguous()
        if h.shape!=(self.members,len(s),self.recurrent): raise ValueError('Context batch mismatch')
        results=[self.step_member(i,s,a,h[i]) for i in range(self.members)]
        states=torch.stack([r[0] for r in results]); q=states[...,13:17]
        q=torch.where((q*q[:1]).sum(-1,keepdim=True)<0,-q,q)
        states=torch.cat((states[...,:13],q,states[...,17:]),-1)
        risk=torch.stack([r[1].sigmoid() for r in results]).mean(0)
        u=states[...,10:13].std(0,unbiased=False).norm(dim=-1)
        return canonical(states.mean(0)).numpy(),risk.numpy(),u.numpy(),torch.stack([r[2] for r in results])

    def predict(self,s,a):
        """Cold-start compatibility; callers that roll out must use predict_context."""
        return self.predict_context(s,a)[:3]


def sequence_windows(d,ids,horizon,burnin):
    """Prefix uses only preceding transitions from the same uninterrupted skill attempt."""
    w=windows(d,ids,horizon); connected=np.zeros(len(d['s']),bool)
    connected[1:]=((d['episode'][1:]==d['episode'][:-1]) & (d['step'][1:]==d['step'][:-1]+1) & np.all(np.isclose(d['s'][1:],d['ns'][:-1],atol=1e-6,rtol=0),axis=1))
    w=w[np.all(connected[w[:,1:]],axis=1)]
    if not len(w): raise ValueError('No continuous rollout windows')
    prefix=np.full((len(w),burnin),-1,dtype=np.int64)
    for j,first in enumerate(w[:,0]):
        k=int(first)
        for t in range(burnin-1,-1,-1):
            if not connected[k]: break
            k-=1; prefix[j,t]=k
    return w,prefix


def burn_member(m,i,s,a,prefix):
    h=torch.zeros(len(prefix),m.recurrent)
    for col in prefix.T:
        valid=torch.as_tensor(col>=0)[:,None]; j=np.maximum(col,0)
        h=torch.where(valid,m.cells[i](m.features(s[j],a[j]),h),h)
    return h


@torch.no_grad()
def evaluate(m,d,w,prefix,history=True):
    s,a=(torch.as_tensor(d[k],dtype=torch.float32) for k in ('s','a'))
    errors=[]; risks=[]
    for ix in np.array_split(np.arange(len(w)),max(1,(len(w)+127)//128)):
        chunk=w[ix]; x=d['s'][chunk[:,0]].copy(); ctx=None
        if hasattr(m,'predict_context') and history:
            ctx=torch.stack([burn_member(m,i,s,a,prefix[ix]) for i in range(m.members)])
        err=[]; risk=[]
        for j in chunk.T:
            if hasattr(m,'predict_context'): x,p,_,ctx=m.predict_context(x,d['a'][j],ctx if history else None)
            else: x,p,_=m.predict(x,d['a'][j])
            err.append(np.linalg.norm(x[:,10:13]-d['ns'][j,10:13],axis=1)); risk.append(p)
        errors.append(np.stack(err,1)); risks.append(np.stack(risk,1))
    e,p=np.concatenate(errors),np.concatenate(risks)
    return dict(windows=len(w),episodes=len(np.unique(d['episode'][w[:,0]])),rmse_m=np.sqrt(np.mean(e**2,axis=0)).tolist(),p90_final_m=float(np.quantile(e[:,-1],.9)),unsafe_brier=float(np.mean((p-d['unsafe'][w])**2)))


def fit(base,data,split,out,report,hard=None,epochs=15,burnin=4,horizon=4,recurrent=48,seed=42,lr=.001):
    if min(epochs,burnin,horizon,recurrent)<1 or not np.isfinite(lr) or lr<=0: raise ValueError('Invalid training settings')
    paths=[Path(x).resolve() for x in (base,data,hard,split,out,report) if x is not None]
    if len(set(paths))!=len(paths) or Path(out).exists() or Path(report).exists(): raise ValueError('Use distinct new output paths')
    torch.set_num_threads(1); torch.manual_seed(seed); rng=np.random.default_rng(seed)
    original=load_model(base)
    if type(original) is not Dynamics or original.observation!=RGBD_SOURCE: raise ValueError('Expected version-3 RGB-D checkpoint')
    d=validate(load(data)); extra=validate(load(hard)) if hard else None
    if source(d)!=original.observation or (extra is not None and source(extra)!=source(d)): raise ValueError('Observation mismatch')
    if extra is not None:
        if set(d['episode'])&set(extra['episode']): raise ValueError('Replay episode overlap')
        d={k:np.concatenate((d[k],extra[k])) for k in ('s','a','ns','unsafe','episode','step')}
    ids=json.loads(Path(split).read_text(encoding='utf-8'))['split_episodes']; flat=sum(ids,[])
    if len(ids)!=3 or any(not x for x in ids) or len(set(flat))!=len(flat) or set(flat)!=set(d['episode']): raise ValueError('Split must cover all episodes without overlap')
    if extra is not None and not set(extra['episode']).issubset(ids[0]): raise ValueError('Hard experience must be training-only')
    (tw,tp),(vw,vp),(ew,ep)=[sequence_windows(d,x,horizon,burnin) for x in ids]
    m=TemporalDynamics(original.hidden,original.members,original.observation,recurrent)
    result=m.load_state_dict(original.state_dict(),strict=False)
    if result.unexpected_keys or any(not k.startswith(('cells.','heads.')) for k in result.missing_keys): raise ValueError('Unexpected checkpoint')
    m.nets.requires_grad_(False)
    s,a,ns,r=[torch.as_tensor(d[k],dtype=torch.float32) for k in ('s','a','ns','unsafe')]
    best=float(np.mean(evaluate(m,d,vw,vp)['rmse_m'])); saved={k:v.clone() for k,v in m.state_dict().items()}; best_epoch=0; history=[]
    params=[list(m.cells[i].parameters())+list(m.heads[i].parameters()) for i in range(m.members)]
    opts=[torch.optim.AdamW(p,lr=lr) for p in params]
    for epoch in range(1,epochs+1):
        m.train()
        for i,opt in enumerate(opts):
            boot=rng.choice(ids[0],size=len(ids[0]),replace=True)
            draw=np.concatenate([np.flatnonzero(d['episode'][tw[:,0]]==e) for e in boot]); rng.shuffle(draw)
            for ix in np.array_split(draw,max(1,(len(draw)+127)//128)):
                w=tw[ix]; prefix=tp[ix].copy(); prefix[rng.random(len(ix))<.2]=-1
                h=burn_member(m,i,s,a,prefix); x=s[w[:,0]]; loss=0.
                for j in w.T:
                    x,logit,h=m.step_member(i,x,a[j],h); y=ns[j]; err=(x[:,:DYNAMIC]-y[:,:DYNAMIC])/m.scale[:DYNAMIC]
                    qerr=torch.minimum((x[:,13:17]-y[:,13:17]).square().sum(-1),(x[:,13:17]+y[:,13:17]).square().sum(-1)).mean()
                    loss+=err[:,:13].square().mean()+err[:,17:].square().mean()+qerr+.2*nn.functional.binary_cross_entropy_with_logits(logit,r[j])+2*(x[:,10:13]-y[:,10:13]).square().mean()/.025**2
                opt.zero_grad(); loss/=horizon
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward(); nn.utils.clip_grad_norm_(params[i],1.); opt.step()
        m.eval(); val=evaluate(m,d,vw,vp); history.append({'epoch':epoch,**val}); score=float(np.mean(val['rmse_m']))
        if score<best: best=score; best_epoch=epoch; saved={k:v.clone() for k,v in m.state_dict().items()}
        print(f'epoch {epoch}: validation mean position RMSE {score*1000:.3f} mm',flush=True)
    m.load_state_dict(saved); m.eval(); p=Path(out); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f: torch.save({'version':4,'hidden':m.hidden,'members':m.members,'observation':m.observation,'recurrent':recurrent,'weights':m.state_dict()},f)
    b=evaluate(original,d,ew,ep); c=evaluate(m,d,ew,ep); ab=evaluate(m,d,ew,ep,history=False)
    status='READY_FOR_PHYSICS' if best_epoch>0 and np.mean(c['rmse_m'])<np.mean(b['rmse_m']) and c['rmse_m'][-1]<=b['rmse_m'][-1] and c['p90_final_m']<=1.05*b['p90_final_m'] and c['unsafe_brier']<=b['unsafe_brier']+.01 else 'KEEP_BASE'
    result=dict(status=status,deployment_authorized=False,physical_verified=False,base_sha256=digest(base),candidate_sha256=digest(p),data_sha256=digest(data),hard_sha256=digest(hard) if hard else None,split_sha256=digest(split),split_episodes=ids,seed=seed,lr=lr,epochs=epochs,burnin=burnin,horizon=horizon,recurrent=recurrent,best_epoch=best_epoch,windows=[len(tw),len(vw),len(ew)],test_with_history=int(np.sum((ep>=0).any(1))),history=history,historical_test={'base':b,'candidate':c,'reset_every_step':ab})
    save_json(report,result); return result


def holdout(base,candidate,report,data,out):
    """Score a separately collected RGB-D holdout without tuning or updating weights."""
    from .continual import check_new
    if Path(out).exists() or Path(out).resolve() in [Path(x).resolve() for x in (base,candidate,report,data)]:
        raise ValueError('Use a new output path')
    r=json.loads(Path(report).read_text(encoding='utf-8'))
    if digest(base)!=r['base_sha256'] or digest(candidate)!=r['candidate_sha256']:
        raise ValueError('Checkpoint hash mismatch')
    d=load(data); check_new(d,'holdout',r['base_sha256'],RGBD_SOURCE)
    if np.any(d['seeds']<200000): raise ValueError('Use fresh holdout seeds >=200000')
    torch.set_num_threads(1)
    b,c=load_model(base),load_model(candidate)
    if not hasattr(c,'predict_context'): raise ValueError('Expected temporal candidate')
    w,p=sequence_windows(d,np.unique(d['episode']),r['horizon'],r['burnin'])
    before,after=evaluate(b,d,w,p),evaluate(c,d,w,p)
    result={'base_sha256':digest(base),'candidate_sha256':digest(candidate),'data_sha256':digest(data),
            'seeds':d['seeds'].tolist(),'base':before,'candidate':after,'reset_every_step':evaluate(c,d,w,p,history=False),
            'prediction_nonregression':bool(np.mean(after['rmse_m'])<=np.mean(before['rmse_m']) and after['rmse_m'][-1]<=before['rmse_m'][-1] and after['p90_final_m']<=1.05*before['p90_final_m'] and after['unsafe_brier']<=before['unsafe_brier']+.01),
            'deployment_authorized':False}
    save_json(out,result); return result


def compare(base,candidate,report,out,seed=200000,episodes=10,holdout_report=None):
    if seed<200000 or episodes<1 or Path(out).exists(): raise ValueError('Use new output, seed >=200000, positive episode count')
    r=json.loads(Path(report).read_text(encoding='utf-8'))
    if digest(base)!=r['base_sha256'] or digest(candidate)!=r['candidate_sha256']: raise ValueError('Checkpoint hash mismatch')
    if Path(out).resolve() in [Path(x).resolve() for x in (base,candidate,report)]: raise ValueError('Output overlaps input')
    if holdout_report:
        hr=json.loads(Path(holdout_report).read_text(encoding='utf-8'))
        if hr['base_sha256']!=r['base_sha256'] or hr['candidate_sha256']!=r['candidate_sha256']:
            raise ValueError('Holdout report checkpoint mismatch')
        if set(range(seed,seed+episodes)) & set(hr['seeds']): raise ValueError('Physical test seed overlaps holdout')
        if Path(out).resolve()==Path(holdout_report).resolve(): raise ValueError('Output overlaps holdout report')
    from .continual import compare as physical_compare
    torch.set_num_threads(1); result=physical_compare(base,candidate,out,seed,episodes)
    result['historical_gate']=r['status']=='READY_FOR_PHYSICS'
    result['holdout_gate']=hr['prediction_nonregression'] if holdout_report else None
    result['all_gates_passed']=bool(result['historical_gate'] and result['holdout_gate'] and result['physical_nonregression'])
    save_json(out,result); return result


def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('train')
    for k in ('base','data','split','out','report'): f.add_argument('--'+k,required=True)
    f.add_argument('--hard'); f.add_argument('--epochs',type=int,default=15); f.add_argument('--burnin',type=int,default=4); f.add_argument('--horizon',type=int,default=4); f.add_argument('--recurrent',type=int,default=48); f.add_argument('--seed',type=int,default=42); f.add_argument('--lr',type=float,default=.001)
    h=sub.add_parser('holdout')
    for k in ('base','candidate','report','data','out'): h.add_argument('--'+k,required=True)
    c=sub.add_parser('compare')
    for k in ('base','candidate','report','out'): c.add_argument('--'+k,required=True)
    c.add_argument('--seed',type=int,default=200000); c.add_argument('--episodes',type=int,default=10); c.add_argument('--holdout-report')
    args=vars(p.parse_args()); cmd=args.pop('cmd'); print(json.dumps({'train':fit,'compare':compare,'holdout':holdout}[cmd](**args),indent=2))

if __name__=='__main__': main()
