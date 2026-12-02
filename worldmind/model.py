"""CPU ensemble residual dynamics with multi-step supervised training."""
from pathlib import Path
import json
import numpy as np
import torch
from torch import nn
from .spec import DYNAMIC, STATE, ACTION
from .data import load, split_episodes, windows
from .vision import RGBD_SOURCE, STATE_SOURCE

def canonical(s):
    q=s[...,13:17]; qnorm=q.norm(dim=-1,keepdim=True)
    fallback=torch.zeros_like(q); fallback[...,0]=1
    q=torch.where(qnorm>1e-6,q/qnorm.clamp_min(1e-6),fallback)
    return torch.cat((s[...,:13],q,s[...,17:]),dim=-1)

class Dynamics(nn.Module):
    def __init__(self,hidden=96,members=3,observation=STATE_SOURCE):
        super().__init__(); self.hidden=hidden; self.members=members
        if observation not in (STATE_SOURCE, RGBD_SOURCE):
            raise ValueError(f'Unknown world-model observation type: {observation!r}')
        self.observation = observation
        self.nets=nn.ModuleList([nn.Sequential(nn.Linear(STATE+ACTION,hidden),nn.SiLU(),nn.Linear(hidden,hidden),nn.SiLU(),nn.Linear(hidden,DYNAMIC+1)) for _ in range(members)])
        self.register_buffer('mean',torch.zeros(STATE)); self.register_buffer('scale',torch.ones(STATE)); self.register_buffer('delta_scale',torch.ones(DYNAMIC))
    def member(self,i,s,a):
        out=self.nets[i](torch.cat(((s-self.mean)/self.scale,a),-1))
        ns=canonical(torch.cat((s[...,:DYNAMIC]+out[...,:DYNAMIC]*self.delta_scale,s[...,DYNAMIC:]),-1))
        return ns,out[...,-1]
    @torch.no_grad()
    def predict(self,s,a):
        s=torch.as_tensor(s,dtype=torch.float32); a=torch.as_tensor(a,dtype=torch.float32)
        results=[self.member(i,s,a) for i in range(self.members)]
        states=torch.stack([r[0] for r in results]); risk=torch.stack([r[1].sigmoid() for r in results]).mean(0)
        # quaternion sign alignment before averaging
        q=states[...,13:17]; aligned=torch.where((q*q[:1]).sum(-1,keepdim=True)<0,-q,q)
        states=torch.cat((states[...,:13],aligned,states[...,17:]),-1)
        u=states[...,10:13].std(0,unbiased=False).norm(dim=-1)
        return canonical(states.mean(0)).numpy(),risk.numpy(),u.numpy()

def train(data_path,out,epochs=15,hidden=96,members=3,horizon=4,seed=42,batch=128, *, warm_start=None, learning_rate=.001, episode_splits=None):
    if min(epochs,hidden,members,horizon,batch)<1 or not np.isfinite(learning_rate) or learning_rate<=0: raise ValueError("Positive training settings required")
    torch.set_num_threads(1); torch.manual_seed(seed); rng=np.random.default_rng(seed)
    d=load(data_path); ids=split_episodes(d,seed) if episode_splits is None else tuple(np.asarray(x,dtype=np.int64) for x in episode_splits)
    if len(ids)!=3 or any(len(x)==0 for x in ids): raise ValueError('Need three nonempty episode splits')
    flat=np.concatenate(ids)
    if len(np.unique(flat))!=len(flat) or set(flat)!=set(d['episode']): raise ValueError('Episode splits must be disjoint and complete')
    w=[windows(d,x,horizon) for x in ids]
    observation = str(d['observation'].item()) if 'observation' in d else STATE_SOURCE
    m=Dynamics(hidden,members,observation) if warm_start is None else load_model(warm_start)
    if type(m) is not Dynamics or m.observation!=observation: raise ValueError("Warm start requires compatible version-3 checkpoint")
    hidden,members=m.hidden,m.members
    mask=np.isin(d['episode'],ids[0]); s=torch.tensor(d['s'],dtype=torch.float32); a=torch.tensor(d['a'],dtype=torch.float32); ns=torch.tensor(d['ns'],dtype=torch.float32); r=torch.tensor(d['unsafe'],dtype=torch.float32)
    if warm_start is None:
        m.mean.copy_(s[mask].mean(0)); m.scale.copy_(s[mask].std(0,unbiased=False).clamp_min(.01)); m.delta_scale.copy_((ns[mask,:DYNAMIC]-s[mask,:DYNAMIC]).std(0,unbiased=False).clamp_min(.005))
    def loss(i,idx):
        x=s[idx[:,0]]; total=0
        for k in range(horizon):
            ix=idx[:,k]; x,logit=m.member(i,x,a[ix]); y=ns[ix]; err=(x[...,:DYNAMIC]-y[...,:DYNAMIC])/m.scale[:DYNAMIC]
            # q and -q represent the same rotation.
            qerr=torch.minimum((x[:,13:17]-y[:,13:17]).square().sum(-1),(x[:,13:17]+y[:,13:17]).square().sum(-1)).mean()
            total=total+err[:,:13].square().mean()+err[:,17:].square().mean()+qerr+.2*nn.functional.binary_cross_entropy_with_logits(logit,r[ix])
        return total/horizon
    history=[]
    for i in range(members):
        optim=torch.optim.AdamW(m.nets[i].parameters(),lr=learning_rate); best=float('inf'); checkpoint=None
        boot=rng.choice(ids[0],size=len(ids[0]),replace=True); trainw=windows(d,boot,horizon)
        for epoch in range(epochs):
            for idx in np.array_split(trainw[rng.permutation(len(trainw))],max(1,(len(trainw)+batch-1)//batch)):
                optim.zero_grad(); l=loss(i,idx); l.backward(); nn.utils.clip_grad_norm_(m.nets[i].parameters(),1.0); optim.step()
            with torch.no_grad(): v=float(loss(i,w[1]))
            if v<best: best=v; checkpoint={k:t.detach().clone() for k,t in m.nets[i].state_dict().items()}
        if checkpoint is None: raise FloatingPointError('Training diverged')
        m.nets[i].load_state_dict(checkpoint)
        with torch.no_grad(): history.append({'member':i,'validation_loss':best,'test_loss':float(loss(i,w[2]))})
    p=Path(out); p.parent.mkdir(parents=True,exist_ok=True)
    if isinstance(warm_start,(str,Path)) and p.resolve()==Path(warm_start).resolve(): raise ValueError('Do not overwrite the warm-start checkpoint')
    torch.save({'version':3,'hidden':hidden,'members':members,'observation':observation,'weights':m.state_dict()},p)
    report={'members':history,'observation':observation,'horizon':horizon,'split_episodes':[x.tolist() for x in ids],'windows':[len(x) for x in w]}; p.with_suffix('.metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8'); return report

def load_model(path):
    ck=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(ck, dict) or ck.get("version") not in (3,4):
        raise ValueError("A version-3 or version-4 world-model checkpoint is required.")
    if ck["version"] == 4:
        from .temporal import TemporalDynamics
        m=TemporalDynamics(ck["hidden"],ck["members"],ck.get("observation",STATE_SOURCE),ck["recurrent"])
        m.load_state_dict(ck["weights"]); return m.eval()
    m=Dynamics(ck['hidden'],ck['members'],ck.get('observation',STATE_SOURCE)); m.load_state_dict(ck['weights']); return m.eval()
