"""V1.7 Gaussian RSSM research model. Predicts object position and contact risk.
The posterior uses observations during training, the prior alone during imagination.
This is a shadow predictor, not a drop-in replacement for the full-state MPC model.
"""
import numpy as np
import torch
from torch import nn
from torch.distributions import Normal, kl_divergence
from .spec import STATE,ACTION

class RSSM(nn.Module):
    def __init__(self, hidden=48, latent=16):
        super().__init__(); self.hidden=hidden; self.latent=latent
        self.register_buffer('mean',torch.zeros(STATE)); self.register_buffer('scale',torch.ones(STATE))
        self.enc=nn.Sequential(nn.Linear(STATE,hidden),nn.SiLU())
        self.gru=nn.GRUCell(latent+ACTION,hidden)
        self.prior=nn.Linear(hidden,latent*2)
        self.posterior=nn.Linear(hidden*2,latent*2)
        self.dec=nn.Sequential(nn.Linear(hidden+latent,hidden),nn.SiLU(),nn.Linear(hidden,4))
    def dist(self,x):
        mu,raw=x.chunk(2,-1); return Normal(mu,torch.nn.functional.softplus(raw).clamp(.1,3.))
    def post(self,h,s): return self.dist(self.posterior(torch.cat((h,self.enc(((s-self.mean)/self.scale).clamp(-20,20))),-1)))
    def initial(self,s,sample=False):
        h=s.new_zeros(len(s),self.hidden); q=self.post(h,s); return h,q.rsample() if sample else q.mean
    def step(self,h,z,a,sample=False):
        h=self.gru(torch.cat((z,a),-1),h); p=self.dist(self.prior(h)); return h,p.rsample() if sample else p.mean,p
    def decode(self,h,z):
        y=self.dec(torch.cat((h,z),-1)); return y[:,:3]*self.scale[10:13]+self.mean[10:13],y[:,3]
    def imagine(self,s,a,sample=False):
        h,z=self.initial(s,sample); ps=[]; risks=[]
        for x in a.unbind(1):
            h,z,_=self.step(h,z,x,sample); p,r=self.decode(h,z); ps.append(p);risks.append(r)
        return torch.stack(ps,1),torch.stack(risks,1)
    def loss(self,s,a,ns,risk):
        h,z=self.initial(s,True); loss=0.
        for j in range(a.shape[1]):
            h,_,p=self.step(h,z,a[:,j],True); q=self.post(h,ns[:,j]); z=q.rsample(); pos,logit=self.decode(h,z)
            loss+=((pos-ns[:,j,10:13])/.05).square().mean()+.2*nn.functional.binary_cross_entropy_with_logits(logit,risk[:,j])+.05*kl_divergence(q,p).sum(-1).mean()/self.latent
        pos,logit=self.imagine(s,a,False)
        return loss/a.shape[1]+((pos-ns[:,:,10:13])/.05).square().mean()+.2*nn.functional.binary_cross_entropy_with_logits(logit,risk)

@torch.no_grad()
def metrics(model,s,a,y,r):
    p,l=model.imagine(s,a); e=(p-y[:,:,10:13]).norm(dim=-1)
    return {'rmse_m':e.square().mean(0).sqrt().tolist(),'risk_brier':float((l.sigmoid()-r).square().mean()),'windows':len(s)}

def fit(data,split,out,report,epochs=10,seed=42,horizon=4):
    from pathlib import Path
    import json
    from .data import load
    from .continual import validate,digest
    from .temporal import sequence_windows
    from .run import save_json
    if epochs<1 or horizon<1 or Path(out).exists() or Path(report).exists() or len({Path(x).resolve() for x in (data,split,out,report)})!=4: raise ValueError('Invalid settings or output exists')
    torch.set_num_threads(1); torch.manual_seed(seed); rng=np.random.default_rng(seed)
    d=validate(load(data)); ids=json.loads(Path(split).read_text(encoding='utf-8'))['split_episodes']
    if len(ids)!=3 or len(set(sum(ids,[])))!=len(sum(ids,[])) or set(sum(ids,[]))!=set(d['episode']): raise ValueError('Invalid episode split')
    w=[sequence_windows(d,i,horizon,1)[0] for i in ids]; m=RSSM(); train=np.isin(d['episode'],ids[0]); m.mean.copy_(torch.tensor(d['s'][train].mean(0)));m.scale.copy_(torch.tensor(d['s'][train].std(0)).clamp_min(.01))
    def tensors(ix): return tuple(torch.tensor(x,dtype=torch.float32) for x in (d['s'][ix[:,0]],d['a'][ix],d['ns'][ix],d['unsafe'][ix]))
    opt=torch.optim.AdamW(m.parameters(),lr=.001); best=float('inf'); weights=None; hist=[]
    for epoch in range(epochs):
        m.train()
        for ix in np.array_split(rng.permutation(len(w[0])),max(1,(len(w[0])+63)//64)):
            loss=m.loss(*tensors(w[0][ix]));opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(m.parameters(),5);opt.step()
        m.eval(); v=metrics(m,*tensors(w[1]));hist.append(v); score=np.mean(v['rmse_m'])
        if not np.isfinite(score): raise FloatingPointError('nonfinite validation')
        if score<best: best=score; weights={k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(weights); m.eval(); Path(out).parent.mkdir(parents=True,exist_ok=True);torch.save({'kind':'rssm-position-v1','weights':weights},out)
    result={'kind':'rssm_historical_regression','data_sha256':digest(data),'split_sha256':digest(split),'model_sha256':digest(out),'history':hist,'test':metrics(m,*tensors(w[2])),'deployment_authorized':False,'note':'Historical test; no physical validation. Prior mean rollout only.'};save_json(report,result);return result

def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['kind']!='rssm-position-v1': raise ValueError('RSSM checkpoint kind')
    m=RSSM();m.load_state_dict(d['weights']);return m.eval()
