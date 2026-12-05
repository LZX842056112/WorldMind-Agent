"""CPU research candidates: masked graph dynamics, full-state RSSM, feature JEPA.
No candidate in this module is automatically deployed to the physical controller.
"""
import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal, kl_divergence
from ..model import canonical

class GraphModel(nn.Module):
    def __init__(self, hidden=48):
        super().__init__()
        self.enc=nn.Sequential(nn.Linear(16,hidden),nn.SiLU())
        self.edge=nn.Sequential(nn.Linear(2*hidden+3,hidden),nn.SiLU(),nn.Linear(hidden,hidden))
        self.update=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU())
        self.delta=nn.Linear(hidden,3); self.risk=nn.Linear(hidden,1)
        nn.init.zeros_(self.delta.weight); nn.init.zeros_(self.delta.bias)

    def step(self,p,a,f,mask,moving,focus):
        b,n,_=p.shape
        h=self.enc(torch.cat((p,f,a[:,None].expand(-1,n,-1),focus[...,None]),-1))
        pair=mask[:,:,None]&mask[:,None,:]&~torch.eye(n,dtype=torch.bool,device=p.device)[None]
        msg=self.edge(torch.cat((h[:,:,None].expand(-1,-1,n,-1),h[:,None].expand(-1,n,-1,-1),p[:,None]-p[:,:,None]),-1))
        z=self.update(torch.cat((h,(msg*pair[...,None]).sum(2)/pair.sum(2,keepdim=True).clamp_min(1)),-1))
        pred=p+.05*self.delta(z)*(mask&moving)[...,None]
        risk=self.risk((z*mask[...,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)).squeeze(-1)
        return pred,risk

    def forward(self,b):
        p=b['pos']; out=[]; risk=[]
        for a in b['a'].unbind(1):
            p,r=self.step(p,a,b['features'],b['mask'],b['moving'],b['focus']);out.append(p);risk.append(r)
        return torch.stack(out,1),torch.stack(risk,1)

    def loss(self,b):
        p,r=self(b); mask=(b['mask']&b['moving'])[:,None,:,None]; weights=torch.where(b['features'][:,:,0].bool(),.35,1.)[:,None,:,None]*mask
        err=((p-b['next'])/.05).square()*weights
        return err.sum()/(weights.sum()*p.shape[1]*3).clamp_min(1)+.2*F.binary_cross_entropy_with_logits(r,b['risk'])

class FullRSSM(nn.Module):
    def __init__(self,hidden=64,latent=16):
        super().__init__(); self.hidden=hidden; self.latent=latent
        self.register_buffer('mean',torch.zeros(29));self.register_buffer('scale',torch.ones(29));self.register_buffer('delta_scale',torch.ones(23))
        self.enc=nn.Sequential(nn.Linear(29,hidden),nn.SiLU()); self.gru=nn.GRUCell(latent+4,hidden)
        self.prior=nn.Linear(hidden,latent*2); self.posterior=nn.Linear(hidden*2,latent*2)
        self.dec=nn.Sequential(nn.Linear(hidden+latent+29+4,hidden),nn.SiLU(),nn.Linear(hidden,24))
        nn.init.zeros_(self.dec[-1].weight);nn.init.zeros_(self.dec[-1].bias)
    def dist(self,x):
        mu,raw=x.chunk(2,-1);return Normal(mu,F.softplus(raw).clamp(.1,3))
    def norm(self,s):return ((s-self.mean)/self.scale).clamp(-20,20)
    def post(self,h,s):return self.dist(self.posterior(torch.cat((h,self.enc(self.norm(s))),-1)))
    def start(self,s,sample):
        h=s.new_zeros(len(s),self.hidden);q=self.post(h,s);return h,q.rsample() if sample else q.mean
    def decode(self,h,z,s,a):
        o=self.dec(torch.cat((h,z,self.norm(s),a),-1)); ns=canonical(torch.cat((s[:,:23]+o[:,:23]*self.delta_scale,s[:,23:]),-1));return ns,o[:,23]
    def imagine(self,s,actions,sample=False):
        h,z=self.start(s,sample); states=[]; risks=[]
        for a in actions.unbind(1):
            h=self.gru(torch.cat((z,a),-1),h);p=self.dist(self.prior(h));z=p.rsample() if sample else p.mean
            s,r=self.decode(h,z,s,a);states.append(s);risks.append(r)
        return torch.stack(states,1),torch.stack(risks,1)
    def forward(self,b):return self.imagine(b['s'],b['a'])
    def error(self,p,y):
        # quaternion sign equivalence; static context is copied unchanged.
        q=torch.where((p[...,13:17]*y[...,13:17]).sum(-1,keepdim=True)<0,-p[...,13:17],p[...,13:17])
        d=torch.cat((p[...,:13]-y[...,:13],q-y[...,13:17],p[...,17:23]-y[...,17:23]),-1)
        return (d/self.scale[:23]).square().mean()+2*((p[...,10:13]-y[...,10:13])/.05).square().mean()
    def loss(self,b):
        s=b['s']; h,z=self.start(s,True); loss=0.
        for a,ns,r in zip(b['a'].unbind(1),b['ns'].unbind(1),b['risk'].unbind(1)):
            h=self.gru(torch.cat((z,a),-1),h);p=self.dist(self.prior(h));q=self.post(h,ns);z=q.rsample();pred,logit=self.decode(h,z,s,a)
            loss+=self.error(pred,ns)+.2*F.binary_cross_entropy_with_logits(logit,r)+.05*kl_divergence(q,p).mean();s=ns
        p,r=self(b)
        return loss/b['a'].shape[1]+self.error(p,b['ns'])+.2*F.binary_cross_entropy_with_logits(r,b['risk'])

class FeatureJEPA(nn.Module):
    """EMA target feature encoder and action-conditioned latent predictor.
    Inputs are structured RGB-D-derived states, NOT raw images/video.
    """
    def __init__(self,hidden=64,latent=32):
        super().__init__();self.register_buffer('mean',torch.zeros(29));self.register_buffer('scale',torch.ones(29))
        self.encoder=nn.Sequential(nn.Linear(29,hidden),nn.SiLU(),nn.Linear(hidden,latent))
        import copy
        self.target=copy.deepcopy(self.encoder).requires_grad_(False)
        self.predictor=nn.Sequential(nn.Linear(latent+4,hidden),nn.SiLU(),nn.Linear(hidden,latent))
        self.probe=nn.Linear(latent,3)
    def encode(self,s,target=False):return (self.target if target else self.encoder)(((s-self.mean)/self.scale).clamp(-20,20))
    def rollout(self,s,a):
        z=self.encode(s); out=[]
        for x in a.unbind(1):z=z+self.predictor(torch.cat((z,x),-1));out.append(z)
        return torch.stack(out,1)
    def forward(self,b):return self.probe(self.rollout(b['s'],b['a']))*.1
    def loss(self,b):
        z=self.rollout(b['s'],b['a']); target=self.encode(b['ns'],True).detach();p=self.probe(z)*.1
        # Explicit variance floor helps resist feature collapse; supervised probe is auxiliary.
        std=(self.encode(b['s']).var(0,unbiased=False)+1e-4).sqrt()
        return F.mse_loss(z,target)+.1*F.relu(.5-std).mean()+((p-b['ns'][...,10:13])/.05).square().mean()
    @torch.no_grad()
    def ema(self):
        for t,p in zip(self.target.parameters(),self.encoder.parameters()):t.lerp_(p,.01)
