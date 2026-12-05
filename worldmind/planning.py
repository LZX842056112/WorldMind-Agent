"""Cross-entropy search and receding-horizon control; learned rollout only."""
import numpy as np
from .agent import reference, scripted
from .spec import ACTION

def predict_step(model,s,a,context=None):
    if hasattr(model, "predict_context"):
        return model.predict_context(s,a,context)
    ns,r,u=model.predict(s,a)
    return ns,r,u,None

class CEM:
    def __init__(self,model,horizon=5,candidates=48,iterations=3,seed=0,risk_weight=.15,uncertainty_weight=1., *, proposal_radius=None, sequence_cost=None):
        if horizon<1 or candidates<4 or iterations<1: raise ValueError('Invalid CEM settings')
        if proposal_radius is not None and not 0 < proposal_radius <= 2:
            raise ValueError('Proposal radius must be in (0, 2].')
        self.proposal_radius = proposal_radius
        self.sequence_cost = sequence_cost
        self.model=model; self.horizon=horizon; self.n=candidates; self.iterations=iterations; self.rng=np.random.default_rng(seed); self.risk=risk_weight; self.uncertainty=uncertainty_weight; self.warm=None
    def plan(self,s,phase,context=None):
        H=self.horizon; x=s[None,:]; proposal=[]; imagined=context
        for _ in range(H):
            a=scripted(x,phase); proposal.append(a[0]); x,_,_,imagined=predict_step(self.model,x,a,imagined)
        proposal=np.asarray(proposal); mean=proposal.copy(); std=np.full_like(mean,.18); best=None; bestcost=float('inf')
        for _ in range(self.iterations):
            seq=np.clip(self.rng.normal(mean,std,(self.n,H,ACTION)),-1,1).astype(np.float32); seq[0]=proposal; seq[1]=mean
            if self.warm is not None and self.warm[0]==phase: seq[2]=self.warm[1]
            if self.proposal_radius is not None:
                radius = self.proposal_radius
                np.clip(seq, proposal - radius, proposal + radius, out=seq)
            x=np.repeat(s[None,:],self.n,axis=0); costs=np.zeros(self.n); imagined=context
            for t in range(H):
                a=seq[:,t]; target=reference(x,phase); x,r,u,imagined=predict_step(self.model,x,a,imagined)
                tracking=np.linalg.norm(x[:,:3]-target[:,:3],axis=-1)+.6*np.abs(x[:,3:5].mean(-1)-target[:,3]); goal=np.linalg.norm(x[:,10:13]-x[:,23:26],axis=-1)
                stage=tracking + (goal*1.5 if phase in ('push','lift') else 0.)
                invalid=(np.abs(x[:,10])>.41)|(np.abs(x[:,11])>.34)|(x[:,12]<-.03)
                costs+=stage+self.risk*r+self.uncertainty*u+5*invalid+.015*np.sum((a-scripted(x,phase))**2,axis=-1)
            if self.sequence_cost is not None:
                extra=np.asarray(self.sequence_cost(s,seq),dtype=float)
                if extra.shape!=(self.n,) or not np.isfinite(extra).all(): raise ValueError('Invalid sequence cost')
                costs+=extra
            costs=np.where(np.isfinite(costs),costs,np.inf); elite=np.argsort(costs)[:max(2,self.n//5)]
            if costs[elite[0]]<bestcost: bestcost=float(costs[elite[0]]); best=seq[elite[0]].copy()
            mean=seq[elite].mean(0); std=np.maximum(seq[elite].std(0),.035)
        if best is None: return proposal[0]
        self.warm=(phase,np.concatenate((best[1:],best[-1:])))
        return best[0]
