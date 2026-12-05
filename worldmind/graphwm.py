"""V1.8 directed message passing over hand, two objects and obstacle.
Fixed four-node schema; graph predicts all movable positions and contact risk.
"""
import numpy as np
import torch
from torch import nn
NAMES=('hand','orange','green','obstacle')

class GraphDynamics(nn.Module):
    def __init__(self,hidden=48):
        super().__init__(); self.enc=nn.Sequential(nn.Linear(12,hidden),nn.SiLU());self.edge=nn.Sequential(nn.Linear(2*hidden+3,hidden),nn.SiLU(),nn.Linear(hidden,hidden));self.update=nn.Sequential(nn.Linear(2*hidden,hidden),nn.SiLU());self.delta=nn.Linear(hidden,3);self.risk=nn.Linear(hidden,1)
    def forward(self,pos,action,target):
        b,n,_=pos.shape
        if n!=4: raise ValueError('Require four nodes')
        ids=torch.eye(n,device=pos.device).expand(b,-1,-1); focus=ids[:,:,1:3].mul(target[:,None,:]).sum(-1,keepdim=True)
        h=self.enc(torch.cat((pos,ids,action[:,None,:].expand(-1,n,-1),focus),-1))
        msg=self.edge(torch.cat((h[:,:,None,:].expand(-1,-1,n,-1),h[:,None,:,:].expand(-1,n,-1,-1),pos[:,None,:,:]-pos[:,:,None,:]),-1))
        mask=(1-torch.eye(n,device=pos.device))[None,:,:,None]; h=self.update(torch.cat((h,(msg*mask).sum(2)/(n-1)),-1))
        delta=self.delta(h)*.05; delta=torch.cat((delta[:,:3],torch.zeros_like(delta[:,3:])),1)
        return pos+delta,self.risk(h.mean(1)).squeeze(-1)

def positions(g,hand):
    p={n['id']:n['position_m'] for n in g['nodes']};return np.asarray([hand,*[p[n] for n in NAMES[1:]]],np.float32)

def extract(missions):
    rows=[]
    for mission in missions:
        for skill in mission['skills']:
            prev=skill.get('initial_graph')
            for r in skill['trace']:
                if prev is None or 'graph' not in r or 'next_state' not in r: break
                rows.append({'seed':mission['seed'],'domain':mission['domain'],'layout':mission['layout'],'pos':positions(prev,r['state'][:3]).tolist(),'next':positions(r['graph'],r['next_state'][:3]).tolist(),'action':r['action'],'target':[int(skill['target']==n) for n in NAMES[1:3]],'risk':int(bool(r['info']['unsafe'] or r['info']['extra_contacts']))});prev=r['graph']
    return rows

def extraction_coverage(missions):
    """Report omitted transitions; terminal safety failures may lack a next observation."""
    total = unsafe = omitted = omitted_unsafe = 0
    for mission in missions:
        for skill in mission['skills']:
            usable = skill.get('initial_graph') is not None
            for row in skill['trace']:
                total += 1
                risky = bool(row['info']['unsafe'] or row['info']['extra_contacts'])
                unsafe += int(risky)
                usable = usable and 'graph' in row and 'next_state' in row
                if not usable:
                    omitted += 1
                    omitted_unsafe += int(risky)
    return {'transitions': total, 'risk_positive': unsafe, 'omitted': omitted,
            'omitted_risk_positive': omitted_unsafe,
            'retained_risk_positive': unsafe - omitted_unsafe}


def per_object_nonregression(metrics):
    """Separate diagnostic; do not confuse aggregate RMSE with each object."""
    predicted = np.asarray(metrics['node_rmse_m'], dtype=float)
    baseline = np.asarray(metrics['persistence_rmse_m'], dtype=float)
    if predicted.shape != (4,) or baseline.shape != (4,) or not (np.isfinite(predicted).all() and np.isfinite(baseline).all()):
        raise ValueError('Invalid node metrics')
    return {name: bool(predicted[i] <= baseline[i]) for i, name in enumerate(NAMES)}


def arrays(rows):
    if not rows: raise ValueError('Empty graph data')
    x,a,t,y,r=[torch.tensor([v[k] for v in rows],dtype=torch.float32) for k in ('pos','action','target','next','risk')]
    if x.shape!=(len(rows),4,3) or y.shape!=x.shape or a.shape!=(len(rows),4) or t.shape!=(len(rows),2) or any(not torch.isfinite(z).all() for z in (x,a,t,y,r)) or not ((t==0)|(t==1)).all() or not (t.sum(1)==1).all(): raise ValueError('Invalid graph data')
    return x,a,t,y,r

@torch.no_grad()
def evaluate(m,rows):
    x,a,t,y,r=arrays(rows);p,l=m(x,a,t);return {'node_rmse_m':(p-y).square().sum(-1).mean(0).sqrt().tolist(),'persistence_rmse_m':(x-y).square().sum(-1).mean(0).sqrt().tolist(),'risk_brier':float((l.sigmoid()-r).square().mean()),'rows':len(rows)}

def fit(train,val,out,epochs=15,seed=42):
    from pathlib import Path
    if epochs<1 or Path(out).exists() or {r['seed'] for r in train}&{r['seed'] for r in val}: raise ValueError('Require disjoint scene seeds and new output')
    torch.set_num_threads(1);torch.manual_seed(seed);rng=np.random.default_rng(seed);m=GraphDynamics();opt=torch.optim.AdamW(m.parameters(),lr=.001);x,a,t,y,r=arrays(train);best=float('inf');weights=None
    for _ in range(epochs):
        for ix in np.array_split(rng.permutation(len(x)),max(1,(len(x)+63)//64)):
            p,l=m(x[ix],a[ix],t[ix]);loss=((p[:,:3]-y[ix,:3])/.05).square().mean()+.2*nn.functional.binary_cross_entropy_with_logits(l,r[ix]);opt.zero_grad();loss.backward();opt.step()
        v=evaluate(m,val);score=np.mean(v['node_rmse_m'][:3])
        if not np.isfinite(score): raise FloatingPointError('nonfinite graph validation')
        if score<best:best=score;weights={k:v.clone() for k,v in m.state_dict().items()}
    m.load_state_dict(weights);Path(out).parent.mkdir(parents=True,exist_ok=True);torch.save({'kind':'graph-position-v1','weights':weights},out);return m.eval()

def load_model(path):
    d=torch.load(path,map_location='cpu',weights_only=True)
    if d['kind']!='graph-position-v1': raise ValueError('Graph checkpoint kind')
    m=GraphDynamics();m.load_state_dict(d['weights']);return m.eval()
