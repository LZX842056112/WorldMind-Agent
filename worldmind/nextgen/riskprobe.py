"""Independent contact-risk diagnostic on simulated blocked/clear lanes.
Intentionally unguarded scripted trials, isolated from the normal controller.
Retain terminal risk labels even if the post-action RGB-D observation is absent.
"""
import torch
from .data import frame
from .fusion import FusionScorer
from .research import write
from pathlib import Path

@torch.no_grad()
def score(missions,scorer):
    predictions={'graph':[],'rssm':[]}; labels=[]; omitted=0
    for m in missions:
        for skill in m['skills']:
            prev=skill.get('initial_graph')
            for row in skill['trace']:
                if prev is None or not all(k in row for k in ('state','action','info')):
                    omitted+=1;prev=None;continue
                ids,p,f,moving=frame(prev,row['state'][:3]); a=torch.tensor([[row['action']]],dtype=torch.float32)
                _,g=scorer.graph(dict(pos=torch.tensor(p)[None],features=torch.tensor(f)[None],mask=torch.ones(1,len(ids),dtype=torch.bool),moving=torch.tensor(moving)[None],focus=torch.tensor([[float(k==skill['target']) for k in ids]]),a=a))
                _,r=scorer.rssm.imagine(torch.tensor([row['state']],dtype=torch.float32),a)
                predictions['graph'].append(float(g.sigmoid().item()));predictions['rssm'].append(float(r.sigmoid().item()));labels.append(int(bool(row['info']['unsafe'] or row['info']['extra_contacts'])))
                prev=row.get('graph')
    y=torch.tensor(labels,dtype=torch.float32);metrics={}
    for k,ps in predictions.items():
        p=torch.tensor(ps);pos=y==1;neg=~pos
        metrics[k]={'brier':float((p-y).square().mean()) if len(y) else None,'true_positive_rate_at_0_5':float((p[pos]>=.5).float().mean()) if pos.any() else None,'false_positive_rate_at_0_5':float((p[neg]>=.5).float().mean()) if neg.any() else None}
    return {'rows':len(labels),'positives':sum(labels),'negatives':len(labels)-sum(labels),'omitted':omitted,'two_classes_present':0<sum(labels)<len(labels),'metrics':metrics,'note':'Independent stress diagnostic, not calibrated risk or training data.'}

def run(candidates,out,seed=1400000,episodes=8):
    from ..multi import mission
    if episodes<2 or seed<1400000 or seed+episodes>=1500000:raise ValueError('Reserve risk probe seeds 1400000..1499999')
    if Path(out).exists():raise FileExistsError(out)
    torch.set_num_threads(1);scorer=FusionScorer(candidates);missions=[]
    for i in range(episodes):
        missions.append(mission('push orange',seed+i,'random','blocked' if i%2==0 else 'lanes','scripted',max_steps=60))
    report=score(missions,scorer);report.update(seed=seed,missions=missions,deployment_authorized=False);write(out,report);return report
