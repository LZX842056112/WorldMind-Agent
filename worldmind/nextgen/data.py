"""Extract continuous graph/state windows without crossing skill boundaries.
Keep unobserved terminal transitions visible in coverage metadata.
"""
import json
from pathlib import Path
import numpy as np
import torch
from ..continual import digest

KINDS=('hand','cube','obstacle','goal','fruit','container','other')

def frame(graph, hand):
    nodes=[{'id':'hand','position_m':list(hand),'kind':'hand','radius_m':.075}]+graph['nodes']
    ids=[n['id'] for n in nodes]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate nodes')
    pos=np.asarray([n['position_m'] for n in nodes],np.float32)
    kinds=['fruit' if n['id'].startswith('fruit_') else n['kind'] if n['kind'] in KINDS else 'other' for n in nodes]
    feats=np.asarray([[float(k==t) for t in KINDS]+[float(n.get('radius_m',.04))] for n,k in zip(nodes,kinds)],np.float32)
    moving=np.asarray([k in ('hand','cube','fruit') for k in kinds],bool)
    if pos.shape!=(len(ids),3) or not np.isfinite(pos).all() or not np.isfinite(feats).all() or not (feats[:,-1]>0).all(): raise ValueError('Nonfinite graph')
    return ids,pos,feats,moving

def extract(path, horizon=4):
    if horizon<1: raise ValueError('Invalid horizon')
    data=json.loads(Path(path).read_text(encoding='utf-8-sig'))
    windows=[]; coverage={'total':0,'retained':0,'risk_positive':0,'retained_risk_positive':0}
    for mission in data['missions']:
        for si,skill in enumerate(mission['skills']):
            seq=[]; prev=skill.get('initial_graph')
            for row in skill['trace']:
                risk=bool(row['info']['unsafe'] or row['info']['extra_contacts']); coverage['total']+=1;coverage['risk_positive']+=risk
                if prev is None or not all(k in row for k in ('graph','state','next_state','action')):
                    prev=None;seq=[];continue
                ids,p,f,m=frame(prev,row['state'][:3]); ids2,q,_,_=frame(row['graph'],row['next_state'][:3])
                if set(ids)!=set(ids2): raise ValueError('Graph membership changed inside skill')
                q=q[[ids2.index(n) for n in ids]]
                s,a,ns=[np.asarray(row[k],np.float32) for k in ('state','action','next_state')]
                if s.shape!=(29,) or ns.shape!=(29,) or a.shape!=(4,) or not all(np.isfinite(x).all() for x in (s,a,ns)): raise ValueError('Invalid transition')
                focus=np.asarray([n==skill['target'] for n in ids],np.float32)
                r=(ids,p,q,f,m,focus,s,a,ns,float(risk))
                if seq and (ids!=seq[-1][0] or not np.allclose(seq[-1][8],s,atol=1e-6,rtol=0)): seq=[]
                seq.append(r); prev=row['graph']; coverage['retained']+=1;coverage['retained_risk_positive']+=risk
                if len(seq)>=horizon:
                    w=seq[-horizon:]; windows.append({'seed':mission['seed'],'skill':si,'ids':ids,'pos':w[0][1],'next':np.stack([v[2] for v in w]),'features':f,'moving':m,'focus':focus,'s':w[0][6],'a':np.stack([v[7] for v in w]),'ns':np.stack([v[8] for v in w]),'risk':np.asarray([v[9] for v in w],np.float32)})
    coverage['windows']=len(windows)
    return windows,coverage,data['role']

def split_files(paths,horizon=4):
    sets=[]; reports=[]; seeds=[]; contracts=set()
    for path,expected in zip(paths,('train','val','holdout'),strict=True):
        w,c,role=extract(path,horizon)
        if role!=expected or not w: raise ValueError('Invalid role or empty windows')
        # Check all mission seeds, including zero-step refusals.
        raw=json.loads(Path(path).read_text(encoding='utf-8-sig')); ss={m['seed'] for m in raw['missions']}
        if len(ss)!=len(raw['missions']): raise ValueError('Duplicate mission seed')
        contracts.add((raw.get('model_sha256'),raw.get('max_steps')))
        if len(contracts)>1: raise ValueError('Collection controller or budget differs')
        if any(ss&old for old in seeds): raise ValueError('Overlapping scene seeds')
        seeds.append(ss);sets.append(w);reports.append({'role':role,'sha256':digest(path),'seeds':len(ss),**c})
    return sets,reports

def batch(rows):
    n=max(len(r['ids']) for r in rows); b=len(rows); h=len(rows[0]['a'])
    pos=np.zeros((b,n,3),np.float32); nxt=np.zeros((b,h,n,3),np.float32); f=np.zeros((b,n,8),np.float32); moving=np.zeros((b,n),bool); mask=moving.copy(); focus=np.zeros((b,n),np.float32)
    for i,r in enumerate(rows):
        k=len(r['ids']);pos[i,:k]=r['pos'];nxt[i,:,:k]=r['next'];f[i,:k]=r['features'];moving[i,:k]=r['moving'];mask[i,:k]=True;focus[i,:k]=r['focus']
    return {k:torch.as_tensor(v) for k,v in dict(pos=pos,next=nxt,features=f,moving=moving,mask=mask,focus=focus,s=np.stack([r['s'] for r in rows]),a=np.stack([r['a'] for r in rows]),ns=np.stack([r['ns'] for r in rows]),risk=np.stack([r['risk'] for r in rows])).items()}
