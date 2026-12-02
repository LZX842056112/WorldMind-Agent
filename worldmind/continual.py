"""CPU continual learning: collect, replay, fine-tune, compare. Never overwrite base."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from .data import load, windows
from .model import load_model
from .spec import DYNAMIC, STATE, ACTION
from .vision import RGBD_SOURCE
from .run import run, save_json

KEYS=('s','a','ns','unsafe','episode','step')

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def source(d):
    return str(d.get('observation',np.array('state')).item())

def validate(d):
    n=len(d['s'])
    for k,shape in zip(KEYS,[(n,STATE),(n,ACTION),(n,STATE),(n,),(n,),(n,)]):
        if d[k].shape!=shape or not np.isfinite(d[k]).all(): raise ValueError('Invalid '+k)
    if not n or np.any(np.abs(d['a'])>1.00001) or not np.isin(d['unsafe'],[0,1]).all(): raise ValueError('Invalid dataset')
    return d

def extract_trace(r,ep):
    rows=[]
    for step,t in enumerate(r['trace']):
        if t['info'].get('vision_lost'): break
        rows.append((t['s'],t['a'],t['ns'],t['info']['unsafe'],ep,step))
    return rows

def collect(base,out,seed,episodes,role,max_steps=60):
    if seed<100000 or episodes<2 or Path(out).suffix!='.npz' or Path(out).exists() or Path(out).with_suffix('.collection.json').exists() or Path(base).resolve()==Path(out).resolve(): raise ValueError('Use fresh seeds >=100000, >=2 episodes, new path')
    model=load_model(base)
    if model.observation!=RGBD_SOURCE: raise ValueError('RGB-D model required')
    rows=[]; reports=[]; ep=0
    for domain in ('random','ood'):
        for task in ('push','grasp'):
            for k in range(episodes):
                r=run(task,domain,seed+k,'mpc',model,max_steps,3,24,2,False,vision=True,parameter_mode='online')
                rows.extend(extract_trace(r,ep)); ep+=1
                reports.append({x:r[x] for x in ('task','domain','seed','success','steps','unsafe_steps','cube_prediction_error')})
    if not rows: raise ValueError('No valid transitions')
    d={k:np.asarray(v,dtype=dt) for k,v,dt in zip(KEYS,zip(*rows),(np.float32,np.float32,np.float32,bool,np.int64,np.int64))}
    d.update(observation=np.array(model.observation),role=np.array(role),seeds=np.arange(seed,seed+episodes),base_sha256=np.array(digest(base)))
    validate(d); p=Path(out); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f: np.savez_compressed(f,**d)
    save_json(p.with_suffix('.collection.json'),{'role':role,'episodes':reports,'transitions':len(rows)})
    return len(rows)

def subset(d,ids):
    mask=np.isin(d['episode'],ids); return {k:d[k][mask] for k in KEYS}

def merge(a,b):
    b=dict(b); b['episode']=b['episode']-b['episode'].min()+a['episode'].max()+1
    return {k:np.concatenate((a[k],b[k])) for k in KEYS}

def rollout(model,d,w):
    if hasattr(model, "predict_context"):
        raise ValueError("Legacy offline rollout does not support recurrent checkpoints; use worldmind.temporal.")
    errors=[]; risks=[]
    for chunk in np.array_split(w,max(1,(len(w)+255)//256)):
        x=d['s'][chunk[:,0]].copy(); err=[]; risk=[]
        for k in range(chunk.shape[1]):
            j=chunk[:,k]; x,p,_=model.predict(x,d['a'][j]); err.append(np.linalg.norm(x[:,10:13]-d['ns'][j,10:13],axis=-1)); risk.append(p)
        errors.append(np.stack(err,1)); risks.append(np.stack(risk,1))
    return np.concatenate(errors),np.concatenate(risks)

def metrics(model,d,w):
    e,p=rollout(model,d,w)
    return dict(windows=len(w),episodes=len(np.unique(d['episode'][w[:,0]])),rmse_m=np.sqrt(np.mean(e**2,axis=0)).tolist(),p90_final_m=float(np.quantile(e[:,-1],.9)),unsafe_brier=float(np.mean((p-d['unsafe'][w])**2)))

def priority(model,d,w,fraction):
    e,_=rollout(model,d,w); score=e.max(1)+.02*d['unsafe'][w].any(1)
    return np.argsort(score,kind='stable')[-max(1,int(np.ceil(len(w)*fraction))):],score

def train_candidate(model,d,w,hard,val,vw,epochs,seed,lr):
    rng=np.random.default_rng(seed); torch.manual_seed(seed)
    s,a,ns,r=[torch.as_tensor(d[k],dtype=torch.float32) for k in KEYS[:4]]
    best=float(np.mean(metrics(model,val,vw)['rmse_m'])); best_epoch=0
    saved={k:v.clone() for k,v in model.state_dict().items()}; history=[]
    opts=[torch.optim.AdamW(net.parameters(),lr=lr) for net in model.nets]
    for epoch in range(1,epochs+1):
        for i,opt in enumerate(opts):
            draw=np.concatenate((rng.integers(len(w),size=len(w)),rng.choice(hard,size=len(hard),replace=True))); rng.shuffle(draw)
            for ix in np.array_split(w[draw],max(1,(len(draw)+127)//128)):
                x=s[ix[:,0]]; loss=0.
                for k in range(ix.shape[1]):
                    j=ix[:,k]; x,logit=model.member(i,x,a[j]); y=ns[j]
                    err=(x[:,:DYNAMIC]-y[:,:DYNAMIC])/model.scale[:DYNAMIC]
                    qerr=torch.minimum((x[:,13:17]-y[:,13:17]).square().sum(-1),(x[:,13:17]+y[:,13:17]).square().sum(-1)).mean()
                    loss+=err[:,:13].square().mean()+err[:,17:].square().mean()+qerr+.2*nn.functional.binary_cross_entropy_with_logits(logit,r[j])+2*(x[:,10:13]-y[:,10:13]).square().mean()/.025**2
                opt.zero_grad(); loss=loss/ix.shape[1]
                if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
                loss.backward(); nn.utils.clip_grad_norm_(model.nets[i].parameters(),1.); opt.step()
        m=metrics(model,val,vw); score=float(np.mean(m['rmse_m'])); history.append({'epoch':epoch,**m})
        if score<best: best=score; best_epoch=epoch; saved={k:v.clone() for k,v in model.state_dict().items()}
    model.load_state_dict(saved); return best_epoch,history

def gate(before,after):
    return bool(np.mean(after['rmse_m'])<=.95*np.mean(before['rmse_m']) and after['rmse_m'][-1]<=before['rmse_m'][-1] and after['p90_final_m']<=1.05*before['p90_final_m'] and after['unsafe_brier']<=before['unsafe_brier']+.01)

def check_new(d,role,base_hash,obs):
    validate(d)
    if str(d['role'].item())!=role or str(d['base_sha256'].item())!=base_hash or source(d)!=obs or not len(d['seeds']) or np.any(d['seeds']<100000): raise ValueError('New dataset provenance mismatch')

def improve(base,data,split,out,report,new_train=None,new_test=None,epochs=5,horizon=4,seed=42,lr=.0002,hard_fraction=.25):
    if not (0<hard_fraction<=1 and epochs>=1 and horizon>=1 and lr>0): raise ValueError('Invalid training settings')
    paths=[Path(x).resolve() for x in (base,data,split,out,report,new_train,new_test) if x is not None]
    if len(set(paths))!=len(paths) or Path(out).exists() or Path(report).exists(): raise ValueError('Distinct new output paths required')
    torch.set_num_threads(1); model=load_model(base); bh=digest(base); d=validate(load(data))
    if source(d)!=model.observation: raise ValueError('Observation mismatch')
    ids=json.loads(Path(split).read_text(encoding='utf-8'))['split_episodes']
    if len(ids)!=3 or any(not x for x in ids) or len(set(sum(ids,[])))!=sum(map(len,ids)) or set(sum(ids,[]))!=set(d['episode']): raise ValueError('Invalid original split')
    tr,val,test=[subset(d,x) for x in ids]
    extra=load(new_train) if new_train else None; fresh=load(new_test) if new_test else None
    if extra is not None: check_new(extra,'train',bh,model.observation); tr=merge(tr,extra)
    if fresh is not None:
        check_new(fresh,'holdout',bh,model.observation)
        if extra is not None and np.intersect1d(extra['seeds'],fresh['seeds']).size: raise ValueError('Fresh seed overlap')
    w,vw,tw=[windows(x,np.unique(x['episode']),horizon) for x in (tr,val,test)]
    hard,scores=priority(model,tr,w,hard_fraction); best_epoch,history=train_candidate(model,tr,w,hard,val,vw,epochs,seed,lr)
    original=load_model(base); b,a=metrics(original,test,tw),metrics(model,test,tw); old_gate=gate(b,a); fresh_result=None
    if fresh is not None:
        fw=windows(fresh,np.unique(fresh['episode']),horizon); fb,fa=metrics(original,fresh,fw),metrics(model,fresh,fw); fresh_result={'base':fb,'candidate':fa,'gate':gate(fb,fa)}
    status='READY_FOR_PHYSICS' if extra is not None and fresh_result and fresh_result['gate'] and old_gate and best_epoch else 'KEEP_BASE'
    p=Path(out); p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('xb') as f: torch.save({'version':3,'hidden':model.hidden,'members':model.members,'observation':model.observation,'weights':model.state_dict()},f)
    result=dict(status=status,base_sha256=bh,candidate_sha256=digest(p),base_data_sha256=digest(data),split_sha256=digest(split),new_train_sha256=digest(new_train) if new_train else None,new_holdout_sha256=digest(new_test) if new_test else None,new_train_seeds=extra['seeds'].tolist() if extra is not None else [],new_holdout_seeds=fresh['seeds'].tolist() if fresh is not None else [],horizon=horizon,seed=seed,epochs=epochs,lr=lr,hard_fraction=hard_fraction,train_windows=len(w),hard_windows=len(hard),hard_score_mean_m=float(scores[hard].mean()),all_score_mean_m=float(scores.mean()),best_epoch=best_epoch,history=history,original_regression={'base':b,'candidate':a,'gate':old_gate},fresh_holdout=fresh_result,physical_verified=False,deployment_authorized=False)
    save_json(report,result); return result

def compare(base,candidate,out,seed,episodes,max_steps=60,report=None):
    if seed<100000 or episodes<1 or Path(out).exists(): raise ValueError('Use fresh seeds and new output path')
    if report is not None:
        provenance=json.loads(Path(report).read_text(encoding='utf-8'))
        if provenance['base_sha256']!=digest(base) or provenance['candidate_sha256']!=digest(candidate): raise ValueError('Checkpoint hashes differ from report')
        if set(range(seed,seed+episodes)) & set(provenance.get('new_train_seeds',[])+provenance.get('new_holdout_seeds',[])): raise ValueError('Physical test seed overlap')
    models={k:load_model(p) for k,p in [('base',base),('candidate',candidate)]}
    if any(m.observation!=RGBD_SOURCE for m in models.values()): raise ValueError('RGB-D models required')
    rows=[]; groups=[]
    for domain in ('random','ood'):
        for task in ('push','grasp'):
            g={}
            for name,m in models.items():
                rr=[]
                for k in range(episodes):
                    r=run(task,domain,seed+k,'mpc',m,max_steps,3,24,2,False,vision=True,parameter_mode='online'); rr.append(r)
                    rows.append({'model':name,**{x:r[x] for x in ('task','domain','seed','success','steps','unsafe_steps','cube_prediction_error','decision_ms')}})
                g[name]={'successes':sum(r['success'] for r in rr),'unsafe_steps':sum(r['unsafe_steps'] for r in rr),'mean_steps':float(np.mean([r['steps'] for r in rr]))}
            groups.append({'task':task,'domain':domain,**g})
    passed=all(g['candidate']['successes']>=g['base']['successes'] and g['candidate']['unsafe_steps']<=g['base']['unsafe_steps'] for g in groups)
    result=dict(base_sha256=digest(base),candidate_sha256=digest(candidate),seed=seed,episodes_per_group=episodes,groups=groups,rows=rows,physical_nonregression=passed,deployment_authorized=False)
    save_json(out,result); return result

def main():
    p=argparse.ArgumentParser(description=__doc__); sub=p.add_subparsers(dest='cmd',required=True)
    c=sub.add_parser('collect'); c.add_argument('--base',required=True); c.add_argument('--out',required=True); c.add_argument('--seed',type=int,required=True); c.add_argument('--episodes',type=int,default=4); c.add_argument('--role',choices=['train','holdout'],required=True); c.add_argument('--max-steps',type=int,default=60)
    t=sub.add_parser('improve')
    for k in ('base','data','split','out','report'): t.add_argument('--'+k,required=True)
    for k in ('new-train','new-test'): t.add_argument('--'+k)
    t.add_argument('--epochs',type=int,default=5); t.add_argument('--horizon',type=int,default=4); t.add_argument('--seed',type=int,default=42); t.add_argument('--lr',type=float,default=.0002); t.add_argument('--hard-fraction',type=float,default=.25)
    b=sub.add_parser('compare')
    for k in ('base','candidate','out'): b.add_argument('--'+k,required=True)
    b.add_argument('--report'); b.add_argument('--seed',type=int,required=True); b.add_argument('--episodes',type=int,default=10); b.add_argument('--max-steps',type=int,default=60)
    args=vars(p.parse_args()); cmd=args.pop('cmd'); torch.set_num_threads(1)
    result={'collect':collect,'improve':improve,'compare':compare}[cmd](**args); print(json.dumps(result,indent=2))

if __name__=='__main__': main()
