"""V2.0 research orchestration. Existing verified GRU stays in control."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
import torch
from . import rssm,graphwm,skill_learning,curriculum
from .hierarchy import run_goal,SkillModel
from .multi import summarize,DEFAULT_MODEL
from .model import load_model
from .run import save_json

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def new(p):
    if Path(p).exists():raise FileExistsError(p)
    return p

def collect(model_path,out,role,seed,episodes,max_steps=100):
    new(out)
    if episodes<1 or seed<0 or role not in ('train','val','holdout'):raise ValueError('Invalid collection')
    lo={'train':500000,'val':600000,'holdout':700000}[role]
    if not lo<=seed or seed+episodes>lo+100000:raise ValueError(f'Use seeds in [{lo},{lo+100000})')
    torch.set_num_threads(1);model=load_model(model_path);missions=[];history=[]
    for i in range(episodes):
        domain,layout,goal=curriculum.choose(history) if role=='train' else curriculum.ARMS[i%len(curriculum.ARMS)]
        m=run_goal(goal,seed+i,domain,layout,'guarded-mpc',model,None,max_steps);missions.append(m)
        history.append({'seed':seed+i,'domain':domain,'layout':layout,'goal':goal,'accepted':curriculum.accepted(m)})
        print(f'{role} {i+1}/{episodes} {domain} {layout}: {history[-1]["accepted"]}',flush=True)
    report={'kind':'v2_physical_collection','role':role,'model_sha256':sha(model_path),'max_steps':max_steps,'missions':missions,'schedule':history};save_json(out,report);return report

def check_sets(*collections):
    seen=set();hashes=set();budgets=set()
    for c,role in zip(collections,('train','val','holdout')):
        if c['kind']!='v2_physical_collection' or c['role']!=role or not c['missions']:raise ValueError('Invalid collection role')
        seeds=[m['seed'] for m in c['missions']];lo={'train':500000,'val':600000,'holdout':700000}[role]
        if len(set(seeds))!=len(seeds) or seen&set(seeds) or not all(lo<=s<lo+100000 for s in seeds):raise ValueError('Scene seed overlap or invalid role seed')
        seen.update(seeds);hashes.add(c['model_sha256']);budgets.add(c['max_steps'])
    if len(hashes)!=1 or len(budgets)!=1:raise ValueError('Incompatible collection settings')

def fit(train,val,out,epochs=15):
    dest=Path(out);t,v=read(train),read(val);check_sets(t,v);dest.mkdir(parents=True,exist_ok=False)
    tr,vr=graphwm.extract(t['missions']),graphwm.extract(v['missions']);g=graphwm.fit(tr,vr,dest/'graph.pt',epochs)
    skills=skill_learning.learn(t['missions']);save_json(dest/'skills.json',{'kind':'v2_context_skills','base_sha256':t['model_sha256'],'max_steps':t['max_steps'],**skills})
    result={'kind':'v2_candidate','base_sha256':t['model_sha256'],'train_sha256':sha(train),'val_sha256':sha(val),'graph_sha256':sha(dest/'graph.pt'),'skills_sha256':sha(dest/'skills.json'),'graph_validation':graphwm.evaluate(g,vr),'macro_count':len(skills['macros']),'deployment_authorized':False};save_json(dest/'fit.json',result);return result

def evaluate(train,val,holdout,candidate,out,rssm_path=None):
    new(out);t,v,h=map(read,(train,val,holdout));check_sets(t,v,h);p=Path(candidate);f=read(p/'fit.json')
    for file,expected in ((train,f['train_sha256']),(val,f['val_sha256']),(p/'graph.pt',f['graph_sha256']),(p/'skills.json',f['skills_sha256'])):
        if sha(file)!=expected:raise ValueError('Candidate provenance mismatch')
    metrics=graphwm.evaluate(graphwm.load_model(p/'graph.pt'),graphwm.extract(h['missions']));success=sum(curriculum.accepted(m) for m in h['missions'])
    result={'kind':'v2_shadow_holdout','holdout_sha256':sha(holdout),'graph_sha256':f['graph_sha256'],'metrics':metrics,'persistence_nonregression':bool(np.mean(metrics['node_rmse_m'][:3])<=np.mean(metrics['persistence_rmse_m'][:3])),'base_accepted':success,'missions':len(h['missions']),'deployment_authorized':False}
    result['node_nonregression'] = graphwm.per_object_nonregression(metrics)
    result['extraction_coverage'] = graphwm.extraction_coverage(h['missions'])
    result['all_object_nonregression'] = all(result['node_nonregression'][n] for n in ('orange', 'green'))
    if rssm_path:
        rm=rssm.load_model(rssm_path); rows=[r for m in h['missions'] for sk in m['skills'] for r in sk['trace'] if 'next_state' in r]
        t=lambda k:torch.tensor(np.asarray([r[k] for r in rows]),dtype=torch.float32)
        if rows: result['rssm_one_step']=rssm.metrics(rm,t('state'),t('action')[:,None],t('next_state')[:,None],torch.tensor([[float(r['info']['unsafe'])] for r in rows]))
        result['rssm_sha256']=sha(rssm_path)
    save_json(out,result);return result

def skill_model(path,base,max_steps=100):
    if not path:return SkillModel()
    s=read(path)
    if s['kind']!='v2_context_skills' or s['base_sha256']!=sha(base) or s['max_steps']!=max_steps:raise ValueError('Skill model mismatch')
    return skill_learning.ContextSkillModel(s['rows'])

def physical_verify(model_path,out,seed=800000,episodes=2,skill_path=None,max_steps=100):
    new(out)
    if episodes<1 or not 800000<=seed or seed+episodes>900000:raise ValueError('Use fresh acceptance seeds 800000–899999')
    torch.set_num_threads(1);model=load_model(model_path);rows=[];sk=skill_model(skill_path,model_path,max_steps)
    for i in range(episodes):
        for d,l,g in curriculum.ARMS:
            for method,sm in [('baseline',SkillModel()),('context',sk)] if skill_path else [('baseline',sk)]:
                m=run_goal(g,seed+i,d,l,'guarded-mpc',model,sm,max_steps);rows.append({'method':method,'goal':g,'accepted':curriculum.accepted(m),**summarize(m)})
    report={'kind':'v2_physical_acceptance','model_sha256':sha(model_path),'skills_sha256':sha(skill_path) if skill_path else None,'rows':rows,'all_gates_passed':all(r['accepted'] for r in rows),'deployment_authorized':False,'note':'RSSM/GNN are shadow models and are not authorized for control.'};save_json(out,report);return report

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);sp=p.add_subparsers(dest='cmd',required=True)
    r=sp.add_parser('rssm-train');r.add_argument('--data',default='local/v05/rgbd_chained.npz');r.add_argument('--split',default='local/v05/visual_model_chained.metrics.json');r.add_argument('--out',required=True);r.add_argument('--report',required=True);r.add_argument('--epochs',type=int,default=10)
    c=sp.add_parser('collect');c.add_argument('--model',default=DEFAULT_MODEL);c.add_argument('--role',choices=['train','val','holdout'],required=True);c.add_argument('--seed',type=int,required=True);c.add_argument('--episodes',type=int,default=8);c.add_argument('--out',required=True)
    f=sp.add_parser('fit');f.add_argument('--train',required=True);f.add_argument('--val',required=True);f.add_argument('--out',required=True);f.add_argument('--epochs',type=int,default=15)
    e=sp.add_parser('evaluate');e.add_argument('--train',required=True);e.add_argument('--val',required=True);e.add_argument('--holdout',required=True);e.add_argument('--candidate',required=True);e.add_argument('--out',required=True);e.add_argument('--rssm-path')
    v=sp.add_parser('verify');v.add_argument('--model',default=DEFAULT_MODEL);v.add_argument('--out',required=True);v.add_argument('--seed',type=int,default=800000);v.add_argument('--episodes',type=int,default=2);v.add_argument('--skill-path')
    a=sp.add_parser('run');a.add_argument('goal');a.add_argument('--model',default=DEFAULT_MODEL);a.add_argument('--seed',type=int,default=900000);a.add_argument('--domain',choices=['nominal','random','ood'],default='nominal');a.add_argument('--layout',choices=['lanes','blocked'],default='lanes');a.add_argument('--out',required=True);a.add_argument('--view',action='store_true');a.add_argument('--skill-path');a.add_argument('--rssm');a.add_argument('--graph')
    args=vars(p.parse_args(argv));cmd=args.pop('cmd')
    if cmd=='rssm-train':result=rssm.fit(**args)
    elif cmd=='collect':args['model_path']=args.pop('model');result=collect(**args);result={'missions':len(result['missions']),'role':result['role']}
    elif cmd=='fit':result=fit(**args)
    elif cmd=='evaluate':result=evaluate(**args)
    elif cmd=='verify':args['model_path']=args.pop('model');result=physical_verify(**args)
    else:
        new(args['out']);torch.set_num_threads(1);m=load_model(args['model']);sm=skill_model(args['skill_path'],args['model']);result=run_goal(args['goal'],args['seed'],args['domain'],args['layout'],'guarded-mpc',m,sm,view=args['view']);result['version']='2.0.0';result['base_sha256']=sha(args['model']);result['shadow']={}
        if args['graph']:
            rows=graphwm.extract([result]);result['shadow']['graph']=graphwm.evaluate(graphwm.load_model(args['graph']),rows) if rows else None
        if args['rssm']:
            rm=rssm.load_model(args['rssm']);rows=[r for s in result['skills'] for r in s['trace'] if 'next_state' in r]
            if rows:
                t=lambda k:torch.tensor(np.asarray([r[k] for r in rows]),dtype=torch.float32)
                result['shadow']['rssm']=rssm.metrics(rm,t('state'),t('action')[:,None],t('next_state')[:,None],torch.tensor([[float(r['info']['unsafe'])] for r in rows]))
        save_json(args['out'],result);result=summarize(result)|{'shadow':result['shadow']}
    print(json.dumps(result,ensure_ascii=False,indent=2));return 2 if (cmd=='verify' and not result['all_gates_passed']) or (cmd=='run' and not result['success']) else 0

if __name__=='__main__':raise SystemExit(main())
