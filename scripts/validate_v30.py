"""Unified acceptance driver. Run from the project root with the project Python.
No stage silently replaces a controller or reuses an existing result directory.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out');p.add_argument('--offline',action='store_true');p.add_argument('--train-episodes',type=int,default=12);p.add_argument('--val-episodes',type=int,default=6);p.add_argument('--holdout-episodes',type=int,default=6);p.add_argument('--episodes',type=int,default=2);p.add_argument('--epochs',type=int,default=18);p.add_argument('--seed-offset',type=int,default=0);p.add_argument('--browser',action='store_true',help='Run Playwright against separately started Studio');a=p.parse_args()
    if not 0<=a.seed_offset<90000 or min(a.train_episodes,a.val_episodes,a.holdout_episodes)<3 or min(a.episodes,a.epochs)<1:p.error('Invalid budgets or seed offset')
    os.chdir(ROOT);out=Path(a.out or ('local/v30/acceptance-'+datetime.datetime.now().strftime('%Y%m%d-%H%M%S-%f'))).resolve();out.mkdir(parents=True,exist_ok=False)
    status={'version':'3.0.0-rc1','offline_only':a.offline,'stages':{},'physical_acceptance_passed':False,'research_control_authorized':False}
    def save(): (out/'summary.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    def stage(name,args,depends=()):
        if any(status['stages'].get(d,{}).get('exit_code')!=0 for d in depends):
            status['stages'][name]={'status':'blocked_by_prerequisite','depends':list(depends)};save();return False
        print('===',name,'===',flush=True)
        with (out/(name+'.log')).open('w',encoding='utf-8') as f:
            try:code=subprocess.run(args,cwd=ROOT,stdout=f,stderr=subprocess.STDOUT).returncode
            except OSError as e:f.write(str(e));code=127
        status['stages'][name]={'status':'passed' if code==0 else 'failed','exit_code':code,'log':name+'.log'};save();return code==0
    def py(name,*args,depends=()):return stage(name,[sys.executable,*map(str,args)],depends)
    def ng(name,*args,depends=()):return py(name,'-m','worldmind.nextgen',*args,depends=depends)
    try:
        py('core','-m','unittest','discover','-s','tests','-v')
        if a.offline:
            hist=ROOT/'local/v20/validation-20261203-214428-508'
            ng('historical_baseline','baseline','--train',hist/'train.json','--val',hist/'val.json','--holdout',hist/'holdout.json','--candidates','artifacts/v30_candidates','--out',out/'historical_baseline.json')
            status['offline_checks_passed']=all(v.get('exit_code')==0 for v in status['stages'].values());return 0 if status['offline_checks_passed'] else 1
        py('dependencies','-c','import torch,mujoco,langgraph,fastapi,pytest,httpx;print(torch.__version__,mujoco.__version__)')
        py('full_tests','-m','pytest','-q','tests','worldmind/studio/tests','worldmind/chroma/tests','-o','junit_family=xunit2',f'--junitxml={out / "tests.xml"}',depends=('dependencies',))
        py('legacy_workcell','-m','worldmind.workcell','--seed',42,'--out',out/'legacy_workcell.json',depends=('dependencies',))
        ng('dual_reach','dual-reach','--seed',42+a.seed_offset,'--out',out/'dual_reach.json',depends=('dependencies',))
        ng('active_collection','collect-active','--candidates','artifacts/v30_candidates','--episodes',a.train_episodes,'--seed',900000+a.seed_offset,'--out',out/'active_train.json',depends=('dependencies',))
        for role,base,n in [('train',1000000,a.train_episodes),('val',1100000,a.val_episodes),('holdout',1300000,a.holdout_episodes)]:
            ng('mixed_'+role,'collect-workcell','--role',role,'--seed',base+a.seed_offset,'--episodes',n,'--out',out/(role+'.json'),depends=('dependencies',))
        paths=['--train',out/'train.json','--val',out/'val.json','--holdout',out/'holdout.json']
        ng('fit','train',*paths,'--epochs',a.epochs,'--out',out/'candidate',depends=('mixed_train','mixed_val','mixed_holdout'))
        ng('baseline','baseline',*paths,'--candidates',out/'candidate','--out',out/'baseline.json',depends=('fit',))
        ng('registry','registry','register','--db',out/'registry.json','--name','candidate','--folder',out/'candidate',depends=('fit',))
        # Candidate scoring is explicitly experimental, not the Studio default.
        ng('paired','benchmark','--experimental-fusion',out/'candidate','--episodes',a.episodes,'--seed',1200000+a.seed_offset,'--out',out/'paired.json',depends=('fit',))
        ng('risk_probe','risk-probe','--candidates',out/'candidate','--seed',1400000+a.seed_offset,'--out',out/'risk_probe.json',depends=('fit',))
        if a.browser:
            npm='npm.cmd' if os.name=='nt' else 'npm'
            stage('web_install',[npm,'--prefix','apps/web','ci']);stage('web_build',[npm,'--prefix','apps/web','run','build'],('web_install',));stage('browser',[npm,'--prefix','apps/web','run','test:e2e'],('web_build',))
        else: status['stages']['browser']={'status':'not_requested'}
        checks=('full_tests','legacy_workcell','dual_reach','active_collection','mixed_train','mixed_val','mixed_holdout','fit','baseline','registry','paired')
        completed=all(status['stages'].get(k,{}).get('exit_code')==0 for k in checks)
        if completed:
            b=json.loads((out/'paired.json').read_text());r=json.loads((out/'candidate/report.json').read_text());g=b['summary']['gru'];f=b['summary']['fusion'];
            status['runtime_gate']=bool(g['successes']==g['n'] and not g['unsafe_steps'] and not g['extra_contact_steps'])
            status['fusion_nonregression']=bool(f['successes']>=g['successes'] and f['unsafe_steps']<=g['unsafe_steps'] and f['extra_contact_steps']<=g['extra_contact_steps'] and f['fusion_calls']>0 and not b['paired_discordance']['losses'])
            status['graph_prediction_gate']=r['models']['graph']['holdout']['all_object_nonregression']
            status['risk_calibration_supported']=all(r['models'][k][split]['risk']['calibration_supported'] for k in ('rssm','graph') for split in ('validation','holdout'))
            status['physical_acceptance_passed']=bool(status['runtime_gate'] and status['fusion_nonregression'] and (not a.browser or status['stages']['browser'].get('exit_code')==0))
        # This diagnostic is not calibration: no automatic authorization.
        if status['stages'].get('risk_probe',{}).get('exit_code')==0:
            risk=json.loads((out/'risk_probe.json').read_text());status['stress_risk_two_classes']=risk['two_classes_present']
        status['all_gates_passed']=bool(status['physical_acceptance_passed'] and status.get('graph_prediction_gate') and status.get('risk_calibration_supported') and status.get('stress_risk_two_classes'))
        status['note']='Physical gate is separate from research and product acceptance. No learned risk deployment. Browser optional; full-state/RGB-D provenance, dual-arm reach only, and graph scene coverage require review.'
        return 0 if status['all_gates_passed'] else 2
    finally:save();print('Acceptance report:',out/'summary.json')

if __name__=='__main__':raise SystemExit(main())
