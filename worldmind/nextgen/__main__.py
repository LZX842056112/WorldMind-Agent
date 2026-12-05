import argparse
import json
from pathlib import Path
from .research import fit_all,write

def main(argv=None):
    p=argparse.ArgumentParser(description='KineWeave 3.0 research CLI (CPU)');sp=p.add_subparsers(dest='cmd',required=True)
    r=sp.add_parser('run');r.add_argument('goal');r.add_argument('--seed',type=int,default=42);r.add_argument('--out',required=True);r.add_argument('--experimental-fusion');
    for name in ('train','baseline'):
        r=sp.add_parser(name)
        for role in ('train','val','holdout'):r.add_argument('--'+role,required=True)
        r.add_argument('--horizon',type=int,default=4);r.add_argument('--out',required=True)
        if name=='train':r.add_argument('--epochs',type=int,default=18)
        else:r.add_argument('--candidates',required=True);r.add_argument('--base',default='artifacts/v13_candidate.pt')
    r=sp.add_parser('collect-active');r.add_argument('--candidates',required=True);r.add_argument('--episodes',type=int,default=24);r.add_argument('--seed',type=int,default=900000);r.add_argument('--out',required=True)
    r=sp.add_parser('collect-workcell');r.add_argument('--role',choices=['train','val','holdout'],required=True);r.add_argument('--seed',type=int,required=True);r.add_argument('--episodes',type=int,default=12);r.add_argument('--out',required=True)
    r=sp.add_parser('benchmark');r.add_argument('--episodes',type=int,default=2);r.add_argument('--seed',type=int,default=1200000);r.add_argument('--experimental-fusion');r.add_argument('--out',required=True)
    r=sp.add_parser('risk-probe');r.add_argument('--candidates',required=True);r.add_argument('--seed',type=int,default=1400000);r.add_argument('--episodes',type=int,default=8);r.add_argument('--out',required=True)
    r=sp.add_parser('dual-reach');r.add_argument('--seed',type=int,default=42);r.add_argument('--steps',type=int,default=600);r.add_argument('--out',required=True)
    r=sp.add_parser('registry');r.add_argument('action',choices=['register','verify','status','rollback']);r.add_argument('--db',required=True);r.add_argument('--name');r.add_argument('--folder')
    a=p.parse_args(argv);cmd=a.cmd
    if cmd=='registry':
        from .registry import Registry
        r=Registry(a.db);result=r.register(a.name,a.folder) if a.action=='register' else r.verify(a.name) if a.action=='verify' else r.rollback() if a.action=='rollback' else r.read();print(json.dumps(result,indent=2));return 0
    if Path(a.out).exists():raise FileExistsError(a.out)
    if cmd=='train':fit_all([a.train,a.val,a.holdout],a.out,a.epochs,a.horizon);return 0
    if cmd=='collect-workcell':
        from .collection import collect
        collect(a.out,a.role,a.seed,a.episodes);return 0
    if cmd=='risk-probe':
        from .riskprobe import run
        run(a.candidates,a.out,a.seed,a.episodes);return 0
    if cmd=='collect-active':
        from .explore import collect
        collect(a.out,a.candidates,a.episodes,a.seed);return 0
    if cmd=='run':
        from .runtime import run_goals
        from .fusion import FusionScorer
        result=run_goals(a.goal,a.seed,fusion=FusionScorer(a.experimental_fusion) if a.experimental_fusion else None)
    elif cmd=='benchmark':
        from .benchmark import paired
        result=paired(a.seed,a.episodes,a.experimental_fusion)
    elif cmd=='dual-reach':
        from .armbench import run
        result=run(a.seed,a.steps)
    else:
        from .benchmark import baseline
        result=baseline([a.train,a.val,a.holdout],a.candidates,a.base,a.horizon)
    write(a.out,result);print(f'Report: {a.out}');return 2 if result.get('success') is False else 0

if __name__=='__main__':raise SystemExit(main())
