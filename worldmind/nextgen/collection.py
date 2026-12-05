"""Collect physical mixed workcell trajectories; keep verification and RGB-D distinct."""
from .benchmark import GOALS
from .runtime import run_goals
from .research import write
from ..continual import digest
from pathlib import Path

def collect(out,role,seed,episodes=12):
    limits={'train':1000000,'val':1100000,'holdout':1300000}
    lo=limits.get(role)
    if lo is None or episodes<3 or not lo<=seed or seed+episodes>lo+100000:raise ValueError('Use role-specific mixed scene seed range and >=3 episodes')
    if Path(out).exists():raise FileExistsError(out)
    missions=[]
    for i in range(episodes):
        m=run_goals(GOALS[i%len(GOALS)],seed+i);m.update(domain='nominal',layout='mixed',instruction=GOALS[i%len(GOALS)])
        missions.append(m);print(role,i+1,m['success'],flush=True)
    result={'kind':'v2_physical_collection','role':role,'model_sha256':digest('artifacts/v13_candidate.pt'),'max_steps':100,'missions':missions,'note':'RGB-D cube positions, simulator fruit positions, placement truth separately tagged'}
    write(out,result);return result
