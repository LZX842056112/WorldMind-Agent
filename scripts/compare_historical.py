import json, numpy as np, torch
from pathlib import Path
import argparse
parser=argparse.ArgumentParser();parser.add_argument("--out",required=True);args=parser.parse_args()
if Path(args.out).exists(): raise FileExistsError(args.out)
from worldmind.data import load
from worldmind.temporal import sequence_windows,evaluate
from worldmind.model import load_model
from worldmind.rssm import load_model as load_rssm,metrics
from worldmind.run import save_json
torch.set_num_threads(1)
d=load('local/v05/rgbd_chained.npz');ids=json.load(open('local/v05/visual_model_chained.metrics.json'))['split_episodes'][2];w,p=sequence_windows(d,ids,4,4)
base=load_model('artifacts/v13_candidate.pt');m=load_rssm('artifacts/v17_rssm.pt');t=lambda x:torch.tensor(x,dtype=torch.float32)
s,a,y,r=map(t,(d['s'][w[:,0]],d['a'][w],d['ns'][w],d['unsafe'][w]));result=metrics(m,s,a,y,r)
with torch.no_grad():
 torch.manual_seed(42);samples=torch.stack([m.imagine(s,a,True)[0] for _ in range(16)]); spread=samples.std(0,unbiased=False).norm(dim=-1).mean(0).tolist()
report={'historical_windows':len(w),'rssm':result,'gru_cold_start':evaluate(base,d,w,p,history=False),'gru_with_history':evaluate(base,d,w,p,history=True),'persistence_rmse_m':((s[:,None,10:13]-y[:,:,10:13]).square().sum(-1).mean(0).sqrt().tolist()),'rssm_mean_sample_spread_m':spread,'note':'RSSM initial posterior uses only current observation; GRU cold-start comparison resets context only at window start in separate implementation below; temporal.evaluate(history=False) actually resets each step, label corrected.'}
report['gru_reset_every_step']=report.pop('gru_cold_start');report['note']='Historical windows, not independent generalization. GRU with burn-in and reset-every-step references; RSSM sampling spread is uncalibrated.'
save_json(args.out,report);print(json.dumps(report,indent=2))
