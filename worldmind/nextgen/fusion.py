"""Explicit experimental simulation-only CEM sequence scoring.
GRU stage costs and physical guards remain in place. No deployment authorization.
"""
import numpy as np
import torch
from .data import frame
from .research import load
from ..scene import graph

class FusionScorer:
    def __init__(self, root):
        from pathlib import Path
        import json
        from ..continual import digest
        root=Path(root); report=json.loads((root/'report.json').read_text(encoding='utf-8'))
        for k in ('graph','rssm'):
            if digest(root/(k+'.pt'))!=report['models'][k]['model_sha256']: raise ValueError('Candidate hash mismatch')
        self.graph=load(Path(root)/'graph.pt','graph'); self.rssm=load(Path(root)/'rssm.pt','rssm')
        self.calls=0
    def bind(self,nodes,target):
        self.nodes=tuple(nodes);self.target=target
    @torch.no_grad()
    def __call__(self,state,sequences):
        n,h,_=sequences.shape
        ids,pos,feat,moving=frame(graph(self.nodes),state[:3]); i=ids.index(self.target)
        # Graph forecast uses current observations; RSSM uses projected state.
        a=torch.tensor(sequences,dtype=torch.float32); s=torch.tensor(state,dtype=torch.float32).expand(n,-1)
        p=torch.tensor(pos).expand(n,-1,-1).clone(); f=torch.tensor(feat).expand(n,-1,-1)
        mask=torch.ones(n,len(ids),dtype=torch.bool); mv=torch.tensor(moving).expand(n,-1); focus=torch.tensor([float(k==self.target) for k in ids]).expand(n,-1)
        gp,_=self.graph(dict(pos=p,features=f,mask=mask,moving=mv,focus=focus,a=a))
        rp,_=self.rssm.imagine(s,a)
        disagreement=(gp[:,:,i]-rp[:,:,10:13]).norm(dim=-1).mean(1)
        others=[j for j,k in enumerate(ids) if k not in ('hand',self.target) and moving[j]]
        drift=(gp[:,:,others]-p[:,None,others]).norm(dim=-1).mean((1,2)) if others else torch.zeros(n)
        # No learned collision probabilities: source data has zero positives.
        self.calls+=1
        cost=.5*disagreement+1.0*drift
        return cost.numpy()
