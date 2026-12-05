"""Local candidate registry. Model activation remains explicit and fail closed."""
import json
from pathlib import Path
import os
import tempfile
from ..continual import digest

class Registry:
    def __init__(self,path):self.path=Path(path)
    def read(self):
        return json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {'active':'legacy-gru','candidates':{}}
    def save(self,d):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile(mode='w',encoding='utf-8',dir=self.path.parent,delete=False) as f:
            json.dump(d,f,indent=2,allow_nan=False);tmp=f.name
        os.replace(tmp,self.path)
    def register(self,name,folder):
        folder=Path(folder).resolve();r=json.loads((folder/'report.json').read_text(encoding='utf-8'))
        if not name or '/' in name or '\\' in name:raise ValueError('Invalid candidate name')
        d=self.read()
        if name in d['candidates']:raise ValueError('Candidate already registered')
        files={}
        for k in ('graph','rssm','jepa'):
            p=folder/(k+'.pt');sha=digest(p)
            if sha!=r['models'][k]['model_sha256']:raise ValueError('Checkpoint hash mismatch')
            files[k]=sha
        d['candidates'][name]={'folder':str(folder),'report_sha256':digest(folder/'report.json'),'hashes':files,'status':'research-only','control_authorized':False}
        self.save(d);return d
    def verify(self,name):
        c=self.read()['candidates'][name];p=Path(c['folder'])
        if digest(p/'report.json')!=c['report_sha256'] or any(digest(p/(k+'.pt'))!=v for k,v in c['hashes'].items()):raise ValueError('Registered artifact changed')
        return c
    def rollback(self):
        d=self.read();d['active']='legacy-gru';self.save(d);return d
    def activate(self,name):
        # Research candidates lack production control approval and calibrated risk.
        self.verify(name);raise ValueError('Research candidate not authorized; keep legacy-gru')
