"""Independent articulated dual-arm reach benchmark. No grasp/handover claim."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np

ASSET=Path(__file__).resolve().parents[1]/'assets'/'dual_reach.xml'

def validate_xml():
    root=ET.parse(ASSET).getroot()
    return len(root.findall('.//joint')),len(root.findall('./actuator/position'))

def run(seed=42,steps=600):
    import mujoco as mj
    if steps<1:raise ValueError('Positive step budget required')
    model=mj.MjModel.from_xml_path(str(ASSET));d=mj.MjData(model);rng=np.random.default_rng(seed)
    targets={'left':np.array([-.24,.25,.22])+rng.uniform(-.02,.02,3),'right':np.array([.24,.25,.22])+rng.uniform(-.02,.02,3)}
    # Non-collinear initial configuration avoids singular straight-arm pose.
    d.qpos[:]=[0.,-.35,1.15,0.,-.35,1.15];d.ctrl[:]=d.qpos; mj.mj_forward(model,d)
    errors=[];contact_steps=0
    for _ in range(steps):
        for k,name in enumerate(targets):
            sid=model.site(name+'_tip').id; j=np.zeros((3,model.nv));r=j.copy();mj.mj_jacSite(model,d,j,r,sid)
            sl=slice(k*3,k*3+3);J=j[:,sl];err=targets[name]-d.site_xpos[sid]
            dq=J.T@np.linalg.solve(J@J.T+.003*np.eye(3),err)
            d.ctrl[sl]=np.clip(d.qpos[sl]+np.clip(dq,-.10,.10),model.jnt_range[sl,0],model.jnt_range[sl,1])
        mj.mj_step(model,d)
        if not np.isfinite(d.qpos).all():raise FloatingPointError('Nonfinite joint state')
        contact_steps+=int(d.ncon>0)
        errors.append([float(np.linalg.norm(targets[n]-d.site(n+'_tip').xpos)) for n in targets])
    final=dict(zip(targets,errors[-1]));return {'seed':seed,'steps':steps,'task':'articulated_dual_reach_only','success':all(x<=.025 for x in final.values()) and contact_steps==0,'target_m':{n:v.tolist() for n,v in targets.items()},'final_error_m':final,'contact_steps':contact_steps,'trace_error_m':errors}
