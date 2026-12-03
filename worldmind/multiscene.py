"""Separate multi-object MuJoCo backend. Preserve the V1.3 single-object API."""
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from .env import ArmEnv
from .spec import STATE,NOMINAL_PARAMETERS
from .scene import Node, OBJECTS, HALF, CLEAR_Z
from .vision import RGBDObserver, CubeNotVisible, IMAGE_SIZE, CAMERAS

COLORS={'orange':'0.9 0.35 0.12 1','green':'0.12 0.75 0.20 1'}


def scene_xml():
    root=ET.parse(Path(__file__).parent/'assets'/'arm.xml').getroot()
    world=root.find('worldbody'); cube=world.find("body[@name='cube']"); world.remove(cube)
    for name,y in zip(OBJECTS,(-.17,.17)):
        body=ET.SubElement(world,'body',name=name,pos=f'-.11 {y} .026')
        ET.SubElement(body,'freejoint',name=name+'_free')
        ET.SubElement(body,'geom',name=name+'_geom',type='box',size='.025 .025 .025',mass='.08',rgba=COLORS[name])
    ET.SubElement(world,'geom',name='obstacle',type='box',pos='0 0 .07',size='.035 .035 .07',rgba='.35 .35 .38 1')
    return ET.tostring(root,encoding='unicode')


class MultiEnv(ArmEnv):
    def __init__(self,domain='random',layout='lanes',max_steps=100,substeps=50,*,xml=None,extra_objects=()):
        if domain not in ('nominal','random','ood') or layout not in ('lanes','blocked') or min(max_steps,substeps)<1:
            raise ValueError('Invalid domain/layout/steps')
        import mujoco as mj
        self.mj=mj; self.domain=domain; self.layout=layout; self.max_steps=max_steps; self.substeps=substeps
        self.model=mj.MjModel.from_xml_string(scene_xml() if xml is None else xml); self.data=mj.MjData(self.model)
        m=self.model
        self.ids={name:(m.body(name).id,m.geom(name+'_geom').id,int(m.jnt_qposadr[m.joint(name+'_free').id]),int(m.jnt_dofadr[m.joint(name+'_free').id])) for name in (*OBJECTS, *extra_objects)}
        self.table=m.geom('table').id; self.obstacle=m.geom('obstacle').id
        self.pads={m.geom(n).id for n in ('left_pad','right_pad')}; self.hand_geoms=self.pads|{m.geom('palm').id}
        self.base={n:(float(m.body_mass[b]),m.body_inertia[b].copy()) for n,(b,g,q,v) in self.ids.items()}
        self.params={}; self.goals={}; self.target=None; self.task='push'; self.done=True
        self.extra_contacts=set()
        self.placement_support=None

    def reset(self,seed=0):
        rng=np.random.default_rng(seed); m,d,mj=self.model,self.data,self.mj
        mj.mj_resetData(m,d); self.target=None; self.done=True
        for name in self.ids:
            b,g,q,v=self.ids[name]; old_mass,inertia=self.base[name]
            mass,friction=(NOMINAL_PARAMETERS if self.domain=='nominal' else (rng.uniform(.045,.12),rng.uniform(.65,1.3)) if self.domain=='random' else (rng.uniform(.14,.20),rng.uniform(.35,.55)))
            self.params[name]=(float(mass),float(friction)); m.body_mass[b]=mass; m.body_inertia[b]=inertia*mass/old_mass
            # Higher priority on cube surfaces gives object-specific friction.
            m.geom_priority[g]=1; m.geom_friction[g,0]=friction
        m.geom_pos[self.obstacle]=[0,-.17 if self.layout=='blocked' else 0,.07]
        mj.mj_setConst(m,d); mj.mj_resetData(m,d)
        for name,lane in zip(OBJECTS,(-.17,.17)):
            b,g,q,v=self.ids[name]; y=lane+rng.uniform(-.008,.008)
            d.qpos[q:q+7]=[rng.uniform(-.15,-.10),y,.026,1,0,0,0]
            self.goals[name]=np.array([rng.uniform(.13,.19),y,.025],np.float32)
        d.qpos[:5]=[-.25,0,.23,0,0]; d.ctrl[:]=d.qpos[:5]; mj.mj_forward(m,d)
        for _ in range(50): mj.mj_step(m,d)
        self.select('orange','push'); return self.observe()

    def position(self,name):
        q=self.ids[name][2]; return self.data.qpos[q:q+3].copy()

    def select(self,name,task,observed_position=None,*,clear_after_push=False):
        if name not in self.ids or task not in ('push','grasp') or (task=='push' and name not in self.goals):
            raise ValueError('Unknown skill')
        self.target=name; self.task=task
        self.placement_support=None
        self.clear_after_push = clear_after_push and task == 'push'
        self.cube,self.cg,self.q,self.v=self.ids[name]; self.mass,self.friction=self.params[name]
        xy=self.position(name) if observed_position is None else np.asarray(observed_position)
        self.goal=self.goals[name].copy() if task=='push' else np.array([*xy[:2],.17],np.float32)
        self.model.site_pos[self.model.site('goal').id]=self.goal
        self.mj.mj_forward(self.model,self.data)
        self.steps=self.hold=0; self.done=False; self.extra_contacts=set()
        self.other_start={n:self.position(n) for n in self.ids if n!=name}

    def observe(self):
        d=self.data
        s=np.concatenate((d.qpos[:5],d.qvel[:5],d.qpos[self.q:self.q+7],d.qvel[self.v:self.v+6],self.goal,[self.mass,self.friction,float(self.task=='grasp')])).astype(np.float32)
        assert s.shape==(STATE,)
        return s

    def obstacle_node(self):
        p=self.model.geom_pos[self.obstacle]; size=self.model.geom_size[self.obstacle]
        return Node('obstacle',tuple(map(float,p)),float(np.linalg.norm(size[:2])),float(p[2]+size[2]),'obstacle')

    def contacts(self):
        hits=set(); unsafe=False
        others={g:n for n,(b,g,q,v) in self.ids.items() if n!=self.target}
        for i in range(self.data.ncon):
            c=self.data.contact[i]; pair={int(c.geom1),int(c.geom2)}
            if self.cg in pair: hits |= pair&self.pads
            if self.table in pair and pair&self.hand_geoms: unsafe=True
            if self.obstacle in pair and (pair&self.hand_geoms or self.cg in pair or pair&others.keys()): self.extra_contacts.add('obstacle')
            for g,n in others.items():
                if g in pair and (pair&self.hand_geoms or (self.cg in pair and n!=self.placement_support)):
                    self.extra_contacts.add(n)
        return len(hits)==2,unsafe

    def step(self,action):
        self.extra_contacts=set()
        s,done,info=super().step(action)
        if self.clear_after_push and info['success'] and s[2] < CLEAR_Z - .012:
            # Keep the push target active until the hand clears the scene.
            done = self.done = self.steps >= self.max_steps
            info.update(success=False, timeout=done, retreat_required=True)
        drift=max(float(np.linalg.norm(self.position(n)-p)) for n,p in self.other_start.items())
        info.update(extra_contacts=sorted(self.extra_contacts),non_target_drift_m=drift)
        return s,done,info


def color_points(rgb,depth,rotation,origin,fovy,name):
    r,g,b=rgb.astype(np.int16).transpose(2,0,1)
    if name=='orange': mask=(r-g>=32)&(g-b>=12)&(r>=70)
    elif name=='green': mask=(g-r>=35)&(g-b>=30)&(g>=70)
    else: raise ValueError('Unknown color')
    row,col=np.where(mask&np.isfinite(depth)&(depth>0)); h,w=depth.shape
    focal=h/(2*np.tan(np.deg2rad(fovy)/2)); z=depth[row,col]
    pts=np.column_stack(((col+.5-w/2)*z/focal,(h/2-row-.5)*z/focal,-z))@rotation.T+origin
    return pts[pts[:,2]>=-.004]


class MultiObserver(RGBDObserver):
    """Render each camera once; separate color clouds, fail closed on missing ID."""
    def locate_all(self):
        e=self.env; e.mj.mj_kinematics(e.model,e.data)
        clouds={n:[] for n in OBJECTS}
        for cid in self.camera_ids:
            rgb,depth=self.capture(cid)
            for n in OBJECTS:
                pts=color_points(rgb,depth,e.data.cam_xmat[cid].reshape(3,3),e.data.cam_xpos[cid],e.model.cam_fovy[cid],n)
                if len(pts)>=3: clouds[n].append(pts)
        positions={}
        for n,parts in clouds.items():
            if not parts: raise CubeNotVisible('Missing object: '+n)
            pts=np.concatenate(parts); median=np.median(pts,axis=0)
            pts=pts[np.linalg.norm(pts-median,axis=1)<=.068]
            if len(pts)<3: raise CubeNotVisible('Inconsistent object: '+n)
            lo,hi=pts.min(0),pts.max(0); center=(lo+hi)/2; center[2]=max(.024,hi[2]-HALF)
            positions[n]=center.astype(np.float32)
        return positions

    def observe_all(self):
        return self.locate_all()

    def project(self,positions,parameters):
        e=self.env; pos=positions[e.target]; t=e.data.time
        s=np.zeros(STATE,np.float32); s[:5]=e.data.qpos[:5]; s[5:10]=e.data.qvel[:5]
        s[10:13]=pos; s[13]=1
        if self.previous_time is not None and t>self.previous_time:
            s[17:20]=(pos-self.previous_position)/(t-self.previous_time)
        s[23:26]=e.goal; s[26:28]=parameters; s[28]=float(e.task=='grasp')
        self.previous_position=pos.copy(); self.previous_time=t
        return s

    def reset_history(self):
        self.previous_position=self.previous_time=None


def nodes_from(positions,env):
    nodes=[Node(n,tuple(map(float,p)),HALF*2**.5,float(p[2]+HALF)) for n,p in positions.items()]
    nodes.append(env.obstacle_node())
    nodes.extend(Node(n+'_goal',tuple(map(float,p)),.04,float(p[2]),'goal') for n,p in env.goals.items())
    return nodes
