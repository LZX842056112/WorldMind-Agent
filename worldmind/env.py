"""MuJoCo contact dynamics. No rendering required for physics."""
from pathlib import Path
import numpy as np
from .spec import NOMINAL_PARAMETERS, STATE, at_goal, decode_action

class ArmEnv:
    def __init__(self, task='push', domain='random', max_steps=100, substeps=50):
        if task not in ('push','grasp') or domain not in ('nominal','random','ood'):
            raise ValueError('Unknown task/domain')
        if max_steps < 1 or substeps < 1: raise ValueError('Positive steps required')
        try:
            import mujoco as mj
        except ImportError as exc:
            raise RuntimeError('Install mujoco using requirements.txt') from exc
        self.mj, self.task, self.domain = mj, task, domain
        self.max_steps, self.substeps = max_steps, substeps
        self.model = mj.MjModel.from_xml_path(str(Path(__file__).parent / 'assets' / 'arm.xml'))
        self.data = mj.MjData(self.model)
        self.cube = self.model.body('cube').id
        self.cg = self.model.geom('cube_geom').id
        self.table = self.model.geom('table').id
        self.pads = {self.model.geom(n).id for n in ('left_pad','right_pad')}
        self.hand_geoms = self.pads | {self.model.geom('palm').id}
        self.base_mass = float(self.model.body_mass[self.cube])
        self.base_inertia = self.model.body_inertia[self.cube].copy()
        assert self.model.nq == 12 and self.model.nv == 11 and self.model.nu == 5

    def configure_physics(self, mass, friction):
        """Set the cube mass and common sliding friction for this simulator."""
        self.mass, self.friction = float(mass), float(friction)
        m = self.model
        m.body_mass[self.cube] = self.mass
        m.body_inertia[self.cube] = self.base_inertia * self.mass / self.base_mass
        # Set each contact surface so the combining rule cannot mask the new value.
        for geom in (*self.pads, self.table, self.cg):
            m.geom_friction[geom, 0] = self.friction
        self.mj.mj_setConst(m, self.data)

    def reset(self, seed=0):
        rng = np.random.default_rng(seed)
        m,d,mj = self.model,self.data,self.mj
        if self.domain == 'nominal':
            mass, friction = NOMINAL_PARAMETERS
        elif self.domain == 'random':
            mass, friction = rng.uniform(.045,.12), rng.uniform(.65,1.3)
        else:
            mass, friction = rng.uniform(.14,.20), rng.uniform(.35,.55)
        self.configure_physics(mass, friction)
        mj.mj_resetData(m,d)
        x,y = rng.uniform(-.14,-.08),rng.uniform(-.075,.075)
        self.goal = np.array([rng.uniform(.13,.20),y,.025] if self.task=='push' else [x,y,.17],np.float32)
        m.site_pos[m.site('goal').id] = self.goal
        d.qpos[:5] = [-.25,0,.18,0,0]
        d.qpos[5:12] = [x,y,.026,1,0,0,0]
        d.ctrl[:] = d.qpos[:5]
        mj.mj_forward(m,d)
        for _ in range(50): mj.mj_step(m,d)
        self.steps,self.hold = 0,0
        self.done = False
        return self.observe()

    def begin_grasp(self, cube_xy=None):
        """Set the next skill's goal without resetting the scene."""
        if self.task != "push" or not self.done or self.hold < 3:
            raise RuntimeError("Grasp can follow only a completed push.")
        xy = np.asarray(self.data.qpos[5:7] if cube_xy is None else cube_xy, dtype=np.float32)
        if xy.shape != (2,) or not np.isfinite(xy).all():
            raise ValueError("Expected a finite tabletop cube position.")
        self.task = "grasp"
        self.goal = np.array([*xy, .17], np.float32)
        self.model.site_pos[self.model.site("goal").id] = self.goal
        self.mj.mj_forward(self.model, self.data)
        self.steps = self.hold = 0
        self.done = False

    def snapshot(self):
        """Capture the integration state at a skill boundary."""
        flags = self.mj.mjtState.mjSTATE_INTEGRATION
        state = np.empty(self.mj.mj_stateSize(self.model, flags))
        self.mj.mj_getState(self.model, self.data, state, flags)
        return state

    def restore(self, state):
        """Retry the current skill from its saved starting state."""
        flags = self.mj.mjtState.mjSTATE_INTEGRATION
        self.mj.mj_setState(self.model, self.data, state, flags)
        self.mj.mj_forward(self.model, self.data)
        self.steps = self.hold = 0
        self.done = False

    def observe(self):
        d=self.data
        s=np.concatenate((d.qpos[:5],d.qvel[:5],d.qpos[5:12],d.qvel[5:11],self.goal,[self.mass,self.friction,float(self.task=='grasp')])).astype(np.float32)
        assert s.shape == (STATE,)
        return s

    def contacts(self):
        hits=set(); unsafe=False
        for i in range(self.data.ncon):
            c=self.data.contact[i]
            pair={int(c.geom1),int(c.geom2)}
            if self.cg in pair: hits |= pair & self.pads
            if self.table in pair and pair & self.hand_geoms: unsafe=True
        return len(hits)==2,unsafe

    def _advance(self, action):
        """Advance the same physics state for a skill or its placement phase."""
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (4,) or not np.isfinite(action).all():
            raise ValueError('Expected four finite control values')
        u=decode_action(action)
        self.data.ctrl[:] = [*u[:3],u[3],u[3]]
        unsafe=False
        for _ in range(self.substeps):
            self.mj.mj_step(self.model,self.data)
            if not (np.isfinite(self.data.qpos).all() and np.isfinite(self.data.qvel).all()):
                raise FloatingPointError('Nonfinite MuJoCo integration state')
            unsafe |= self.contacts()[1]
        return unsafe

    def step(self, action):
        if self.done: raise RuntimeError('Reset before stepping finished episode')
        unsafe=self._advance(action)
        self.steps+=1
        s=self.observe(); both,_=self.contacts()
        finite=bool(np.isfinite(s).all())
        failure=not finite or bool(abs(s[10])>.41 or abs(s[11])>.34 or s[12]<-.03)
        if not finite: raise FloatingPointError('Nonfinite MuJoCo state')
        if self.task=='push':
            hit=at_goal(s[10:13],self.goal)
        else:
            hit=bool(s[12]>.14 and np.linalg.norm(s[10:12]-self.goal[:2])<.08 and both)
        self.hold=self.hold+1 if hit and not failure else 0
        success=self.hold>=3
        self.done=success or failure or self.steps>=self.max_steps
        return s, self.done, {'success':success,'failure':failure,'unsafe':bool(unsafe),'bilateral':both,'distance':float(np.linalg.norm(s[10:13]-self.goal)),'timeout':self.steps>=self.max_steps and not (success or failure)}
