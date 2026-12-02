import unittest,tempfile,importlib.util
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from worldmind.spec import STATE,ACTION,LOW,HIGH,decode_action,encode_action
from worldmind.agent import TaskAgent,reference
from worldmind.data import split_episodes,windows
from worldmind.model import Dynamics,train,load_model
from worldmind.planning import CEM

class Core(unittest.TestCase):
    def test_xml_wellformed(self):
        root=ET.parse(Path(__file__).parents[1]/'worldmind/assets/arm.xml').getroot()
        self.assertEqual(len(root.findall('actuator/position')),5)
    def test_action(self):
        np.testing.assert_allclose(decode_action(encode_action((LOW+HIGH)/2)),(LOW+HIGH)/2,atol=1e-6)
        with self.assertRaises(ValueError): decode_action([np.nan,0,0,0])
    def test_phase(self):
        s=np.zeros(STATE,np.float32); s[10:13]=[-.1,0,.025]; s[23:26]=[.15,0,.025]
        a=TaskAgent('push'); s[:3]=reference(s,'approach')[:3]; self.assertEqual(a.update(s),'descend'); s[:3]=reference(s,'descend')[:3]; self.assertEqual(a.update(s),'push')
    def test_windows(self):
        d={'episode':np.repeat(np.arange(10),6),'step':np.tile(np.arange(6),10)}; ids=split_episodes(d); self.assertEqual(len(set(ids[0])&set(ids[1])),0)
        for idx in windows(d,ids[0],4): self.assertEqual(len(set(d['episode'][idx])),1)
    def test_model_and_cem(self):
        torch.set_num_threads(1); m=Dynamics(16,2); s=np.zeros(STATE,np.float32); s[2]=.16; s[10:13]=[-.1,0,.025]; s[13]=1; s[23:26]=[.16,0,.025]
        ns,r,u=m.predict(s[None],np.zeros((1,ACTION),np.float32)); self.assertEqual(ns.shape,(1,STATE)); np.testing.assert_allclose(ns[0,23:],s[23:]); self.assertAlmostEqual(np.linalg.norm(ns[0,13:17]),1,places=5)
        a=CEM(m,2,8,2).plan(s,'approach'); self.assertEqual(a.shape,(ACTION,)); self.assertTrue(np.isfinite(a).all() and (abs(a)<=1).all())
    def test_training_roundtrip_synthetic(self):
        # Synthetic numerical fixture only; never a robotics benchmark or shipped dataset.
        rng=np.random.default_rng(5); s=np.zeros((60,STATE),np.float32); s[:,13]=1; s[:,23:26]=[.16,0,.025]; s[:,26:28]=[.08,1]; a=rng.uniform(-1,1,(60,ACTION)).astype(np.float32); ns=s.copy(); ns[:,:3]+=.01*a[:,:3]
        with tempfile.TemporaryDirectory() as d:
            p=Path(d); np.savez(p/'data.npz',s=s,a=a,ns=ns,unsafe=np.zeros(60),episode=np.repeat(np.arange(10),6),step=np.tile(np.arange(6),10)); train(p/'data.npz',p/'model.pt',epochs=2,hidden=16,members=2,horizon=2); m=load_model(p/'model.pt'); self.assertTrue(np.isfinite(m.predict(s[:2],a[:2])[0]).all())

@unittest.skipUnless(importlib.util.find_spec('mujoco'),'MuJoCo unavailable; physics not verified')
class Physics(unittest.TestCase):
    def test_reset_and_step(self):
        from worldmind.env import ArmEnv
        for task in ('push','grasp'):
            env=ArmEnv(task,max_steps=5); s=env.reset(7); np.testing.assert_allclose(s,env.reset(7),atol=1e-6); a=encode_action([-.2,0,.15,0]); ns,done,info=env.step(a); self.assertEqual(ns.shape,(STATE,)); self.assertTrue(np.isfinite(ns).all()); self.assertFalse(done)
    def test_randomized_parameters(self):
        from worldmind.env import ArmEnv
        env=ArmEnv(domain='random'); s=env.reset(10); t=env.reset(11); self.assertNotEqual(float(s[26]),float(t[26])); self.assertAlmostEqual(float(t[26]),float(env.model.body_mass[env.cube]),places=6)
    def test_scripted_both(self):
        from worldmind.run import run
        for task in ('push','grasp'):
            r=run(task,'nominal',42,max_steps=100)
            # Intentional acceptance gate: fail clearly if task cannot be completed.
            self.assertTrue(r['success'],f'{task} failed: {r["distance"]:.3f}m after {r["steps"]} steps')

if __name__=='__main__': unittest.main()
