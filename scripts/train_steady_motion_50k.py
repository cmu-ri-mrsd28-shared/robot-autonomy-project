"""One fresh 100k CrossQ run. Invoke explicitly; never resumes or overwrites."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from sb3_contrib import CrossQ
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from catchbox.core import Throw
from steady_motion_sensing import SteadyMotionObservationCore, steady_motion_gym_env

OUT=Path('results/steady-and-soft-100k')
BANKS=Path(__file__).resolve().parents[1]/'data/steady-motion-evaluation'

def main():
    for p in [BANKS/'movement-required.json', BANKS/'overhead-drops.json']:
        if not p.is_file(): raise FileNotFoundError(p)
    OUT.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4); torch.set_num_interop_threads(1)
    env=steady_motion_gym_env(seed=20270522,training=True,total_steps=100000)
    model=CrossQ('MlpPolicy',env,learning_rate=.001,buffer_size=250000,learning_starts=1000,
        batch_size=256,gamma=.99,train_freq=1,gradient_steps=1,policy_delay=3,ent_coef='auto_0.1',
        policy_kwargs=dict(net_arch=dict(pi=[128,128],qf=[256,256]),n_critics=2),seed=20270522,device='cpu')
    model.set_logger(configure(str(OUT),['json']))
    spec=dict(steps=100000,seed=20270522,initialization='fresh model and replay',camera_position=[1.2,0,1.4],
        camera='center-ray visibility; 2mm position noise; no latency; unknown=-1, outside=0, probable_inside=1',
        camera_calibrated=False,proposed_drop_fraction=.3,steady_speed_threshold_m_s=.05,
        reward='1 once after one continuous second inside; 1 clipped by relative speed/2.5 once on inside-base impact; after catch while inside per second: 0.5 + 0.5 clipped by box speed/0.05',
        observation_size=22,controller='hardware command path',hardware_settings=env.core.hardware_settings,
        actor_parameters=sum(p.numel() for p in model.actor.parameters()),
        critic_parameters=sum(p.numel() for p in model.critic.parameters()))
    (OUT/'spec.json').write_text(json.dumps(spec,indent=2))
    class Progress(BaseCallback):
        def __init__(self): super().__init__(); self.start=time.monotonic()
        def _on_step(self):
            if self.num_timesteps%1000 == 0:
                row={k:float(v) for k,v in self.model.logger.name_to_value.items() if isinstance(v,(int,float,np.number))}
                row.update(step=self.num_timesteps,elapsed_s=time.monotonic()-self.start)
                with (OUT/'training.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
                print('step %d/100000'%self.num_timesteps,flush=True)
            if self.num_timesteps%10000 == 0:
                self.model.save(OUT/('checkpoint-%d'%self.num_timesteps))
                self.model.save_replay_buffer(OUT/'checkpoint-replay.pkl')
            return True
    model.learn(total_timesteps=100000,callback=Progress())
    model.save(OUT/'final_model'); model.save_replay_buffer(OUT/'replay.pkl')
    policy=model
    label='steady-motion'
    for bank_name in ('movement-required','overhead-drops'):
        bank=json.loads((BANKS/(bank_name+'.json')).read_text())['throws']; rows=[]
        for i,item in enumerate(bank):
            core=SteadyMotionObservationCore(seed=20270523+i)
            obs=core.reset(Throw(**item['throw']),item['meta'],seed=20270523+i)
            path=0.; last=None; first_catch=False; escaped_seen=False; recovered=False
            while True:
                obs,_,terminated,truncated,info=core.step(policy.predict(obs,deterministic=True)[0])
                escaped_seen = escaped_seen or core.metrics.escaped
                if escaped_seen and core.inside and core.metrics.since is not None:
                    recovered = recovered or core.sim.data.time-core.metrics.since >= 1.-1e-9
                pos=core.sim.data.site_xpos[core.sim.site].copy()
                if first_catch and last is not None: path+=float(np.linalg.norm(pos-last))
                if core.success: first_catch=True; last=pos
                if terminated or truncated: break
            rows.append(dict(result=info['result'],retained_2s=core.metrics.max_retention>=2.-1e-9,escaped_after_entry=escaped_seen,recovered_after_escape=recovered,reward_success=info['reward_success'],reward_escaped=info['reward_escaped'],post_catch_path_m=path if first_catch else None))
        (OUT/(label+'-'+bank_name+'.json')).write_text(json.dumps(rows,indent=2))
        print(label,bank_name,'1s',sum(r['result']['success'] for r in rows),'2s',sum(r['retained_2s'] for r in rows),'strict',sum(r['reward_success'] for r in rows),flush=True)
    (OUT/'complete.json').write_text(json.dumps({'status':'complete','steps':100000}))
    print('Training and held-out evaluations complete.',flush=True)
if __name__=='__main__': main()
