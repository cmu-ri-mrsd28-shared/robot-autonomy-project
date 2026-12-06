"""Three-joint level-box catching environment; no training is started here."""
import numpy as np
import mujoco
from .pose_environment import PoseCatchCore
from .trajectory import clamp_workspace


def proximity_reward(distance_m):
    """Continuous reward that increases as the ball approaches the box center."""
    return .2 * float(np.exp(-max(0., float(distance_m)) / .15))


class LimitedPoseCatchCore(PoseCatchCore):
    """Position policy with joint 1, 4 and 6 targets; 1 kHz physics."""
    dt=.02
    action_dim=3

    def __init__(self, *args, **kwargs):
        # A single command path shared with the hardware adapter.
        import yaml
        from catchbox.hardware.calibration import DEFAULT_CONFIG
        with DEFAULT_CONFIG.open() as f:
            self.hardware_settings=yaml.safe_load(f)
        super().__init__(*args, **kwargs)

    def reset(self, *args, **kwargs):
        from catchbox.hardware.adapter import TaskSpace
        from catchbox.hardware.calibration import DEFAULT_MIN_Z, WORKSPACE_RADIUS_M
        from catchbox.hardware.limiter import JointLimiter
        from catchbox.hardware.panda_kinematics import PandaKinematics, tool_pose
        from catchbox.hardware.policy_frame import PolicyFrame
        obs=super().reset(*args, **kwargs)
        settings=self.hardware_settings
        cal=settings['calibration']; ad=settings['adapter']
        # Use the simulator's opening as the calibrated center and express the
        # station's floor height relative to that same center.
        min_z=float(cal.get('min_opening_z_m',DEFAULT_MIN_Z))-float(cal['origin_xyz_m'][2])+float(self.start_pos[2])
        self.command_space=TaskSpace(self.start_pos,WORKSPACE_RADIUS_M,min_z)
        self.command_frame=PolicyFrame({'calibration':{'origin_xyz_m':self.start_pos.tolist()},'policy':settings['policy']})
        tcp=tool_pose(self.start_q)
        offset=tcp[:3,:3].T@(self.start_pos-tcp[:3,3])
        self.command_kin=PandaKinematics(offset)
        self.command_lower=self.command_kin.lower+.01
        self.command_upper=self.command_kin.upper-.01
        self.stream_dt=1.0/float(ad['rate_hz'])
        if not np.isclose(self.dt/self.stream_dt,round(self.dt/self.stream_dt)) or not np.isclose(self.stream_dt/self.cfg.timestep,round(self.stream_dt/self.cfg.timestep)):
            raise ValueError('Policy, stream and physics periods must divide evenly')
        self.command_limiter=JointLimiter(self.start_q,ad['max_joint_velocity'],ad['max_joint_acceleration'])
        self.command_goal=self.start_q.copy();self.command_planned=None;self.command_fault=None;self.command_ik_error=0.
        return obs

    def observation(self):
        # Exclude box angular velocity from the state.
        obs=super().observation()
        return np.concatenate((obs[:6],obs[9:])).astype(np.float32)

    def restricted_ik(self, target):
        from catchbox.hardware.ik import solve_restricted
        result=solve_restricted(target,self.start_q,self.command_limiter.q,self.command_lower,self.command_upper,self.command_kin.position)
        return result.joints,result.error_m

    def apply_action(self, action):
        from catchbox.hardware.adapter import REPLAN_M, STREAM_TOLERANCE_M
        s=self.sim;d=s.data
        target=self.command_space.clamp(self.command_frame.target(action))
        if self.command_planned is None or np.linalg.norm(target-self.command_planned)>=REPLAN_M:
            q,self.command_ik_error=self.restricted_ik(target)
            if self.command_space.contains(self.command_kin.position(q)):
                self.command_goal=q;self.command_planned=target.copy()
            else:
                self.command_goal=self.command_limiter.q.copy();self.command_planned=None
        for _ in range(round(self.dt/self.stream_dt)):
            previous=self.command_limiter.q.copy()
            command=self.command_limiter.step(self.command_goal,self.stream_dt)
            if not self.command_space.contains(self.command_kin.position(command),STREAM_TOLERANCE_M):
                self.command_fault='commanded opening left the task space'
                command=previous
            for _ in range(round(self.stream_dt/self.cfg.timestep)):
                s.torque(command);mujoco.mj_step(s.model,d);mujoco.mj_forward(s.model,d);self._metrics()
            self.last_qcmd=command.copy();self.last_vcmd=self.command_limiter.v.copy()
            if self.command_fault:break
        self.steps_seen+=1
        return self.command_ik_error

    def step(self,action):
        if self.done:raise RuntimeError('Reset after episode termination')
        a=np.asarray(action,dtype=float)
        if a.shape!=(3,) or not np.isfinite(a).all():raise ValueError('Expected finite three-value position action')
        a=np.clip(a,-1,1);s=self.sim;d=s.data;c=self.cfg
        _,_,_,in_box=self.box_ball_state();pred=self.prediction_now(in_box)
        if pred.valid:self.pred=pred;self.flight=float(d.time)+pred.time_to_contact;self.target=pred.position.copy()
        old_retained=self.success
        ik_error=self.apply_action(a)
        if not np.isfinite(d.qpos).all() or any(w.number for w in d.warning):raise RuntimeError('MuJoCo numerical failure')
        local,relative,_=self.local_state()
        # Current ball-to-center distance yields a useful gradient farther away.
        distance=float(np.linalg.norm(local));near=proximity_reward(distance) if self.tracking_valid else 0.
        _,_,_,in_box=self.box_ball_state();current_pred=self.prediction_now(in_box)
        # Do not gate this on the historical, latched contact flag: after a bounce
        # an outside ball can again receive interception reward.
        intercept_error=float(np.linalg.norm(d.site_xpos[s.site]-current_pred.position)) if current_pred.valid else None
        interception=.15*np.exp(-intercept_error**2/.015**2) if intercept_error is not None else 0.
        stable=float(np.exp(-np.dot(local[:2],local[:2])/.025**2)*np.exp(-np.dot(relative,relative)/2)) if in_box else 0.
        terms=dict(proximity=near,interception=float(interception),retention=.4*float(self.inside),stability=.08*stable,success=20.*float(self.success and not old_retained))
        reward=sum(terms.values());self.return_sum+=reward;self.reward_terms=terms
        ball=s.read();lost=bool(ball.position[2]<.04 or np.linalg.norm(ball.position-d.site_xpos[s.site])>2.5)
        terminated=bool(self.success or lost or self.command_fault);truncated=bool(d.time>=c.duration-1e-8);self.done=terminated or truncated
        if self.record:self.trace.append(dict(t=float(d.time),qpos=d.qpos.tolist(),ball=ball.position.tolist(),opening=d.site_xpos[s.site].tolist()))
        return self.observation(),float(reward),terminated,truncated,dict(result=self.result(),reward_terms=terms,ik_error_m=ik_error,command_fault=self.command_fault)


def limited_pose_gym_env(seed=0,training=False,total_steps=50000):
    import gymnasium as gym
    class Adapter(gym.Env):
        def __init__(self):
            self.core=LimitedPoseCatchCore(seed,training,total_steps)
            self.action_space=gym.spaces.Box(-1.,1.,shape=(3,),dtype=np.float32)
            self.observation_space=gym.spaces.Box(-10.,10.,shape=(22,),dtype=np.float32)
        def reset(self,seed=None,options=None):
            super().reset(seed=seed)
            return self.core.reset(seed=seed),{}
        def step(self,action):return self.core.step(action)
    return Adapter()
