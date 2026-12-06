"""Check shared hardware command mapping against simulated commands; no robot needed."""
import sys
from pathlib import Path
import numpy as np
import mujoco
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from steady_motion_sensing import SteadyMotionObservationCore,steady_motion_gym_env
from catchbox.hardware.adapter import REPLAN_M,STREAM_TOLERANCE_M
from catchbox.hardware.ik import solve_restricted
from catchbox.hardware.limiter import JointLimiter


def test_sim_and_hardware_fk_agree_across_joint_motion():
    e=SteadyMotionObservationCore(seed=4);s=e.sim
    for j1,j4 in [(0.,0.),(.2,.15),(-.25,-.12),(.35,-.2)]:
        q=e.start_q.copy();q[0]+=j1;q[3]+=j4;q[5]-=j4
        s.ikdata.qpos[:]=s.data.qpos;s.ikdata.qpos[:7]=q
        mujoco.mj_forward(s.model,s.ikdata)
        np.testing.assert_allclose(e.command_kin.position(q),s.ikdata.site_xpos[s.site],atol=1e-6)


def test_simulation_matches_hardware_command_components():
    e=SteadyMotionObservationCore(seed=5);independent=JointLimiter(e.start_q,1.,4.)
    assert e.stream_dt==pytest.approx(.01)
    np.testing.assert_allclose(e.command_space.origin,e.start_pos)
    np.testing.assert_allclose(e.workspace_center,e.start_pos)
    planned=None;goal=e.start_q.copy()
    for action in [np.array([.3,.3,.4]),np.array([-.6,.4,-.7]),np.array([0.,0.,0.])]:
        target=e.command_space.clamp(e.command_frame.target(action))
        if planned is None or np.linalg.norm(target-planned)>=REPLAN_M:
            sol=solve_restricted(target,e.start_q,independent.q,e.command_lower,e.command_upper,e.command_kin.position)
            if e.command_space.contains(e.command_kin.position(sol.joints)):
                goal=sol.joints;planned=target.copy()
            else:goal=independent.q.copy();planned=None
        for _ in range(2):
            q=independent.step(goal,.01)
            assert e.command_space.contains(e.command_kin.position(q),STREAM_TOLERANCE_M)
        obs,_,_,_,info=e.step(action)
        assert info['command_fault'] is None
        np.testing.assert_allclose(e.command_limiter.q,independent.q,atol=1e-10)
        np.testing.assert_allclose(e.last_qcmd,independent.q,atol=1e-10)
        assert obs.shape==(22,)


def test_gym_uses_22_inputs():
    env=steady_motion_gym_env(seed=8)
    obs,_=env.reset(seed=8);assert env.observation_space.contains(obs)
    obs,_,_,_,_=env.step(np.zeros(3));assert env.observation_space.contains(obs)
    assert obs.shape==(22,)


def test_sim_and_hardware_observations_match():
    from catchbox.hardware.observation import build_steady_observation
    e=SteadyMotionObservationCore(seed=19)
    camera=e.camera_frame();box,linear,_,_=e.box_ball_state()
    status=2 if camera['tracking_valid'] else (1 if camera['visible'] else 0)
    hardware=build_steady_observation(e.command_frame,box,linear,
        camera['position'] if status else None,camera['velocity'] if status else None,status,camera['in_box'])
    np.testing.assert_allclose(e.observation(),hardware,atol=1e-5)
