import sys, types, time
from types import SimpleNamespace
import numpy as np
import pytest
from catchbox.hardware.adapter import TaskSpace
from catchbox.hardware.drop import DropSequence, plan_drop
from catchbox.hardware.limiter import JointLimiter
from catchbox.hardware.panda_kinematics import PandaKinematics, tool_pose
from test_hardware_adapter import FakeArm, HOME, OFFSET, ORIGIN, SETTINGS

KIN = PandaKinematics(OFFSET)
SPACE = TaskSpace(ORIGIN, .2, .04)


@pytest.mark.parametrize('side,sign', [('left', 1), ('right', -1)])
def test_drop_path_lowers_then_tips_the_box_about_its_opening(side, sign):
    path = plan_drop(KIN, HOME, SPACE, .10, 110., side)
    np.testing.assert_allclose(path[0], HOME)
    low = np.array(ORIGIN) - [0, 0, .10]
    assert np.linalg.norm(KIN.position(path[-1]) - low) < .003        # opening stays put while tipping
    up = tool_pose(path[-1])[:3, :3] @ (tool_pose(np.array(HOME))[:3, :3].T @ [0, 0, 1])
    assert sign * up[1] > .9 and up[2] < -.3                           # box faces sideways and down: 110 deg
    assert all(SPACE.contains(KIN.position(q)) for q in path)


def test_drop_path_shifts_left_first_then_lowers_and_stays_in_the_sphere():
    path = plan_drop(KIN, HOME, SPACE, .10, 110., 'left', .15)
    side = KIN.position(path[3])                                         # after the sideways move
    assert np.linalg.norm(side - (np.array(ORIGIN) + [0, .15, 0])) < .003
    low = np.array(ORIGIN) + [0, .15, -.10]
    assert np.linalg.norm(KIN.position(path[-1]) - low) < .003        # tips at the shifted point
    assert all(KIN.position(q)[1] >= ORIGIN[1] - .003 for q in path)   # never toward the right
    assert all(SPACE.contains(KIN.position(q)) for q in path)
    with pytest.raises(ValueError, match='safety sphere'):
        plan_drop(KIN, HOME, SPACE, .10, 110., 'left', .18)           # sqrt(.1^2 + .18^2) > .2


def test_drop_path_can_shift_right_first():
    path = plan_drop(KIN, HOME, SPACE, .10, 110., 'left', -.15)
    assert np.linalg.norm(KIN.position(path[3]) - (np.array(ORIGIN) + [0, -.15, 0])) < .003
    assert np.linalg.norm(KIN.position(path[-1]) - (np.array(ORIGIN) + [0, -.15, -.10])) < .003
    assert all(SPACE.contains(KIN.position(q)) for q in path)


def test_drop_path_rejects_bad_settings():
    with pytest.raises(ValueError, match='side'):
        plan_drop(KIN, HOME, SPACE, .10, 110., 'forward')
    with pytest.raises(ValueError, match='lower_m'):
        plan_drop(KIN, HOME, SPACE, .5, 110., 'left')
    with pytest.raises(ValueError, match='tilt_deg'):
        plan_drop(KIN, HOME, SPACE, .10, 170., 'left')


def run(seq, limiter, flags, dt=.01, start=0.):
    """Step the sequence with a limiter following its goals; flags(t) gives the in-box value."""
    t, phases = start, []
    for _ in range(int(60 / dt)):
        goal = seq.update(t, flags(t), limiter.q, limiter.v)
        limiter.step(limiter.q if goal is None else goal, dt)
        if not phases or phases[-1] != seq.phase:
            phases.append(seq.phase)
        t += dt
        if seq.phase == 'idle' and len(phases) > 1:
            break
    return phases, t


def test_short_in_box_flicker_does_not_drop():
    path = plan_drop(KIN, HOME, SPACE)
    seq, lim = DropSequence(path, .5, .5), JointLimiter(HOME, .5, 2.)
    phases, _ = run(seq, lim, lambda t: 1 if t < .3 else 0)
    assert phases == ['idle']
    np.testing.assert_allclose(lim.q, HOME)


def test_drop_waits_for_the_ball_to_be_out_then_returns_home():
    path = plan_drop(KIN, HOME, SPACE)
    seq, lim = DropSequence(path, .5, .5), JointLimiter(HOME, .5, 2.)
    out_at = []

    def flags(t):
        # Ball stays "inside" until the box has been tipped for 2 s, then "outside".
        if seq.phase == 'waiting' and not out_at:
            out_at.append(t + 2.)
        return 1 if not out_at or t < out_at[0] else 0

    phases, end = run(seq, lim, flags)
    assert phases == ['idle', 'dropping', 'waiting', 'returning', 'idle']
    np.testing.assert_allclose(lim.q, HOME, atol=1e-3)
    assert end > out_at[0] + .5                       # came back only after 0.5 s of "out"


def test_missing_camera_flag_never_confirms_the_ball_is_out():
    path = plan_drop(KIN, HOME, SPACE)
    seq, lim = DropSequence(path, .5, .5), JointLimiter(HOME, .5, 2.)
    reached = []

    def flags(t):
        if seq.phase == 'waiting' and not reached:
            reached.append(t)
        return 1 if not reached else None             # camera goes quiet once tipped

    phases, _ = run(seq, lim, flags)
    assert phases[-1] == 'waiting'                    # still holding the tipped pose after 60 s
    np.testing.assert_allclose(lim.q, path[-1], atol=1e-3)


@pytest.fixture
def adapter(monkeypatch):
    fake = SimpleNamespace(Publisher=lambda *a, **k: SimpleNamespace(publish=lambda m: None),
                           Subscriber=lambda *a, **k: None, logwarn_throttle=lambda *a: None,
                           logwarn=lambda *a: None, logerr=lambda *a: None)
    monkeypatch.setitem(sys.modules, 'rospy', fake)
    for mod, attr in [('geometry_msgs.msg', 'PointStamped'), ('sensor_msgs.msg', 'JointState'), ('std_msgs.msg', 'Int8')]:
        monkeypatch.setitem(sys.modules, mod, SimpleNamespace(**{attr: object}))
        monkeypatch.setitem(sys.modules, mod.split('.')[0], types.ModuleType(mod.split('.')[0]))
    from catchbox.hardware.adapter import Adapter
    settings = {**SETTINGS, 'drop': dict(enabled=True, confirm_in_s=.5, confirm_out_s=.5, lower_m=.10,
                                         tilt_deg=110, side='left', max_joint_velocity=.5, max_joint_acceleration=2.)}
    return Adapter(settings, FakeArm())


def test_adapter_ignores_targets_and_drops_once_the_ball_is_in_the_box(adapter):
    caught_at = np.array(HOME); caught_at[0] += .05          # arm left of home after a catch
    adapter.limiter.q = caught_at.copy()
    now = time.monotonic()
    adapter.goal, adapter.goal_time, adapter.input_fault = adapter.space.clamp(np.array(ORIGIN) + [0, .03, 0]), now, False
    adapter.measured_time = now
    adapter.flag, adapter.flag_time = 1, now
    adapter.drop.in_since = now - 1.                 # "inside" for a second already
    adapter.plan_once()
    assert adapter.last_mode == 'drop_dropping'
    np.testing.assert_allclose(adapter.joint_goal, HOME)          # first back to the catch pose, not the target
    assert (adapter.limiter.vmax, adapter.limiter.amax) == (.5, 2.)
    adapter.limiter.q = np.array(HOME)
    adapter.measured_time = adapter.flag_time = time.monotonic()
    adapter.plan_once()
    np.testing.assert_allclose(adapter.joint_goal, adapter.drop.path[1])


def test_adapter_without_a_fresh_flag_never_starts_a_drop(adapter):
    adapter.flag, adapter.flag_time = 1, time.monotonic() - 1.   # stale
    adapter.drop.in_since = time.monotonic() - 5.
    adapter.measured_time = time.monotonic()
    adapter.plan_once()
    assert adapter.drop.phase == 'idle' and adapter.last_mode != 'drop_dropping'


class RecordingArm:
    def __init__(self): self.q, self.moves = np.array(HOME), []
    def goto_joints(self, q, duration, ignore_errors): self.moves.append((np.array(q), duration)); self.q = np.array(q)
    def get_joints(self): return self.q.copy()


def test_drop_node_moves_through_the_path_only_after_the_camera_confirms():
    from catchbox.hardware.drop_node import DropRunner
    path = plan_drop(KIN, HOME, SPACE)
    arm, notes = RecordingArm(), []
    runner = DropRunner(arm, path, DropSequence(path, .5, .5), .5, notes.append)
    t = 0.
    for _ in range(20):                                   # 0.4 s of "inside": not enough
        runner.step(t, 1); t += .02
    assert arm.moves == []
    for _ in range(20):
        runner.step(t, 1); t += .02
    assert len(arm.moves) == len(path) - 1                # down to the tipped pose
    for _ in range(100):                                  # still inside / camera quiet: hold
        runner.step(t, 1 if _ < 50 else None); t += .02
    assert len(arm.moves) == len(path) - 1
    for _ in range(40):
        runner.step(t, 0); t += .02
    assert len(arm.moves) == 2 * (len(path) - 1)           # all the way back
    np.testing.assert_allclose(arm.q, HOME)
    assert runner.drops == 1 and runner.seq.phase == 'idle'
    assert all(d >= 1.5 for _, d in arm.moves)


def test_drop_node_stops_if_the_arm_does_not_reach_a_waypoint():
    from catchbox.hardware.drop_node import DropRunner
    path = plan_drop(KIN, HOME, SPACE)

    class StuckArm(RecordingArm):
        def goto_joints(self, q, duration, ignore_errors): pass   # e.g. a reflex stopped it

    runner = DropRunner(StuckArm(), path, DropSequence(path, .5, .5), .5, lambda s: None)
    runner.step(0., 1)
    with pytest.raises(RuntimeError, match='waypoint 1'):
        runner.step(.6, 1)


def test_adapter_drop_flags_and_default_configuration():
    import yaml
    from pathlib import Path
    from catchbox.hardware.adapter import build_parser

    config = yaml.safe_load((Path(__file__).parents[1] / 'catchbox/hardware/configuration.yaml').read_text())
    assert config['drop']['enabled'] is False
    assert build_parser().parse_args([]).drop_enabled is None
    assert build_parser().parse_args(['--enable-drop']).drop_enabled is True
    assert build_parser().parse_args(['--disable-drop']).drop_enabled is False
    with pytest.raises(SystemExit):
        build_parser().parse_args(['--enable-drop', '--disable-drop'])
