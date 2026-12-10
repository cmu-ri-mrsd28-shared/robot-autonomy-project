"""Standalone drop node: hold the catch pose; when the camera says the ball is in the box,
lower and tip the box to drop it out, wait until the camera says it is out, and come back.

The arm does not move to catch; it waits at home (the catch pose). Run the camera node
(scripts/ball_vision_node.py) as usual for /catchbox/ball_in_box. Do NOT run the adapter
at the same time: only one program may command the arm.

  python3 -m catchbox.hardware.drop_node --dry-run   # camera only: print what it would do, no robot
  python3 -m catchbox.hardware.drop_node --test      # robot only: step through the drop, Enter before each move
  python3 -m catchbox.hardware.drop_node             # the real thing, repeats until Ctrl-C

The path and the trigger/wait/return rules are those of catchbox/hardware/drop.py and the
`drop` section of configuration.yaml. Each move is a FrankaPy joint move (goto_joints), the
same kind the calibration checks use, stopping at every waypoint. The gripper is never
commanded (the box is taped on).
"""
import argparse
import threading
import time
from pathlib import Path

import numpy as np

from catchbox.hardware.adapter import TaskSpace
from catchbox.hardware.calibration import DEFAULT_CONFIG, DEFAULT_MIN_Z, validate_config, vector
from catchbox.hardware.drop import TILT_STEPS, DropSequence, plan_drop
from catchbox.hardware.panda_kinematics import PandaKinematics

HOME_TOLERANCE_RAD = .05
REACHED_TOLERANCE_RAD = .03   # after a move the arm must be this close to the waypoint
MIN_MOVE_S = 1.5
FLAG_MAX_AGE_S = .2
WAIT_WARN_S = 5.0
RATE_HZ = 50


def move_seconds(a, b, speed):
    """Duration of a joint move whose fastest joint peaks near `speed` rad/s (min-jerk: 1.875x)."""
    return float(max(MIN_MOVE_S, 1.875 * np.max(np.abs(np.asarray(b) - np.asarray(a))) / speed))


def load_plan(settings):
    cfg, drop = settings['calibration'], settings.get('drop') or {}
    offset, radius = validate_config(cfg)
    home = vector(cfg.get('home_joints_rad'), 7, 'home_joints_rad')
    origin = vector(cfg.get('origin_xyz_m'), 3, 'origin_xyz_m')
    kin = PandaKinematics(offset)
    if np.linalg.norm(kin.position(home) - origin) > .002:
        raise ValueError('origin_xyz_m does not match home_joints_rad; rerun --set-origin')
    space = TaskSpace(origin, radius, cfg.get('min_opening_z_m', DEFAULT_MIN_Z))
    path = plan_drop(kin, home, space, float(drop.get('lower_m', .10)), float(drop.get('tilt_deg', 110.)),
                     drop.get('side', 'left'), float(drop.get('shift_left_m', 0.)))
    return home, path, drop


class DropRunner:
    """Turns DropSequence goals into blocking joint moves (no ROS here; `arm` is FrankaPy-like)."""

    def __init__(self, arm, path, sequence, speed, log=print, execute=True):
        self.arm, self.path, self.seq, self.speed = arm, path, sequence, float(speed)
        self.log, self.execute = log, execute
        self.q = np.asarray(path[0], float).copy()   # where the arm is (a waypoint)
        self.drops = 0

    def step(self, now, flag):
        before = self.seq.phase
        goal = self.seq.update(now, flag, self.q, np.zeros(7))
        if self.seq.phase != before:
            self.log(f'{before} -> {self.seq.phase} (ball_in_box {flag})')
            if before == 'returning':
                self.drops += 1
        if goal is None or np.allclose(goal, self.q):
            return
        index = next(i for i, p in enumerate(self.path) if np.allclose(p, goal))
        seconds = move_seconds(self.q, goal, self.speed)
        self.log(f'  move to waypoint {index}/{len(self.path) - 1} ({self.seq.phase}), {seconds:.1f} s')
        if self.execute:
            self.arm.goto_joints(goal.tolist(), duration=seconds, ignore_errors=False)
            reached = np.asarray(self.arm.get_joints(), float)
            if np.max(np.abs(reached - goal)) > REACHED_TOLERANCE_RAD:
                raise RuntimeError(f'arm stopped {np.max(np.abs(reached - goal)):.3f} rad from waypoint {index}; '
                                   'check for a collision or FrankaPy error')
        self.q = goal.copy()


def run_test(arm, path, speed, ask):
    """Step through the drop path and back, without the camera."""
    order = list(range(1, len(path))) + list(range(len(path) - 2, -1, -1))
    q = path[0]
    for n, i in enumerate(order, 1):
        part = 'back' if n >= len(path) else 'tip' if i >= len(path) - TILT_STEPS else 'shift left / lower'
        seconds = move_seconds(q, path[i], speed)
        ask(f'Move {n}/{len(order)}: waypoint {i} ({part}), {seconds:.1f} s. Enter to move, Ctrl-C to stop: ')
        arm.goto_joints(path[i].tolist(), duration=seconds, ignore_errors=False)
        q = path[i]
        if n == len(path) - 1:
            print('Box fully tipped. Check the box, the tape and the clearance to the arm.', flush=True)


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--dry-run', action='store_true', help='Never connect to the robot; print what it would do')
    mode.add_argument('--test', action='store_true', help='No camera: step through the drop with a prompt before each move')
    parser.add_argument('--speed', type=float, help='Peak joint speed in rad/s (default: drop.max_joint_velocity; '
                                                     '--test: half of it)')
    parser.add_argument('--yes', action='store_true', help='--test: skip the Enter prompts')
    parser.add_argument('--log', default='logs/drop.jsonl')
    args = parser.parse_args()
    settings = yaml.safe_load(args.config.read_text())
    home, path, drop = load_plan(settings)
    speed = args.speed or float(drop.get('max_joint_velocity', .5)) * (.5 if args.test else 1.)
    if not 0 < speed <= 1.0:
        parser.error('--speed must be between 0 and 1.0 rad/s')
    print(f"Drop path: {len(path)} waypoints, lower {drop.get('lower_m', .10)} m, tip {drop.get('tilt_deg', 110)} deg "
          f"to the {drop.get('side', 'left')}, peak joint speed {speed} rad/s", flush=True)

    import rospy
    from std_msgs.msg import Int8
    rospy.init_node('catchbox_drop')
    arm = None
    if not args.dry_run:
        from frankapy import FrankaArm
        arm = FrankaArm(init_node=False, with_gripper=False)
        q = np.asarray(arm.get_joints(), float)
        if np.max(np.abs(q - home)) > HOME_TOLERANCE_RAD:
            if not args.yes:
                input('Robot is not at home. Enter to move home (joint move, 5 s), Ctrl-C to stop: ')
            arm.goto_joints(home.tolist(), duration=5.0, ignore_errors=False)
    try:
        if args.test:
            run_test(arm, path, speed, (lambda text: None) if args.yes else input)
            print('Back at home. Drop test done.', flush=True)
            return

        from catchbox.hardware.event_log import EventLog
        log_file = EventLog(args.log)
        state = {'flag': None, 'time': -np.inf}
        lock = threading.Lock()

        def on_flag(msg):
            with lock:
                state['flag'] = msg.data if msg.data in (-1, 0, 1) else None
                state['time'] = time.monotonic()

        def log(text):
            rospy.loginfo(text)
            log_file.write('drop', text=text)

        rospy.Subscriber('/catchbox/ball_in_box', Int8, on_flag, queue_size=1)
        sequence = DropSequence(path, float(drop.get('confirm_in_s', .5)), float(drop.get('confirm_out_s', .5)))
        runner = DropRunner(arm, path, sequence, speed, log, execute=not args.dry_run)
        rospy.loginfo('Waiting at the catch pose for /catchbox/ball_in_box = 1%s',
                      ' (dry run: the robot will not move)' if args.dry_run else '')
        rate = rospy.Rate(RATE_HZ)
        try:
            while not rospy.is_shutdown():
                now = time.monotonic()
                with lock:
                    flag = state['flag'] if 0 <= now - state['time'] <= FLAG_MAX_AGE_S else None
                if flag is None and sequence.phase == 'idle':
                    rospy.logwarn_throttle(5, 'No fresh /catchbox/ball_in_box; is the camera node running?')
                runner.step(now, flag)
                if sequence.waiting_for(time.monotonic()) > WAIT_WARN_S:
                    rospy.logwarn_throttle(5, 'Ball not confirmed out of the box; holding. If the box is empty, '
                                              'press c in the camera preview.')
                rate.sleep()
        finally:
            log_file.close()
    except KeyboardInterrupt:
        print('Stopped.', flush=True)
    finally:
        if arm is not None:
            try:
                arm.stop_skill()
            except Exception:  # noqa: BLE001 - nothing running, or FrankaPy already down
                pass


if __name__ == '__main__':
    main()
