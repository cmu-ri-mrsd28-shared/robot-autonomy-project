"""Empty the box after a catch: lower it, tip it sideways, wait until the ball is out, come back.

The adapter runs this when the camera's /catchbox/ball_in_box flag has said
"inside" (1) without a break for drop.confirm_in_s. The arm goes back to the
catch pose (home), first moves the box opening drop.shift_left_m toward the
robot's left (base +Y; negative: right, which keeps the left-tipped arm off the shelf on
its left), then lowers
it by drop.lower_m, both with the box level, then tips the box drop.tilt_deg toward
drop.side (left = base +Y, right = -Y) about its opening. It holds there until the flag has said "not inside" (0 or
-1, fresh) for drop.confirm_out_s, then retraces the same path back to home.

Tipping sideways keeps every joint move moderate; tipping forward or back needs
the shoulder to swing well over 1.5 rad on this home pose, so it is not offered.
The tipping turns the box about its opening, so the opening stays in the
adapter's task space. The whole path is planned and checked when the adapter
starts (plan_drop), and the adapter's per-command task-space check still runs.
"""
import numpy as np
from scipy.optimize import least_squares

from catchbox.hardware.panda_kinematics import tool_pose

SIDES = {'left': (0., 1., 0.), 'right': (0., -1., 0.)}
SHIFT_STEPS = 3           # waypoints while moving sideways (box level), when shift_left_m != 0
LOWER_STEPS = 2           # waypoints while lowering (box level)
TILT_STEPS = 4            # waypoints while tipping
JOINT_MARGIN_RAD = .05    # stay this far inside the joint limits
POSITION_TOLERANCE_M = .003
ANGLE_TOLERANCE_DEG = 3.0
SEGMENT_SAMPLES = 25      # points checked on each straight joint-space segment
ARRIVED_RAD = 1e-3
ARRIVED_RAD_S = 1e-2


def _rotation(axis, angle):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _angle_deg(r, goal):
    return float(np.degrees(np.arccos(np.clip((np.trace(r.T @ goal) - 1) / 2, -1, 1))))


def plan_drop(kin, home, space, lower_m=.10, tilt_deg=110., side='left', shift_left_m=0.):
    """Joint waypoints home -> shifted -> lowered (both level) -> tipped; raises ValueError if unsafe.

    The arm first moves the opening shift_left_m in y (negative: toward the robot's
    right), then lowers it by lower_m. The lowered point must lie inside the task
    space (the safety sphere): sqrt(lower_m^2 + shift_left_m^2) <= radius, and so
    must every point of the path.

    Every waypoint must put the opening within 3 mm and the box within 3 degrees of
    the wanted pose, inside the joint limits. Every straight joint-space segment
    between waypoints (the limiter's path from rest) is sampled: the opening must
    stay in the task space and the hand above the floor height.
    """
    home = np.asarray(home, float)
    if side not in SIDES:
        raise ValueError(f"drop.side must be one of {sorted(SIDES)}")
    if not 0 < lower_m <= space.radius:
        raise ValueError('drop.lower_m must be above 0 and within the 0.2 m task space')
    if not 45 <= tilt_deg <= 150:
        raise ValueError('drop.tilt_deg must be between 45 and 150 degrees')
    start = kin.position(home)
    low = start + [0., shift_left_m, -lower_m]
    if not space.contains(low):
        raise ValueError(f'drop.lower_m {lower_m} with drop.shift_left_m {shift_left_m} puts the box opening '
                         f'{np.linalg.norm(low - space.origin):.3f} m from the safety sphere center '
                         f'(radius {space.radius} m) or below min_opening_z_m; use a smaller shift or lowering')
    rest = tool_pose(home)[:3, :3]
    lo, hi = kin.lower + JOINT_MARGIN_RAD, kin.upper - JOINT_MARGIN_RAD
    axis = np.cross([0., 0., 1.], SIDES[side])   # turning about it tips the box toward `side`

    def solve(target, goal, guess):
        def residual(q):
            m = tool_pose(q)
            # Opening position, box orientation, and a light pull toward home so the
            # arm picks the posture closest to the catch pose.
            return np.r_[kin.position(q) - target, .3 * (m[:3, :3] - goal).ravel(), .02 * (q - home)]
        q = least_squares(residual, np.clip(guess, lo + 1e-6, hi - 1e-6), bounds=(lo, hi),
                          max_nfev=400, ftol=1e-10, xtol=1e-10).x
        error = np.linalg.norm(kin.position(q) - target)
        angle = _angle_deg(tool_pose(q)[:3, :3], goal)
        if error > POSITION_TOLERANCE_M or angle > ANGLE_TOLERANCE_DEG:
            raise ValueError(f'drop pose not reachable: opening off by {1000 * error:.1f} mm, '
                             f'box off by {angle:.1f} deg; try a smaller drop.tilt_deg or drop.lower_m')
        return q

    path, q = [home.copy()], home.copy()
    side_point = start + [0., shift_left_m, 0.]
    if shift_left_m:
        for s in np.linspace(0, 1, SHIFT_STEPS + 1)[1:]:
            q = solve(start + s * (side_point - start), rest, q)
            path.append(q)
    for s in np.linspace(0, 1, LOWER_STEPS + 1)[1:]:
        q = solve(side_point + s * (low - side_point), rest, q)
        path.append(q)
    for t in np.linspace(0, np.radians(tilt_deg), TILT_STEPS + 1)[1:]:
        q = solve(low, _rotation(axis, t) @ rest, q)
        path.append(q)
    for a, b in zip(path[:-1], path[1:]):
        for s in np.linspace(0, 1, SEGMENT_SAMPLES):
            qs = a + s * (b - a)
            if not space.contains(kin.position(qs)):
                raise ValueError('drop path takes the box opening out of the task space')
            if tool_pose(qs)[2, 3] < space.min_z:
                raise ValueError('drop path takes the hand below min_opening_z_m')
    return path


class DropSequence:
    """When to drop, which waypoint to aim for, and when to come back (no ROS here).

    Phases: idle -> dropping (home, then down the path) -> waiting (tipped, until the
    ball is confirmed out) -> returning (back up the path to home) -> idle.
    """

    def __init__(self, path, confirm_in_s=.5, confirm_out_s=.5):
        self.path = [np.asarray(q, float) for q in path]
        if len(self.path) < 2:
            raise ValueError('drop path needs at least home and one more waypoint')
        self.confirm_in_s, self.confirm_out_s = float(confirm_in_s), float(confirm_out_s)
        self.phase, self.index = 'idle', 0
        self.in_since = self.out_since = self.wait_start = None

    @property
    def active(self):
        return self.phase != 'idle'

    def update(self, now, flag, q, v):
        """Joint goal for this planning step, or None when idle.

        flag: the latest in-box value if fresh (-1, 0 or 1), else None.
        q, v: the commanded joints and joint velocities (the limiter's state).
        """
        inside = flag == 1
        if self.phase == 'idle':
            if not inside:
                self.in_since = None
                return None
            if self.in_since is None:
                self.in_since = now
            if now - self.in_since < self.confirm_in_s:
                return None
            self.phase, self.index, self.out_since = 'dropping', 0, None
        # "Out" needs a fresh camera answer that is not "inside", held without a break.
        if flag is None or inside:
            self.out_since = None
        elif self.out_since is None:
            self.out_since = now
        goal = self.path[self.index]
        arrived = (np.max(np.abs(np.asarray(q) - goal)) < ARRIVED_RAD
                   and np.max(np.abs(np.asarray(v))) < ARRIVED_RAD_S)
        if arrived and self.phase == 'dropping':
            if self.index < len(self.path) - 1:
                self.index += 1
            else:
                self.phase, self.wait_start = 'waiting', now
        elif arrived and self.phase == 'returning':
            if self.index > 0:
                self.index -= 1
            else:
                self.phase, self.in_since, self.wait_start = 'idle', None, None
                return None
        if (self.phase == 'waiting' and self.out_since is not None
                and now - self.out_since >= self.confirm_out_s):
            self.phase, self.index = 'returning', len(self.path) - 2
        return self.path[self.index].copy()

    def waiting_for(self, now):
        """Seconds spent tipped without confirmation (0 unless waiting)."""
        return now - self.wait_start if self.phase == 'waiting' else 0.0
