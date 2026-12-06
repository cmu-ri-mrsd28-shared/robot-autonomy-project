"""Benchmark: how many thrown balls entered the safety sphere, and how many of those were caught.

The safety sphere is the task space the arm may move the box opening in: center origin_xyz_m,
radius from catchbox/hardware/configuration.yaml (0.2 m). A ball the arm could not reach
(never inside the sphere) should not count against the catcher, so the catch rate here is
    caught inside the sphere / balls that entered the sphere.

Uses only the camera node's topics (scripts/ball_vision_node.py), so it works with the adapter,
the drop node, or no robot at all:
  /catchbox/ball_state            ball position (+ velocity) in panda_link0
  /catchbox/ball_tracking_status  -1 no ball, 0 hidden, 1 visible, 2 tracked
  /catchbox/ball_in_box           -1 unknown, 0 outside, 1 inside

  python3 scripts/benchmark_catches.py                      # live: run next to the camera node, Ctrl-C for the summary
  python3 scripts/benchmark_catches.py --run ros_runs/*/    # offline: recorded ros_messages.jsonl files

A throw starts with the first ball position after a quiet period and ends once the camera
has reported no ball (and no ball in the box) for END_S seconds, or after MAX_THROW_S.
Entered the sphere: a measured ball position was inside it, or the ballistic path fitted to
the last tracked positions passes through it (the camera often loses the ball just before the
box), or the ball was caught (the box opening is inside the sphere). Caught: ball_in_box was 1 without a break for drop.confirm_in_s (0.5 s),
the same rule that starts the drop.
"""
import argparse
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from catchbox.hardware.calibration import DEFAULT_CONFIG, validate_config, vector  # noqa: E402

END_S = 1.0           # quiet time that closes a throw
MAX_THROW_S = 15.0    # a ball left in the box (drop disabled) closes the throw after this
MIN_POINTS = 3        # fewer ball positions and no catch: a false detection, not a throw
PREDICT_S = 1.5       # ballistic look-ahead from the last tracked state
FIT_POINTS = 8        # ballistic fit over the last positions (within FIT_WINDOW_S)
FIT_WINDOW_S = .3
FIT_MAX_RMS_M = .03   # a worse fit (tracking glitch, bounce) is not used
GRAVITY = np.array([0., 0., -9.81])


def ballistic_closest(p, v, center, horizon=PREDICT_S, floor_z=0.0, dt=.002):
    """Closest distance to `center` of the free-flight path from p, v before it reaches floor_z."""
    t = np.arange(0., horizon, dt)[:, None]
    path = p + v * t + .5 * GRAVITY * t ** 2
    above = path[:, 2] >= floor_z
    path = path[:max(1, int(np.argmin(above)) if not above.all() else len(path))]
    return float(np.min(np.linalg.norm(path - center, axis=1)))


def fit_ballistic(times, points):
    """Least-squares position and velocity at the last time, gravity known; None if it fits badly."""
    t = np.asarray(times, float) - times[-1]
    x = np.asarray(points, float) - .5 * GRAVITY * t[:, None] ** 2
    a = np.c_[np.ones_like(t), t]
    coef, *_ = np.linalg.lstsq(a, x, rcond=None)
    rms = float(np.sqrt(np.mean(np.sum((a @ coef - x) ** 2, axis=1))))
    return (coef[0], coef[1]) if rms <= FIT_MAX_RMS_M else None


class Benchmark:
    """Feed camera messages in time order; collects one record per throw."""

    def __init__(self, center, radius, confirm_in_s=.5, floor_z=0.0):
        self.center, self.radius = np.asarray(center, float), float(radius)
        self.confirm_in_s, self.floor_z = float(confirm_in_s), float(floor_z)
        self.throws, self.ignored, self.current = [], 0, None
        self.on_throw = None

    # ---- inputs ----
    def ball(self, t, position, velocity=None, source=''):
        p = np.asarray(position, float)
        if self.current is None:
            self.current = dict(start=t, last=t, points=0, seen_min=np.inf, predicted_min=np.inf,
                                in_since=None, caught_at=None, source=source, recent=[])
        c = self.current
        c['last'] = t
        c['points'] += 1
        c['seen_min'] = min(c['seen_min'], float(np.linalg.norm(p - self.center)))
        c['recent'] = [(s, q) for s, q in c['recent'] if t - s <= FIT_WINDOW_S][-(FIT_POINTS - 1):] + [(t, p)]
        fit = fit_ballistic(*zip(*c['recent'])) if len(c['recent']) >= 3 and t - c['recent'][0][0] >= .04 else None
        if fit is None and velocity is not None and np.any(np.asarray(velocity, float) != 0):
            fit = p, np.asarray(velocity, float)                  # the camera's own estimate
        if fit is not None:                                       # the latest prediction wins
            c['predicted_min'] = ballistic_closest(*fit, self.center, floor_z=self.floor_z)

    def status(self, t, value):
        if self.current is not None and value in (0, 1, 2):
            self.current['last'] = t

    def in_box(self, t, value):
        c = self.current
        if c is None:
            return
        if value == 1:
            c['last'] = t
            c['in_since'] = t if c['in_since'] is None else c['in_since']
            if c['caught_at'] is None and t - c['in_since'] >= self.confirm_in_s:
                c['caught_at'] = t
        else:
            c['in_since'] = None

    def tick(self, t):
        """Close the current throw if it has gone quiet or run too long."""
        c = self.current
        if c is not None and (t - c['last'] > END_S or t - c['start'] > MAX_THROW_S):
            self.close()

    def close(self):
        c, self.current = self.current, None
        if c is None:
            return
        if c['points'] < MIN_POINTS and c['caught_at'] is None:
            self.ignored += 1
            return
        closest = min(c['seen_min'], c['predicted_min'])
        caught = c['caught_at'] is not None
        record = dict(throw=len(self.throws) + 1, start=round(c['start'], 3), source=c['source'],
                      points=c['points'], caught=caught,
                      # The box opening is inside the sphere, so a caught ball went through it.
                      entered_sphere=bool(caught or closest <= self.radius),
                      entered_by='seen' if c['seen_min'] <= self.radius else
                                 'predicted' if c['predicted_min'] <= self.radius else
                                 'caught' if caught else '',
                      closest_to_center_m=round(closest, 3),
                      closest_seen_m=round(c['seen_min'], 3) if np.isfinite(c['seen_min']) else None,
                      closest_predicted_m=round(c['predicted_min'], 3) if np.isfinite(c['predicted_min']) else None)
        self.throws.append(record)
        if self.on_throw:
            self.on_throw(record)

    # ---- results ----
    def summary(self):
        n = len(self.throws)
        entered = [r for r in self.throws if r['entered_sphere']]
        caught_in = sum(r['caught'] for r in entered)
        caught_unseen = sum(r['entered_by'] == 'caught' for r in self.throws)
        return dict(throws=n, ignored_short_detections=self.ignored,
                    entered_sphere=len(entered), caught_inside_sphere=caught_in,
                    missed_inside_sphere=len(entered) - caught_in,
                    never_entered_sphere=n - len(entered), caught_but_path_not_seen_in_sphere=caught_unseen,
                    catch_rate_inside_sphere=round(caught_in / len(entered), 3) if entered else None,
                    sphere_center_m=self.center.round(4).tolist(), sphere_radius_m=self.radius)


def describe(r):
    where = f"entered sphere ({r['entered_by']})" if r['entered_sphere'] else 'outside sphere'
    return (f"throw {r['throw']:3d}: {'CAUGHT' if r['caught'] else 'missed':6s}  {where:28s} "
            f"closest {100 * r['closest_to_center_m']:5.1f} cm  ({r['points']} positions) {r['source']}")


def print_summary(s):
    rate = 'n/a' if s['catch_rate_inside_sphere'] is None else f"{100 * s['catch_rate_inside_sphere']:.0f}%"
    print(f"\nThrows: {s['throws']}  (ignored {s['ignored_short_detections']} short false detections)\n"
          f"Entered safety sphere ({100 * s['sphere_radius_m']:.0f} cm): {s['entered_sphere']}\n"
          f"  caught: {s['caught_inside_sphere']}   missed: {s['missed_inside_sphere']}\n"
          f"Never entered the sphere: {s['never_entered_sphere']}\n"
          f"Catches the camera lost before the sphere: {s['caught_but_path_not_seen_in_sphere']} "
          f"(counted as entered; many means poor tracking near the box)\n"
          f"Catch rate inside the sphere: {s['caught_inside_sphere']}/{s['entered_sphere']} = {rate}", flush=True)


def replay(bench, path, source):
    """Feed one recorded ros_messages.jsonl (scripts/ros_run_to_sim.py format)."""
    rows = sorted((json.loads(line) for line in path.read_text().splitlines() if line.strip()),
                  key=lambda m: m['ros_time'])
    for m in rows:
        t, topic = m['ros_time'], m['topic']
        bench.tick(t)
        if topic == '/catchbox/ball_state':
            bench.ball(m.get('stamp', t), m['position'], m.get('velocity'), source)
        elif topic == '/catchbox/ball_tracking_status':
            bench.status(t, m['data'])
        elif topic == '/catchbox/ball_in_box':
            bench.in_box(t, m['data'])
    bench.close()


def live(bench):
    import rospy
    from nav_msgs.msg import Odometry
    from std_msgs.msg import Int8
    rospy.init_node('catchbox_benchmark', anonymous=True)
    lock = threading.Lock()

    def guarded(fn):
        def cb(msg):
            with lock:
                fn(msg)
        return cb

    def on_ball(msg):
        p, v = msg.pose.pose.position, msg.twist.twist.linear
        bench.ball(time.time(), (p.x, p.y, p.z), (v.x, v.y, v.z), 'live')   # receipt time, like the flags

    rospy.Subscriber('/catchbox/ball_state', Odometry, guarded(on_ball), queue_size=50)
    rospy.Subscriber('/catchbox/ball_tracking_status', Int8,
                     guarded(lambda m: bench.status(time.time(), m.data)), queue_size=50)
    rospy.Subscriber('/catchbox/ball_in_box', Int8, guarded(lambda m: bench.in_box(time.time(), m.data)),
                     queue_size=50)
    print('Counting throws; Ctrl-C for the summary.', flush=True)
    rate = rospy.Rate(20)
    try:
        while not rospy.is_shutdown():
            with lock:
                bench.tick(time.time())
            rate.sleep()
    except (KeyboardInterrupt, rospy.ROSInterruptException):
        pass
    with lock:
        bench.close()


def main():
    import yaml
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--config', type=Path, default=ROOT / DEFAULT_CONFIG)
    parser.add_argument('--run', type=Path, nargs='+', help='Recorded run folders or ros_messages.jsonl files')
    parser.add_argument('--radius', type=float, help='Sphere radius in m (default: the configured task space)')
    parser.add_argument('--out', type=Path, help='Write per-throw records and the summary here (JSON); '
                                                  'default results/benchmark/<time>.json')
    args = parser.parse_args()

    settings = yaml.safe_load(args.config.read_text())
    cfg = settings['calibration']
    _, radius = validate_config(cfg)
    center = vector(cfg.get('origin_xyz_m'), 3, 'origin_xyz_m')
    bench = Benchmark(center, args.radius or radius, (settings.get('drop') or {}).get('confirm_in_s', .5))
    bench.on_throw = lambda r: print(describe(r), flush=True)

    if args.run:
        for run in args.run:
            path = run / 'ros_messages.jsonl' if run.is_dir() else run
            if not path.is_file():
                print(f'skip {run}: no ros_messages.jsonl', flush=True)
                continue
            replay(bench, path, run.name if run.is_dir() else str(run))
    else:
        live(bench)

    summary = bench.summary()
    print_summary(summary)
    out = args.out or ROOT / 'results' / 'benchmark' / time.strftime('%Y%m%d_%H%M%S.json')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary, throws=bench.throws), indent=1))
    print('Saved', out, flush=True)


if __name__ == '__main__':
    main()
