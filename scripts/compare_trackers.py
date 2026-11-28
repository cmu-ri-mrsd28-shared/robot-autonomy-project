"""Replay the recorded throws through the current and the simple ball tracker, and score them.

    python3 -B scripts/compare_trackers.py                       # all throws in data/videos
    python3 -B scripts/compare_trackers.py --sheets compare_out  # also save annotated frames

No camera needed: a small stand-in replaces pyrealsense2 (recordings have no lens
distortion). The current tracker (measure_ball.VisionTracker) needs an empty scene;
the recordings don't always start empty, so it gets the per-pixel median of the
whole recording instead (the ball moves, so it drops out). The simple tracker
(simple_ball_tracker.py) needs no background.

Each throw's real outcome (in the box, or bounced out) was checked by eye and is in
data/videos/outcomes.json. Scores: the final in-box answer, and how many frames each
tracker flagged "in box" on throws that bounced out.
"""
import argparse
import csv
import json
import math
import sys
import types
from pathlib import Path

import cv2
import numpy as np

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
sys.path.insert(0, str(SCRIPTS))

import measure_ball as mb  # noqa: E402
import simple_ball_tracker as sbt  # noqa: E402


# --- RealSense stand-in --------------------------------------------------------------
def deproject(intr, pixel, z):
    u, v = pixel
    return [(u - intr.ppx) / intr.fx * z, (v - intr.ppy) / intr.fy * z, z]


rs = types.SimpleNamespace(rs2_deproject_pixel_to_point=deproject)


class DepthFrame:
    """The parts of rs.depth_frame the trackers use."""

    def __init__(self, raw, units):
        self.raw, self.units = raw, units

    def get_distance(self, u, v):
        return float(self.raw[int(v), int(u)]) * self.units

    def get_data(self):
        return self.raw

    def get_units(self):
        return self.units

    def __bool__(self):
        return True


def load(folder):
    meta = json.loads((folder / 'meta.json').read_text())
    intr = types.SimpleNamespace(**meta['intrinsics'])
    depth = np.load(folder / 'depth.npz')['depth']
    rows = list(csv.DictReader(open(folder / 'track.csv')))
    cap, frames = cv2.VideoCapture(str(folder / 'color.mp4')), []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        frames.append(image)
    n = min(len(frames), len(depth), len(rows))
    return meta, intr, frames[:n], depth[:n], [float(r['t_s']) for r in rows[:n]]


# data/videos holds the OLD setup: a 40 mm orange ball and the printed black box with
# blue tape. The tracker now defaults to the yellow 2 in ball and the blue crate, so
# give it the orange thresholds it used then (the same values simple_ball_tracker.py
# hard-codes) and the taped-box finder. Not valid for yellow-ball recordings.
ORANGE = ['--hue-min', '6', '--hue-max', '25', '--sat-min', '235', '--value-min', '100',
          '--loose-sat-min', '160', '--loose-value-min', '150', '--ball-diameter-mm', '40',
          '--box', 'taped']


def settings(fps):
    parser = mb.build_parser()
    args = parser.parse_args(['--fps', str(fps)] + ORANGE)
    mb.apply_settings(parser, args)
    return args


# --- the two trackers ------------------------------------------------------------------
def run_current(meta, intr, frames, depth, times):
    tracker = mb.VisionTracker(rs, cv2, np, intr, settings(meta['fps']))
    tracker.background = np.median(np.stack(frames[::2]).astype(np.float32), axis=0)
    out = []
    for image, raw, t in zip(frames, depth, times):
        aligned = DepthFrame(raw, meta['depth_units_m'])
        tracker.detect(image, aligned, t)
        found, _, _ = tracker.track(image, aligned, t)
        d = None if found is None else found.detection
        lock = tracker.lock
        out.append(dict(state=lock.state, ball=None if d is None else (d.u, d.v, float(d.radius)),
                        in_box=bool(lock.in_box_balls), box=lock.box))
        lock.events.clear()
    return out


def run_simple(meta, intr, frames, depth, times):
    settings(meta['fps'])
    tracker = sbt.SimpleTracker(rs, cv2, np, intr)
    out = []
    for image, raw, t in zip(frames, depth, times):
        r = tracker.process(image, DepthFrame(raw, meta['depth_units_m']), t)
        out.append(dict(state=r['state'], ball=r['ball'], in_box=r['in_box'], box=r['box']))
        tracker.events.clear()
    return out


# --- output ------------------------------------------------------------------------------
def sheet(path, frames, current, simple, around, scale=0.6, cols=6):
    """Frames around `around`, cropped near the box: red = current, green = simple, blue = box."""
    box = next((r['box'] for r in simple[around:] + simple if r['box']), None)
    h, w = frames[0].shape[:2]
    if box is not None:
        cu, cv = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
        x0, y0 = max(0, cu - 200), max(0, cv - 170)
        crop = (x0, y0, min(w, x0 + 400), min(h, y0 + 300))
    else:
        crop = (0, 0, w, h)
    tiles = []
    for i in range(max(0, around - 8), min(len(frames), around + 28), 2):
        image = frames[i].copy()
        if simple[i]['box']:
            b = simple[i]['box']
            cv2.rectangle(image, (b[0], b[1]), (b[2], b[3]), (255, 120, 0), 1)
        for result, color, grow in ((current[i], (0, 0, 255), 7), (simple[i], (0, 255, 0), 3)):
            if result['ball']:
                u, v, r = result['ball']
                cv2.circle(image, (int(u), int(v)), int(r) + grow, color, 2)
        image = cv2.resize(image[crop[1]:crop[3], crop[0]:crop[2]], None, fx=scale, fy=scale)
        label = (f"{i} S:{'IN' if simple[i]['in_box'] else '-'} "
                 f"C:{'IN' if current[i]['in_box'] else '-'}")
        cv2.putText(image, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        tiles.append(image)
    th, tw = tiles[0].shape[:2]
    while len(tiles) % cols:
        tiles.append(np.zeros((th, tw, 3), np.uint8))
    cv2.imwrite(str(path), np.vstack([np.hstack(tiles[r * cols:(r + 1) * cols])
                                      for r in range(len(tiles) // cols)]))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--videos', type=Path, default=ROOT / 'data' / 'videos')
    parser.add_argument('--sheets', type=Path, help='Save annotated frames around each in-box event here')
    args = parser.parse_args()
    outcomes = json.loads((args.videos / 'outcomes.json').read_text())['throws']
    if args.sheets:
        args.sheets.mkdir(parents=True, exist_ok=True)

    print(f"{'throw':10s}{'truth':>6s}{'current':>10s}{'simple':>9s}   ball frames current / simple")
    right = {'current': 0, 'simple': 0}
    false_frames = {'current': 0, 'simple': 0}
    folders = sorted(p for p in args.videos.iterdir() if p.is_dir() and p.name.startswith('throw_'))
    for folder in folders:
        key = folder.name.split('_')[-1]
        if key not in outcomes:
            continue
        truth = outcomes[key]['in_box']
        meta, intr, frames, depth, times = load(folder)
        results = {'current': run_current(meta, intr, frames, depth, times),
                   'simple': run_simple(meta, intr, frames, depth, times)}
        marks = []
        for name, res in results.items():
            final = res[-1]['in_box']
            right[name] += final == truth
            if not truth:
                false_frames[name] += sum(r['in_box'] for r in res)
            marks.append(('IN' if final else 'out') + (' ✓' if final == truth else ' ✗'))
        counts = [sum(r['ball'] is not None for r in res) for res in results.values()]
        print(f"{key:10s}{('IN' if truth else 'out'):>6s}{marks[0]:>10s}{marks[1]:>9s}   "
              f"{counts[0]:5d} / {counts[1]}")
        if args.sheets:
            events = [i for res in results.values() for i, r in enumerate(res) if r['in_box']]
            if events:
                sheet(args.sheets / f'{key}.jpg', frames, results['current'], results['simple'], min(events))
    n = len([f for f in folders if f.name.split('_')[-1] in outcomes])
    print(f"\nFinal in-box answer correct: current {right['current']}/{n}, simple {right['simple']}/{n}")
    print(f"Frames flagged in-box on throws that bounced out: current {false_frames['current']}, "
          f"simple {false_frames['simple']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
