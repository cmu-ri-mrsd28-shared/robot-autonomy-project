"""Simulate one catch followed by the drop from configuration.yaml, and one miss, as a video.

  python3 scripts/sim_catch_drop.py [out.webm]   (default artifacts/drop-sim/catch_and_miss_new_drop.webm)

Catch: the first catching lob of a seeded bank (the sim's crossing-prediction controller,
not the trained model). The ball stays in the box for drop.confirm_in_s, then the arm runs
the drop path planned by catchbox.hardware.drop (back to the catch pose, sideways by
drop.shift_left_m, lower, tip), holds until the ball has been out for drop.confirm_out_s,
and comes back. Physics throughout, so the ball really falls out.
Miss: the same lob moved to come down 35 cm to the robot's left, outside the 0.2 m safety
sphere; targets are clamped into the sphere like the adapter does, so the arm stops at its
edge. No drop: the ball is never in the box.
The sim box is the printed box (thin variant), not the blue crate.
"""
import os, sys, copy
from pathlib import Path
os.environ.setdefault("MUJOCO_GL", "egl")
ROOT = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, ROOT)
import numpy as np, yaml, cv2, mujoco
from catchbox.core import Config, crossing, BallState
from catchbox.experiments import setup, throws_for
from catchbox.hardware.drop_node import load_plan

out = sys.argv[1] if len(sys.argv) > 1 else f'{ROOT}/artifacts/drop-sim/catch_and_miss_new_drop.webm'
Path(out).parent.mkdir(parents=True, exist_ok=True)
settings = yaml.safe_load(open(f'{ROOT}/catchbox/hardware/configuration.yaml'))
drop = settings['drop']
path = load_plan(settings)[1]
cfg = Config(duration=3.5, box_width=.135, box_depth=.135, box_height=.095, printed_box=True, printed_box_variant='thin')
sim = setup('box', cfg)
m, d = sim.model, sim.data
center = sim.nominal_opening.copy(); RADIUS = .2
FPS = 30; per_frame = round(1 / FPS / cfg.timestep)

# The real adapter clamps every target into the 0.2 m sphere: do the same here.
_ik = sim.inverse_kinematics
def clamped_ik(position, rotation=None):
    delta = position - center; dist = np.linalg.norm(delta)
    if dist > RADIUS: position = center + delta * RADIUS / dist
    return _ik(position, rotation)
sim.inverse_kinematics = clamped_ik

def ball_local():
    rot = d.site_xmat[sim.site].reshape(3, 3)
    return rot.T @ (d.xpos[sim.ball_id] - d.site_xpos[sim.site])

def in_box():
    l = ball_local()
    return abs(l[0]) < cfg.box_width / 2 and abs(l[1]) < cfg.box_depth / 2 and -cfg.box_height < l[2] < 0

def throw_clip(throw, title):
    r, rows = sim.rollout(throw, trace=True)
    frames = [(np.array(row['qpos']), f'{title}: ball thrown', 'flight') for row in rows[::round(1 / FPS / cfg.control_dt)]]
    return r, frames

def run_drop(frames, title):
    """Continue physics from the end of the catch: 0.5 s in-box confirm, back to home, then the drop path."""
    def track(goal, seconds, label, hold=False):
        q0 = d.qpos[:7].copy(); n = max(1, round(seconds / cfg.timestep))
        for k in range(n):
            s = min(1, (k + 1) / n) if not hold else 1
            b = 10*s**3 - 15*s**4 + 6*s**5; sp = (30*s**2 - 60*s**3 + 30*s**4) / seconds
            target = q0 + (goal - q0) * b if not hold else goal
            sim.torque(target, None if hold else (goal - q0) * sp)
            mujoco.mj_step(m, d)
            if k % per_frame == 0:
                frames.append((d.qpos.copy(), f'{title}: {label}', 'in box' if in_box() else 'OUT of box'))
    def dur(a, b): return max(1.0, 1.875 * np.max(np.abs(b - a)) / float(drop['max_joint_velocity']))
    track(d.qpos[:7].copy(), float(drop['confirm_in_s']), 'ball in box 0.5 s -> start drop', hold=True)
    track(path[0], dur(d.qpos[:7], path[0]), 'back to catch pose')
    n_tip = 4; n_side = len(path) - 1 - n_tip - 2
    for i in range(1, len(path)):
        shift = float(drop.get('shift_left_m', 0.))
        label = (f"move {abs(shift) * 100:.0f} cm {'LEFT' if shift > 0 else 'RIGHT'}" if i <= n_side else
                 f"lower {float(drop['lower_m']) * 100:.0f} cm" if i <= n_side + 2 else f"tip {float(drop['tilt_deg']):.0f} deg")
        track(path[i], dur(path[i - 1], path[i]), label)
    out_since = None; t = 0
    while t < 4.0:   # hold tipped until the ball is out for confirm_out_s
        track(path[-1], .1, 'hold tipped until ball is out', hold=True); t += .1
        if not in_box(): out_since = t if out_since is None else out_since
        else: out_since = None
        if out_since is not None and t - out_since >= float(drop['confirm_out_s']): break
    for i in range(len(path) - 1, 0, -1):
        track(path[i - 1], dur(path[i], path[i - 1]), 'ball out -> return to catch pose')
    track(path[0], 1.0, 'ready for next throw', hold=True)

# Catch: first catching lob.
catch = next(t for t in throws_for(sim, 7, 12, 'lob') if sim.rollout(t)[0]['outcome'] == 'catch')
r_catch, catch_frames = throw_clip(catch, 'CATCH')
print('catch outcome:', r_catch['outcome'])
run_drop(catch_frames, 'CATCH')
print('ball out of box after drop:', not in_box())

# Miss: a lob coming down 35 cm to the side, outside the sphere.
miss = copy.deepcopy(catch)
_, p = crossing(BallState(0, np.array(miss.position), np.array(miss.velocity)), center[2])
miss.position[1] += float(center[1] + .35 - p[1])
r_miss, miss_frames = throw_clip(miss, 'MISS')
print('miss outcome:', r_miss['outcome'])
miss_frames = [(q, lbl + ' wide, outside the safety sphere (no drop: ball never in box)', 'miss') for q, lbl, _ in miss_frames]
miss_frames += [miss_frames[-1]] * FPS

# Render: from behind the base and from the side.
W, H = 640, 480
m.geom_rgba[sim.ball_geom] = [1, .9, .1, 1]  # display only, after the physics
m.vis.global_.offwidth = max(m.vis.global_.offwidth, W); m.vis.global_.offheight = max(m.vis.global_.offheight, H)
r = mujoco.Renderer(m, H, W)
opt = mujoco.MjvOption(); opt.geomgroup[:] = 0; opt.geomgroup[1] = 1; opt.sitegroup[:] = 0
behind = mujoco.MjvCamera(); behind.lookat[:] = [0.45, 0.0, 0.35]; behind.distance, behind.azimuth, behind.elevation = 1.7, 0, -12
side = mujoco.MjvCamera(); side.lookat[:] = [0.5, 0.0, 0.35]; side.distance, side.azimuth, side.elevation = 2.0, 120, -20
def mark(scene, pos, size, rgba):
    if scene.ngeom < scene.maxgeom:
        mujoco.mjv_initGeom(scene.geoms[scene.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, np.array([size, 0, 0]),
                            np.asarray(pos, float), np.eye(3).ravel(), np.asarray(rgba, np.float32)); scene.ngeom += 1
writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'VP80'), FPS, (2 * W, H + 60))
for clip in (catch_frames, miss_frames):
    trail = []
    for q, label, status in clip:
        d.qpos[:] = q; mujoco.mj_forward(m, d); trail.append(d.xpos[sim.ball_id].copy())
        panels = []
        for cam in (behind, side):
            r.update_scene(d, cam, opt)
            mark(r.scene, center, RADIUS, [.2, .6, 1, .12])
            mark(r.scene, [.5, .5, .35], .03, [.1, .9, .2, 1]); mark(r.scene, [.5, -.5, .35], .03, [.95, .15, .15, 1])
            for p in trail[-45::2]: mark(r.scene, p, .009, [1, .85, .1, .6])
            panels.append(r.render()[:, :, ::-1].copy())
        bar = np.zeros((60, 2 * W, 3), np.uint8)
        color = (80, 240, 80) if label.startswith('CATCH') else (60, 120, 255)
        cv2.putText(bar, label, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, .75, color, 2)
        cv2.putText(bar, f'ball: {status}   |   left: from behind the base   right: side view   |   green = robot LEFT, red = robot RIGHT, blue = 0.2 m safety sphere',
                    (10, 50), cv2.FONT_HERSHEY_SIMPLEX, .45, (220, 220, 220), 1)
        writer.write(np.vstack([bar, np.hstack(panels)]))
writer.release()
print('frames', len(catch_frames) + len(miss_frames))
