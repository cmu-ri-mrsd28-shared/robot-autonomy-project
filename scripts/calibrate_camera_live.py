"""Find where the D435 camera sits relative to the Franka base (camera-to-base calibration).

How it works, in plain words:
  1. Stick a ping-pong ball onto the box on the robot, where the camera can see it.
  2. Hand-guide the arm to a spot, let it settle, press Enter. The script records
     where the camera sees the ball and the robot's end-effector pose.
  3. Repeat at 10-15 spots spread over the catching area. Also turn the wrist
     around different axes between spots; this lets the script estimate where the
     ball sits on the box, so you do not have to measure that precisely.
  4. Type "solve". The script prints the error at each spot and saves the result.

Afterwards the saved JSON uses the same format as calibrate_camera.py, so the
tracker loads it directly:
  python -B scripts/track_ball.py --calibration calibration/camera_to_base.json --preview
A point pair CSV is also saved for calibrate_camera.py to cross-check the fit.

The ball must be still. This script does not move the robot.

Examples:
  # Read the robot pose over ROS 1 (franka_ros or Franka Interface):
  python scripts/calibrate_camera_live.py --robot ros --preview
  python scripts/calibrate_camera_live.py --robot ros --preview \
    --ros-topic /robot_state_publisher_node_1/robot_state
  # Read the robot pose with franky (libfranka Python bindings):
  python scripts/calibrate_camera_live.py --robot franky --robot-ip 172.16.0.2 --preview
  # Type or paste the robot pose by hand:
  python scripts/calibrate_camera_live.py --robot manual --preview
  # Re-solve saved samples, leaving out bad spots 3 and 7:
  python scripts/calibrate_camera_live.py --refit calibration/camera_samples.json --drop 3 7
"""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

import csv

# Ashutosh's calibrate_camera.py defines the JSON format track_ball.py loads.
# Importing it keeps the two tools writing the same format.
from calibrate_camera import (
    CameraToBase, COORDINATES, SOURCE_FRAME, TARGET_FRAME, fit_transform, load_calibration,
)
from track_ball import BALL_RADIUS_M, Detection, estimate_position


WINDOW = "Camera calibration: still ball"
DEFAULT_OUT = Path("calibration/camera_to_base.json")
DEFAULT_SAMPLES = Path("calibration/camera_samples.json")
MIN_SAMPLES = 6
# Turning the wrist at least this much between spots lets the solver find the
# ball's position on the box. Below it, a measured --ball-offset is required.
MIN_ROTATION_SPREAD_DEG = 25.0
# Minimum RMS wrist-induced displacement per meter of tool offset in any direction.
MIN_OFFSET_EXCITATION = 0.05
# Spots should cover the catching area; warn if any direction spans less.
MIN_COVERAGE_M = 0.15
# Reject a spot if the arm moved more than this while it was being recorded.
MAX_DRIFT_M = 0.002


# --------------------------------------------------------------------------
# Math: fitting the camera pose
# --------------------------------------------------------------------------

def nearest_rotation(m):
    """Closest proper rotation matrix to m."""
    u, _, vt = np.linalg.svd(m)
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1.0, 1.0, d]) @ vt


def kabsch(source, target):
    """Rotation R and translation t minimizing |R @ source + t - target|."""
    sc, tc = source.mean(axis=0), target.mean(axis=0)
    r = nearest_rotation((target - tc).T @ (source - sc))
    return r, tc - r @ sc


def rotation_spread_deg(rotations):
    """Largest angle between any two end-effector orientations."""
    worst = 0.0
    for i in range(len(rotations)):
        for j in range(i + 1, len(rotations)):
            c = (np.trace(rotations[i].T @ rotations[j]) - 1) / 2
            worst = max(worst, math.degrees(math.acos(np.clip(c, -1, 1))))
    return worst


def solve(camera_points, ee_poses, ball_offset=None, iterations=200, *, flat_face=None, ball_radius_m=BALL_RADIUS_M):
    """Fit camera-to-base (R, t) and, if not given, the ball offset in the EE frame.

    camera_points: (N, 3) ball centers in the camera frame.
    ee_poses: (N, 4, 4) end-effector poses in the base frame.
    flat_face: outward EE normal and signed contact-plane distance in meters.
    Model: R @ p_cam + t = R_ee @ offset + p_ee.
    """
    cam = np.asarray(camera_points, float)
    poses = np.asarray(ee_poses, float)
    if cam.ndim != 2 or cam.shape[1] != 3 or len(cam) < 3 or poses.shape != (len(cam), 4, 4):
        raise ValueError("Expected at least three paired camera XYZ and 4x4 Panda poses")
    if not np.isfinite(cam).all() or not np.isfinite(poses).all():
        raise ValueError("Calibration samples must be finite")
    rot = poses[:, :3, :3]
    pos = poses[:, :3, 3]
    if ball_offset is not None:
        if flat_face is not None:
            raise ValueError("Choose either a measured ball offset or a flat face")
        offset = np.asarray(ball_offset, float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError("Ball offset must be three finite values in meters")
    else:
        origin = np.zeros(3)
        basis = np.eye(3)
        if flat_face is not None:
            face = np.asarray(flat_face, float)
            if face.shape != (4,) or not np.isfinite(face).all():
                raise ValueError("Flat face needs a finite normal and signed distance")
            normal_length = np.linalg.norm(face[:3])
            if not 0 < normal_length < np.inf:
                raise ValueError("Flat face normal must be nonzero")
            normal = face[:3] / normal_length
            origin = normal * (face[3] + ball_radius_m)
            # Fit only the two remaining components along the contact plane.
            basis = np.linalg.svd(normal[None, :])[2][1:].T

        offset_axes = rot @ basis
        position_with_origin = pos + rot @ origin
        # An offset that maps to the same base displacement at every pose
        # is indistinguishable from camera translation. Centering exposes it.
        variations = (offset_axes - offset_axes.mean(axis=0)).reshape(-1, basis.shape[1])
        singular_values = np.linalg.svd(variations, compute_uv=False) / np.sqrt(len(rot))
        if singular_values[-1] < MIN_OFFSET_EXCITATION:
            raise ValueError(
                "Cannot separate the ball offset from camera translation. Collect wrist "
                "rotations about different axes or supply a measured --ball-offset X Y Z."
            )

        # Start with a linear fit treating the nine rotation entries as free.
        rows, rhs = [], []
        for p, axes, center in zip(cam, offset_axes, position_with_origin):
            a = np.zeros((3, 12 + basis.shape[1]))
            for k in range(3):
                a[k, 3 * k:3 * k + 3] = p
            a[:, 9:12] = np.eye(3)
            a[:, 12:] = -axes
            rows.append(a)
            rhs.append(center)
        x = np.linalg.lstsq(np.vstack(rows), np.concatenate(rhs), rcond=None)[0]
        coordinates = x[12:]

        # Alternate the rigid fit and refinement in the permitted offset directions.
        offset_matrix = np.vstack(offset_axes)
        for _ in range(iterations):
            target = offset_axes @ coordinates + position_with_origin
            r, t = kabsch(cam, target)
            world = cam @ r.T + t
            updated = np.linalg.lstsq(
                offset_matrix, (world - position_with_origin).reshape(-1), rcond=None
            )[0]
            change = np.linalg.norm(updated - coordinates)
            coordinates = updated
            if change < 1e-9:
                break
        offset = origin + basis @ coordinates

    target = np.einsum("nij,j->ni", rot, offset) + pos
    transform = fit_transform(cam, target)
    r, t = transform.rotation, transform.translation
    errors = np.linalg.norm(cam @ r.T + t - target, axis=1)
    return r, t, offset, errors


def check_errors(camera_points, ee_poses, ball_offset=None, *,
                 flat_face=None, ball_radius_m=BALL_RADIUS_M):
    """Leave-one-out error: fit without each spot, then measure that spot.

    This checks how the fit generalizes within the recorded pose set.
    """
    cam = np.asarray(camera_points, float)
    poses = np.asarray(ee_poses, float)
    out = []
    for i in range(len(cam)):
        keep = np.arange(len(cam)) != i
        try:
            r, t, offset, _ = solve(cam[keep], poses[keep], ball_offset,
                                    flat_face=flat_face, ball_radius_m=ball_radius_m)
        except ValueError as exc:
            raise ValueError(f"Check with retained spot {i + 1} left out failed. {exc}") from exc
        predicted = poses[i, :3, :3] @ offset + poses[i, :3, 3]
        out.append(np.linalg.norm(r @ cam[i] + t - predicted))
    return np.array(out)


# --------------------------------------------------------------------------
# Camera: finding a still ball
# --------------------------------------------------------------------------

def find_still_ball(cv2, image, brightness, ball_color="white"):
    """Return round blobs of the selected color, most circular first."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    if ball_color == "orange":
        mask = cv2.inRange(hsv, (5, 100, brightness), (27, 255, 255))
    elif ball_color == "yellow":
        # The lab ball can appear amber under warm illumination.
        mask = cv2.inRange(hsv, (18, 100, brightness), (39, 255, 255))
    else:
        mask = cv2.inRange(hsv, (0, 0, brightness), (179, 75, 255))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        (u, v), radius = cv2.minEnclosingCircle(contour)
        perimeter = cv2.arcLength(contour, True)
        if not 3 <= radius <= 60 or perimeter == 0:
            continue
        circularity = 4 * math.pi * cv2.contourArea(contour) / perimeter**2
        if circularity >= 0.6:
            found.append((circularity, Detection(round(u), round(v), radius)))
    found.sort(key=lambda item: -item[0])
    return [d for _, d in found]


def locate(rs, cv2, align, frames, brightness, ball_color, ball_radius_m):
    """Ball center in the camera frame for one frame pair, plus the detection."""
    aligned = align.process(frames)
    color, depth = aligned.get_color_frame(), aligned.get_depth_frame()
    if not (color and depth):
        return None, None, None
    image = np.asanyarray(color.get_data())
    for ball in find_still_ball(cv2, image, brightness, ball_color):
        # estimate_position also checks the blob's size against its depth,
        # which helps reject other objects of the same color.
        position, _ = estimate_position(rs, np, depth, ball, ball_radius_m=ball_radius_m)
        if position is not None:
            return position, ball, image
    return None, None, image


def draw(cv2, image, ball, text):
    preview = image.copy()
    if ball is not None:
        cv2.circle(preview, (ball.u, ball.v), round(ball.radius), (70, 240, 80), 2)
    cv2.rectangle(preview, (0, 0), (preview.shape[1], 30), (0, 0, 0), -1)
    cv2.putText(preview, text, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW, preview)
    cv2.waitKey(1)


def average_ball(rs, cv2, pipeline, align, args):
    """Average the still ball's camera position over about args.average_s seconds."""
    points, ball, image = [], None, None
    ready, frames = pipeline.try_wait_for_frames(6000)
    if not ready:
        return None, "No RealSense frames in 6 s. Check the camera connection and retry this spot."

    frames_seen = 0
    end = time.monotonic() + args.average_s
    while True:
        frames_seen += 1
        p, b, img = locate(
            rs, cv2, align, frames, args.brightness, args.ball_color, args.ball_radius_m
        )
        if img is not None:
            image = img
        if p is not None:
            points.append(p)
            ball = b
        if args.preview and image is not None:
            draw(cv2, image, ball, f"averaging... {len(points)}/{frames_seen} frames valid")
        if time.monotonic() >= end:
            break
        ready, frames = pipeline.try_wait_for_frames(2000)
        if not ready:
            return None, "RealSense frames stopped during capture. Check the connection and retry this spot."

    if len(points) < 0.6 * frames_seen:
        return None, f"ball found in only {len(points)}/{frames_seen} frames"
    pts = np.array(points)
    median = np.median(pts, axis=0)
    keep = pts[np.linalg.norm(pts - median, axis=1) < 0.01]
    if len(keep) < 0.5 * len(pts):
        return None, "ball position jumped around; is it still and clearly visible?"
    spread_mm = 1000 * keep.std(axis=0).max()
    return keep.mean(axis=0), f"{len(keep)} frames, spread {spread_mm:.1f} mm"


def live_preview(rs, cv2, pipeline, align, args):
    """Keep the preview window updated while waiting for typed input."""
    frames = pipeline.poll_for_frames()
    if frames:
        p, ball, image = locate(
            rs, cv2, align, frames, args.brightness, args.ball_color, args.ball_radius_m
        )
        if image is not None:
            text = ("ball found  XYZ=({:+.3f}, {:+.3f}, {:.3f}) m".format(*p)
                    if p is not None else "ball NOT found")
            draw(cv2, image, ball, text + " | press Enter in terminal")


# --------------------------------------------------------------------------
# Robot: reading the end-effector pose (read only, never commands motion)
# --------------------------------------------------------------------------

def column_major_to_matrix(values):
    """Franka's O_T_EE is 16 numbers in column-major order."""
    m = np.asarray(values, float).reshape(4, 4).T
    if not np.allclose(m[3], [0, 0, 0, 1], atol=1e-6):
        raise ValueError("pose is not a valid 4x4 transform (check number order)")
    if not np.allclose(m[:3, :3].T @ m[:3, :3], np.eye(3), atol=1e-3):
        raise ValueError("pose rotation is not orthonormal (check number order)")
    return m


class RosPose:
    """Read the measured O_T_EE from a ROS 1 arm-state publisher."""

    def __init__(self, topic):
        try:
            import rospy
            from roslib.message import get_message_class
        except ImportError as exc:
            raise RuntimeError("Source the ROS 1 workspace in this Python environment") from exc

        rospy.init_node("catchbox_camera_calibration", anonymous=True,
                        disable_signals=True)
        self.rospy = rospy
        self.topic = rospy.resolve_name(topic)
        message_type = dict(rospy.get_published_topics()).get(self.topic)
        if message_type is None:
            raise RuntimeError(f"No publisher on {self.topic}. Check the ROS master and --ros-topic.")
        if message_type not in ("franka_msgs/FrankaState", "franka_interface_msgs/RobotState"):
            raise RuntimeError(f"{self.topic} publishes {message_type}, expected Panda arm state")
        self.msg_type = get_message_class(message_type)
        if self.msg_type is None:
            package = message_type.split("/")[0]
            raise RuntimeError(f"Cannot import {message_type}. Source the workspace with {package}.")

    def read(self):
        msg = self.rospy.wait_for_message(self.topic, self.msg_type, timeout=2.0)
        return column_major_to_matrix(msg.O_T_EE)


class FrankyPose:
    """Read the end-effector pose with franky (libfranka). Does not move the robot."""

    def __init__(self, ip):
        from franky import Robot
        self.robot = Robot(ip)

    def read(self):
        state = self.robot.state
        return column_major_to_matrix(np.asarray(state.O_T_EE.matrix).T.reshape(-1))


class ManualPose:
    """Paste the 16 O_T_EE numbers (column-major, as Franka prints them)."""

    def read(self):
        text = input("  Paste O_T_EE (16 numbers): ").replace(",", " ").replace("[", " ")
        values = [float(x) for x in text.replace("]", " ").split()]
        if len(values) != 16:
            raise ValueError(f"expected 16 numbers, got {len(values)}")
        return column_major_to_matrix(values)


# --------------------------------------------------------------------------
# Saving and reporting
# --------------------------------------------------------------------------

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def error_stats(errors_m):
    mm = 1000 * np.asarray(errors_m)
    return {"count": len(mm), "rms": float(np.sqrt(np.mean(mm**2))), "max": float(mm.max())}


def recorded_ball_radius(saved, requested):
    # Older files used 40 mm and did not record the diameter.
    radius = float(saved.get("ball_radius_m", BALL_RADIUS_M))
    if not math.isfinite(radius) or radius <= 0:
        raise ValueError("Saved ball diameter must be positive and finite")
    if requested is not None and not math.isclose(requested, radius):
        raise ValueError(f"Saved spots used a {2000 * radius:g} mm ball. Start a new sample file "
                         "for a different ball diameter.")
    return radius


def report_and_save(samples, serial, args):
    """Solve, print a plain-language report, and save the tracker's JSON format."""
    dropped = set(args.drop or [])
    numbered = [i for i in range(1, len(samples) + 1) if i not in dropped]
    keep = [samples[i - 1] for i in numbered]
    if len(keep) < MIN_SAMPLES:
        print(f"Need at least {MIN_SAMPLES} spots to solve (have {len(keep)}).")
        return False
    if not serial:
        print("Camera serial unknown; cannot save a calibration the tracker will accept.")
        return False
    cam = np.array([s["camera_xyz_m"] for s in keep])
    poses = np.array([s["ee_pose_base"] for s in keep])
    offset = args.ball_offset
    r, t, offset, fit = solve(
        cam, poses, offset, flat_face=args.flat_face, ball_radius_m=args.ball_radius_m
    )
    spread = rotation_spread_deg(poses[:, :3, :3])
    if args.ball_offset is None and spread < MIN_ROTATION_SPREAD_DEG:
        print(f"The wrist only turned {spread:.0f} degrees across spots. Either turn it "
              f"more (at least {MIN_ROTATION_SPREAD_DEG:.0f}) between spots, or measure "
              "the ball position on the box and pass --ball-offset X Y Z.")
        return False

    check = check_errors(
        cam, poses, args.ball_offset, flat_face=args.flat_face, ball_radius_m=args.ball_radius_m
    )
    base_points = np.einsum("nij,j->ni", poses[:, :3, :3], offset) + poses[:, :3, 3]

    print("\nError at each spot:")
    print("  fit   = how well this spot agrees with the calibration")
    print("  check = error when this spot is left out and predicted")
    bad = np.median(check) * 2.5
    for i, f, c in zip(numbered, fit, check):
        flag = f"   <-- bad spot? add --drop {i}" if c > bad and c > 0.01 else ""
        print(f"  spot {i:2d}: fit {1000 * f:5.1f} mm | check {1000 * c:5.1f} mm{flag}")
    fit_stats, check_stats = error_stats(fit), error_stats(check)
    print(f"  fit   RMS {fit_stats['rms']:.1f} mm, worst {fit_stats['max']:.1f} mm")
    print(f"  check RMS {check_stats['rms']:.1f} mm, worst {check_stats['max']:.1f} mm")
    rms = check_stats["rms"]
    verdict = ("GOOD" if rms < 8 else "USABLE; more spread-out spots would help"
               if rms < 15 else "POOR; check the ball is firmly attached, then redo")
    print(f"  -> {verdict} (the box opening is about 120 mm wide)")

    span = base_points.max(axis=0) - base_points.min(axis=0)
    print(f"\nArea covered by spots: x {100 * span[0]:.0f} cm, y {100 * span[1]:.0f} cm, "
          f"z {100 * span[2]:.0f} cm")
    narrow = [axis for axis, s in zip("xyz", span) if s < MIN_COVERAGE_M]
    if narrow:
        print(f"  Warning: spots span less than {100 * MIN_COVERAGE_M:.0f} cm along "
              f"{', '.join(narrow)}. Accuracy outside this area will be worse; add spots "
              "further out in that direction.")

    print(f"\nCamera position in robot base frame: "
          f"x={t[0]:+.3f}  y={t[1]:+.3f}  z={t[2]:+.3f} m "
          f"(distance {np.linalg.norm(t):.2f} m from base)")
    print("  Sanity check: does that roughly match where the tripod really is?")
    offset_method = "given" if args.ball_offset is not None else "solved"
    if args.flat_face is not None:
        offset_method = "solved along flat face"
    print(f"Ball offset on the end-effector frame: "
          f"({offset[0]:+.3f}, {offset[1]:+.3f}, {offset[2]:+.3f}) m ({offset_method})")

    # Same keys as calibrate_camera.py, so track_ball.py --calibration loads it.
    transform = CameraToBase(r, t)
    result = {
        "source_frame": SOURCE_FRAME,
        "target_frame": TARGET_FRAME,
        "camera_serial": serial,
        "translation_units": "m",
        "rotation": transform.rotation.tolist(),
        "translation_m": transform.translation.tolist(),
        "fit_error_mm": fit_stats,
        "check_error_mm": check_stats,
        "check_method": "leave-one-out over recorded spots",
        "made_by": "calibrate_camera_live.py",
        "ball_offset_in_ee_m": offset.tolist(),
        "ball_offset_was_solved": args.ball_offset is None,
        "dropped_spots": sorted(dropped),
        "wrist_rotation_spread_deg": spread,
        "coverage_m": span.tolist(),
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    if args.flat_face is not None:
        result["flat_face_in_ee"] = {
            "outward_normal": args.flat_face[:3],
            "contact_plane_distance_m": args.flat_face[3],
            "ball_radius_m": args.ball_radius_m,
        }
    save_json(args.out, result)
    load_calibration(args.out, serial)  # confirm the tracker will accept the file

    # Point pairs in calibrate_camera.py's CSV format, so its fit can verify ours.
    # That script needs separate check rows; every 4th spot is held out as one.
    pairs = args.out.with_name(args.out.stem + "_pairs.csv")
    with pairs.open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow((*COORDINATES, "set", "spot"))
        for k, (i, c, b) in enumerate(zip(numbered, cam, base_points)):
            role = "check" if k % 4 == 3 else "fit"
            writer.writerow((*np.round(c, 6), *np.round(b, 6), role, i))

    print(f"\nSaved calibration to {args.out}")
    print(f"Saved point pairs to {pairs}")
    print(f"Use it:  python -B scripts/track_ball.py --calibration {args.out} --preview")
    return True


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def wait_for_line(rs, cv2, pipeline, align, args, prompt):
    """input() that keeps the preview window alive on Linux."""
    print(prompt, end="", flush=True)
    if args.preview:
        import select

        while True:
            live_preview(rs, cv2, pipeline, align, args)
            ready, _, _ = select.select([sys.stdin], [], [], 0.03)
            if ready:
                break
    line = sys.stdin.readline()
    return line.strip() if line else "quit"


def collect(args):
    import cv2
    import pyrealsense2 as rs
    from check_camera import camera_session, print_stream_profiles

    robot = {"ros": lambda: RosPose(args.ros_topic),
             "franky": lambda: FrankyPose(args.robot_ip),
             "manual": ManualPose}[args.robot]()

    with camera_session(rs, fps=args.fps) as (pipeline, profile):
        print_stream_profiles(rs, profile)
        serial = profile.get_device().get_info(rs.camera_info.serial_number)
        samples = []
        if args.samples.exists() and args.resume:
            saved = json.loads(args.samples.read_text())
            if saved.get("camera_serial") not in (None, serial):
                raise RuntimeError(f"{args.samples} was recorded with camera "
                                   f"{saved['camera_serial']}, not {serial}")
            try:
                args.ball_radius_m = recorded_ball_radius(saved, args.ball_radius_m)
            except (TypeError, ValueError) as exc:
                raise RuntimeError(str(exc)) from exc
            samples = saved["samples"]
            print(f"Resumed {len(samples)} saved spots from {args.samples}")
        elif args.samples.exists():
            print(f"Note: starting fresh; {args.samples} will be overwritten at the first "
                  "spot (use --resume to add to it).")
        if args.ball_radius_m is None:
            args.ball_radius_m = BALL_RADIUS_M
        session = {"camera_serial": serial, "ball_radius_m": args.ball_radius_m, "samples": samples}
        align = rs.align(rs.stream.color)
        print(__doc__.split("Afterwards")[0])
        while True:
            cmd = wait_for_line(
                rs, cv2, pipeline, align, args,
                f"\n[{len(samples)} spots] Enter = record spot | 'undo' | 'solve' | 'quit': ",
            ).lower()
            if cmd in ("q", "quit", "exit"):
                break
            if cmd == "undo":
                if samples:
                    samples.pop()
                    save_json(args.samples, session)
                    print("  removed last spot")
                continue
            if cmd == "solve":
                try:
                    report_and_save(samples, serial, args)
                except ValueError as exc:
                    print(f"  Could not solve: {exc}")
                continue
            if cmd:
                print("  unknown command")
                continue

            # Read the pose before and after the camera averages, so a spot is
            # rejected if the hand-guided arm was still drifting. Manual entry
            # is read once, to avoid pasting twice.
            automatic = not isinstance(robot, ManualPose)
            try:
                before = robot.read() if automatic else None
            except Exception as exc:  # report and let the user retry
                print(f"  NOT recorded: could not read robot pose ({exc})")
                continue
            point, note = average_ball(rs, cv2, pipeline, align, args)
            if point is None:
                print(f"  NOT recorded: {note}")
                continue
            try:
                pose = robot.read()
            except Exception as exc:
                print(f"  NOT recorded: could not read robot pose ({exc})")
                continue
            if before is not None:
                drift = np.linalg.norm(pose[:3, 3] - before[:3, 3])
                if drift > MAX_DRIFT_M:
                    print(f"  NOT recorded: the arm moved {1000 * drift:.1f} mm while "
                          "recording. Let it settle and press Enter again.")
                    continue
            samples.append({"camera_xyz_m": point.tolist(), "ee_pose_base": pose.tolist()})
            save_json(args.samples, session)
            print(f"  spot {len(samples)} recorded | camera XYZ=({point[0]:+.3f}, "
                  f"{point[1]:+.3f}, {point[2]:.3f}) m | robot EE=({pose[0, 3]:+.3f}, "
                  f"{pose[1, 3]:+.3f}, {pose[2, 3]:+.3f}) m | {note}")
    if args.preview:
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--robot", choices=("ros", "franky", "manual"), default="manual",
                        help="How to read the robot pose (default manual)")
    parser.add_argument("--robot-ip", default="172.16.0.2", help="Robot IP for --robot franky")
    parser.add_argument("--ros-topic", default="/franka_state_controller/franka_states",
                        help="ROS 1 Panda arm-state topic (FrankaState or RobotState)")
    mount = parser.add_mutually_exclusive_group()
    mount.add_argument("--ball-offset", type=float, nargs=3, metavar=("X", "Y", "Z"),
                       help="Measured ball center in the end-effector frame (m)")
    mount.add_argument("--flat-face", type=float, nargs=4, metavar=("NX", "NY", "NZ", "D"),
                       help="Outward normal in the end-effector frame and signed distance "
                            "D in meters to the ball contact plane, including any tape gap. "
                            "The ball radius is added along the normal.")
    parser.add_argument("--preview", action="store_true", help="Show the camera view")
    parser.add_argument("--ball-color", choices=("white", "orange", "yellow"), default="white",
                        help="Color of the calibration ball (default white)")
    parser.add_argument("--brightness", type=int,
                        help="Minimum ball-pixel brightness (default 110 for yellow, 170 otherwise)")
    parser.add_argument("--ball-diameter-mm", type=float,
                        help="Measured ball diameter (default 40 mm for a new session)")
    parser.add_argument("--fps", type=int, choices=(15, 30), default=30,
                        help="RGB and depth frame rate (default 30)")
    parser.add_argument("--average-s", type=float, default=1.0,
                        help="Seconds of frames averaged per spot (default 1)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Result JSON path")
    parser.add_argument("--samples", type=Path, default=DEFAULT_SAMPLES,
                        help="Where recorded spots are saved after each spot")
    parser.add_argument("--resume", action="store_true",
                        help="Continue adding to spots saved in --samples")
    parser.add_argument("--refit", type=Path, metavar="SAMPLES_JSON",
                        help="Solve from saved spots without the camera or robot")
    parser.add_argument("--drop", type=int, nargs="+", metavar="N",
                        help="Spot numbers to leave out when solving")
    args = parser.parse_args()
    if args.brightness is None:
        args.brightness = 110 if args.ball_color == "yellow" else 170
    args.ball_radius_m = None
    if args.ball_diameter_mm is not None:
        if not math.isfinite(args.ball_diameter_mm) or args.ball_diameter_mm <= 0:
            parser.error("--ball-diameter-mm must be positive and finite")
        args.ball_radius_m = args.ball_diameter_mm / 2000
    if not 0 <= args.brightness <= 255:
        parser.error("--brightness must be between 0 and 255")

    if args.refit:
        try:
            saved = json.loads(args.refit.read_text())
            args.ball_radius_m = recorded_ball_radius(saved, args.ball_radius_m)
            ok = report_and_save(saved["samples"], saved.get("camera_serial"), args)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            print(f"Could not solve: {exc}", file=sys.stderr)
            ok = False
        return 0 if ok else 1
    if args.preview and sys.platform.startswith("linux") and not (
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    ):
        parser.error("--preview requires a graphical desktop session")
    try:
        collect(args)
    except KeyboardInterrupt:
        print("\nStopped. Recorded spots are saved in", args.samples)
    except RuntimeError as exc:
        print(f"Calibration error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
