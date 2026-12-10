# Franka ball-catching simulation

A MuJoCo / robosuite simulation of a Franka catching a table-tennis ball in a 3D-printed box. The gripper holds the box handle; a CrossQ policy proposes a box-opening position, which is converted to joint targets using inverse kinematics.

**Robot control runs in simulation.** The standalone RealSense tracker reports ball position and velocity in camera coordinates or in the Franka base frame with a supplied calibration.

## Model and results

The new [steady-motion model](docs/STEADY_MOTION.md) and its CPU actor are also included. The ROS model node loads the steady-motion actor; the real camera publisher and hardware integration still need validation.

The original model is `artifacts/limited-thin-model/final_model.zip`. It was trained from scratch for 50,000 decisions using the thin box, a 20 ms decision interval, and joint targets for joints 1, 4 and 6. On 50 held-out simulated throws, the ball entered on 50 and remained in the box for one second on 49. On 20 harder throws aimed near opposite sides of the workspace, the corrected metric measured 13 retained catches. These results use exact simulated ball tracking and an ideal rigid grasp.

**The 20 cm radius constrains predicted landing points and desired opening targets, not the actual robot or its swept volume.** In the edge test the opening itself went outside the sphere. This is not a hardware safety boundary; a separately validated safety controller and collision checks are required.

The printed source is `assets/armbox-thin.STL`; `assets/armbox-thin-meters.STL` is the transformed rendering mesh. Five boxes approximate its non-convex cavity for collisions. The internal opening is approximately 13.5 × 13.5 cm, with 9.5 cm internal depth. Box and handle mass is assumed to be 250 g; the grasp is rigid and cannot slip.

The earlier 300,000-step seven-output residual model and its original-box results remain in `artifacts/original-model/`. It uses a different observation and box geometry.

### Run a rollout

```sh
python3 scripts/run_rollout.py                 # MuJoCo viewer, current model
python3 scripts/run_rollout.py --no-view       # headless
python3 scripts/run_rollout.py --model original  # earlier model and box
```

On macOS, the MuJoCo viewer may require `mjpython scripts/run_rollout.py`. `scripts/train_limited_thin_50k.py` starts a new training run and refuses to overwrite an existing run.

## Install and test

Requires Python 3.11 or 3.12. From this directory:

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[training]'
python3 -m pip install pytest pillow
python3 -m pytest -q
```

The offline video renderer also requires `ffmpeg` on `PATH`. Lock files record packages from the original environment and may require adaptation for a different platform.

## Camera tracking

For frame-rate and RGB exposure checks, see the [camera capture guide](docs/CAMERA_CAPTURE_TUNING.md).

Use `check_camera.py` to inspect the RealSense streams and `track_ball.py` to track a white table-tennis ball. The [camera implementation guide](docs/CAMERA_IMPLEMENTATION.md) describes the planned calibration and controller integration.

### RealSense D435 terminal check

Use Python 3.11 or 3.12 in a camera-only virtual environment. Connect the camera
to a USB 3 port and run these commands from the repository root:

```sh
python3 -m venv ~/.venvs/catchbox-camera
source ~/.venvs/catchbox-camera/bin/activate
python3 -m pip install -r requirements-camera.txt
python3 scripts/check_camera.py --seconds 10
python3 scripts/check_camera.py --preview
```

The script prints the device and active stream profiles, then reports paired
frame rate and median depth in a 5 × 5 patch at the center of the RGB image.
Point the camera at a flat target and check that the reading follows a known
change in distance. Zero depth pixels are skipped. RGB–depth timestamp skew is
reported when both frames use the SDK's global timestamp domain. Omit
`--seconds` to run until Ctrl+C.

With `--preview`, a window shows RGB on the left and colorized depth aligned
to RGB on the right. Black areas in the depth view have no valid depth. Press
`q` or Esc in the window to stop. The terminal readings continue during preview.

On Linux, if USB enumeration sees the camera but the SDK cannot access it,
check the [RealSense Linux device permissions and udev instructions](https://github.com/realsenseai/librealsense/blob/master/doc/distribution_linux.md).
The Python package needs a compatible wheel for your platform. See the
[RealSense Python SDK installation guide](https://github.com/realsenseai/librealsense/blob/master/wrappers/python/readme.md)
for supported environments.

If the stream stalls at 30 fps, try `--fps 15` with `check_camera.py`.
The live calibration script accepts the same flag. Both modes use
640 × 480 RGB and depth, so you can resume the same calibration session.

### Track a white table-tennis ball

```sh
python3 -B scripts/track_ball.py --preview --every-frame --seconds 10
```

The tracker requests 640 × 480 RGB and depth at 60 fps over USB 3. It prints
the active profiles and measured rate of fresh RGB-D pairs at normal exit.
Use `--fps 30` if the camera or connection cannot sustain 60 fps.

Keep the camera fixed and move the ball against a darker background. The
tracker looks for a bright, moving, round region. A green circle indicates a
valid camera-frame XYZ estimate. A yellow circle indicates a 2D detection with
unusable depth or timing. The tracker accepts surface depths from 0.3 to 3 m.
The terminal prints the camera timestamp, pixel center, and XYZ in meters
when available, or a reason the depth estimate was rejected. Use `--every-frame`
to log each fresh pair and `--brightness` to adjust the detection threshold.
Omit `--seconds` for a continuous preview. Press `q` or Esc to exit.

Position and velocity use the D435 optical frame, with axes pointing right,
down, and forward. After at least four valid positions over at least 45 ms,
the tracker fits velocity in m/s from the most recent 150 ms of capture times.
It restarts the fit after a gap longer than 75 ms or when positions disagree
with the fit by more than 3 cm. `valid=True` means the current XYZ is usable.
`velocity=unavailable` means the tracker is still gathering consistent
measurements for the fit.

When velocity is available, the terminal also prints a 50 ms straight-line
look-ahead in the camera frame. The ballistic prediction of where the ball
crosses the box opening will use the camera-to-Franka calibration and the
opening height.

To follow the code, start with `track()` in [track_ball.py](scripts/track_ball.py).
It reads each fresh pair, calls `detect_ball()` for the 2D candidate, then calls
`describe_detection()` to check timing and recover XYZ from aligned depth.
`MotionHistory` fits velocity from the valid timestamped positions.
[check_camera.py](scripts/check_camera.py) owns the shared camera startup and
cleanup and can also be run by itself to inspect the raw streams.


### Report ball coordinates in the Panda base frame

#### Collect poses in the lab

Keep the RealSense fixed relative to the Panda base. Plug the camera into the
machine running the calibration and use the RGB stream. Attach the calibration ball
rigidly to the end effector or catch box. Keep the ball in
view at every pose.

For automatic pose reads, source the lab's ROS 1 workspace in the same shell
that runs the camera script. The Franka Interface publisher can run on the
control PC while the RealSense is connected to the calibration machine.
Check that the calibration machine receives the measured `O_T_EE` before
starting a session.

```sh
topic=/robot_state_publisher_node_1/robot_state
timeout 5s rostopic echo -n 1 "$topic"/O_T_EE
python -B scripts/calibrate_camera_live.py --robot ros --ros-topic "$topic" \
  --preview --ball-color orange
```

For a yellow ball, use `--ball-color yellow`. Add `--ball-diameter-mm 50.8`
for the 2-inch lab ball. For a 40 mm ball, omit the diameter flag.
Use a new sample file when you change ball sizes. For white, omit the color flag.
For manual pose entry, use
`--robot manual` and paste all 16 numbers from the measured `O_T_EE` when
prompted. If the yellow ball is dim, try `--brightness 90`.
If the camera-only check is stable at 15 fps, pass `--fps 15` to the
calibrator as well.

Let the arm settle, then press **Enter** at each pose. Collect 10-15 poses
spread left/right, near/far, and high/low across the catch area. Tilt the wrist
about different axes at several poses so the solver can separate the ball
offset from the camera translation. If you know the ball center relative to
the origin of `O_T_EE`, pass the three signed distances along the EE axes
as `--ball-offset X Y Z` in meters. For a ball taped against a measured flat
face, use `--flat-face NX NY NZ D`. The first three values are the outward
normal in the EE axes. `D` is the signed distance from the EE origin to the
contact plane along that normal, including any tape gap. The solver adds the
ball radius outward and fits the two remaining components. For a face at
EE z = -0.10 m facing along negative EE z, the flag is
`--flat-face 0 0 -1 0.10`.

Type **`solve`** and review the check RMS and worst error. The check leaves
each pose out of the fit in turn. Verify additional measured points near
the catch zone before using a calibration to guide arm motion.

#### Resume or refit a session

Each accepted pose is saved immediately. Ctrl+C keeps the completed poses.
Add `--resume` to the same live command to keep collecting with the same
camera mount and ball attachment. Without `--resume`, the first new spot
replaces the previous samples file. For a new setup, use distinct
`--samples` and `--out` paths to keep the previous run available.

| File | Use |
|---|---|
| [camera_samples.json](calibration/camera_samples.json) | Raw camera XYZ and Panda EE poses. Use it to resume or refit offline. |
| [camera_to_base.json](calibration/camera_to_base.json) | Transform from the RealSense RGB optical frame to the Panda base frame, with camera serial and error statistics. Share this file with the tracking teammate. |
| [camera_to_base_pairs.csv](calibration/camera_to_base_pairs.csv) | Reconstructed point pairs exported by the live fit for inspection. |

Reproduce the saved fit in a separate file. Add a measured `--flat-face`
if you have the geometry for the same ball attachment.

```sh
python -B scripts/calibrate_camera_live.py \
  --refit calibration/camera_samples.json --drop 18 \
  --out /tmp/catchbox-camera-no-18.json
```

#### Preview with the saved calibration

The saved calibration uses 20 of the 21 recorded poses, excluding spot 18.
Its leave-one-out error is **25.3 mm RMS** and **47.9 mm worst**. The ball
offset was fitted from the recorded poses. Use the saved transform for
**tracking previews and logs**. Refit and verify independent points near
the catch zone before using it to command the Panda.

On the orange-ball tracking branch (`tcoy/camera-calibration`), copy the
JSON to the machine running the tracker and pass its path.

```sh
python -B scripts/track_orange.py --fps 30 --preview \
  --calibration /path/to/camera_to_base.json
```

Look for `base XYZ` in meters. The tracker checks the camera serial. If the
camera moves relative to the Panda, collect a new calibration.

#### Fit from surveyed points

Keep the camera fixed. From the camera environment, open the RGB preview
and click a stationary mark on a flat, matte surface.

```sh
python -B scripts/check_camera.py --sample-points
```

For each mark, record the printed camera XYZ and the XYZ of that **same
physical point** in the Panda base frame, both in meters. Use surveyed
reference points or a fixture whose marked point has a known robot-base
position. A flange or TCP reading is usable directly only if it describes
the mark itself. Spread at least six fit marks across the expected flight
volume, at different heights and depths, and reserve at least three
separate marks to check the fit.

Create `camera_points.csv` with this header. End each data row with `fit`
or `check`.

```csv
camera_x,camera_y,camera_z,base_x,base_y,base_z,set
```

Use the camera serial printed by the preview in place of `CAMERA_SERIAL`.

```sh
python -B scripts/calibrate_camera.py camera_points.csv \
  --serial CAMERA_SERIAL --output camera_to_base.json
```

Review the RMS and largest error for the `check` points before using the
coordinates. If the errors are too large for the box opening, check point
correspondences and depth quality before refitting. Recalibrate whenever the
camera moves relative to the base.

```sh
python -B scripts/track_ball.py --calibration camera_to_base.json --preview
```

Valid detections print `base XYZ` in meters. Velocity, when available, is
rotated into the same base frame in m/s. The 50 ms look-ahead is still a
linear extrapolation. This calibration uses the 640 × 480 RGB optical
stream on this branch.

## Interface

`LimitedPoseCatchCore` receives 25 values in this order: box opening position (3), linear velocity / 3 (3), angular velocity / 3 (3), ball position (3), ball velocity / 5 (3), predicted intercept position (3), predicted intercept velocity / 5 (3), time to intercept (1), and tracking-valid, prediction-valid and currently-in-box flags (3). The complete observation is clipped to [-10, 10]. Positions use the simulation world frame in meters; velocities use meters or radians per second before scaling. Invalid predictions are zeroed. See `PoseCatchCore.observation()` for the exact contract.

The model outputs three normalized values for the desired box-opening position relative to its fixed start. Restricted IK computes targets for joints 1, 4 and 6; joint 6 compensates for joint 4 to keep the box level. A simulation servo tracks those targets at 1 kHz. The decision interval is 20 ms. The Python hardware adapter and CPU policy node are prototypes; camera integration and validated physical safety controls remain incomplete.

For camera integration, see the [camera implementation guide](docs/CAMERA_IMPLEMENTATION.md). The original model's 60-value residual interface is separate and must not be mixed with the current checkpoint.

## Hardware prototype

The [hardware guide](docs/HARDWARE_ROS1.md) covers calibration, robot-state feedback, CPU model inference, the FrankaPy ROS adapter, mock inputs and logs. The integrated stack has not been tested on the robot; motion is disabled in its configuration. Camera-to-policy integration remains to be implemented.

## Architecture

![ROS nodes and topics on the robot](docs/images/ros_architecture.svg)

The ball tracker publishes the ball in `panda_link0`; `model_node.py` turns it and the box state into the policy's 25 inputs (through `PolicyFrame`) and publishes a box-opening target. `adapter.py` clamps the target into the 0.2 m sphere above the floor, solves restricted IK and streams smoothed joint targets to FrankaPy's `franka-interface`. `robot_state.py` reads the robot through FrankaPy and publishes the measured joints and box state. `send_target.py` publishes manual test targets instead of the model. Nothing publishes the ball on ROS yet: `track_ball.py` does not.

| Topic | Type | Published by | Used by |
|---|---|---|---|
| `/catchbox/ball_state` | `nav_msgs/Odometry` | ball tracker (not built yet); `mock_inputs` | `model_node` |
| `/catchbox/ball_tracking_status` | `std_msgs/Int8` | ball tracker (not built yet); `mock_inputs` | `model_node` |
| `/catchbox/ball_in_box` | `std_msgs/Int8` | ball tracker (not built yet); `mock_inputs` | `model_node` |
| `/catchbox/box_state` | `nav_msgs/Odometry` | `robot_state` / `mock_robot` | `model_node` |
| `/catchbox/robot_joints` | `sensor_msgs/JointState` | `robot_state` / `mock_robot` | `adapter` |
| `/catchbox_command_adapter/opening_target` | `geometry_msgs/PointStamped` | `model_node` or `send_target` | `adapter` |
| `/catchbox_command_adapter/joint_target` | `sensor_msgs/JointState` | `adapter` (every command) | `mock_robot` |
| FrankaPy sensor topic | `SensorDataGroup` | `adapter` (motion on) | `franka-interface` |

- The adapter holds until `/catchbox/robot_joints` is fresh, so run `robot_state.py` (or `mock_robot.py`) with it.
- Run only one publisher of `box_state` and `robot_joints`: `robot_state`, `mock_robot` or `mock_inputs --mock-box-state`.
- Run only one of `model_node` and `send_target`; both publish `opening_target`.

## Testing

```sh
docker build -t catchbox-ros-test .
docker run --rm --network none catchbox-ros-test
```

![ROS nodes and topics in the hardware-free test](docs/images/ros_testing.svg)

The test runs the same nodes as on the robot, with mock stand-ins for the ball tracker and the robot. It first sends targets directly to the adapter (as `send_target` would), checks they reach the fake robot, then checks hold and return to center. Finally it starts `model_node` and `mock_inputs` and checks the full chain: fake ball, 25 model inputs, policy targets, adapter joint stream. The adapter runs with `--mock-robot`, which forces motion off and never connects to FrankaPy. `mock_robot.py` follows commanded joints instantly; it is not a dynamics simulation. See the [hardware guide](docs/HARDWARE_ROS1.md#hardware-free-ros-test-in-docker) for details.
