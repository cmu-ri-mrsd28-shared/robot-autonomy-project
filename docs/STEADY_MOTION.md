# Steady-motion simulation

The simulation uses a 22-value observation: box-opening position and linear velocity; ball position and velocity; predicted intercept position, velocity and time; and three tracking, prediction and in-box flags. The actor outputs three bounded position actions.

The simulation command path uses the hardware `PolicyFrame`, workspace checks, Panda kinematics, restricted least-squares IK and joint limiter. Joints 1 and 4 move; joint 6 counter-rotates joint 4. Policy decisions run at 50 Hz, joint targets at the configured 100 Hz, and MuJoCo physics at 1 kHz. The simulation has its own box offset and translates the configured floor relative to the calibrated origin. Real robot dynamics, sensor latency and ROS timing are not simulated.

Run the 22-input checkpoint in MuJoCo:

```sh
python3 scripts/run_rollout.py
python3 scripts/run_rollout.py --no-view
```

The active checkpoint at `artifacts/steady-motion-22-model/final_model.zip` was trained with the previous simulation controller. Its historical scores are not evidence of performance under the aligned controller; evaluate again before comparing. It is the earlier no-distance-reward model; the training script now uses the post-catch reward below.

The hardware model node now uses this 22-input actor and the same observation ordering as simulation. The NumPy actor export was checked against the saved checkpoint. This change has not been tested on the physical robot.

Despite its filename, `scripts/train_steady_motion_50k.py` currently starts a fresh 100,000-step steady-and-soft run. It refuses to overwrite existing results. The reward gives up to 1 for the first inside-bottom impact, based on relative impact speed, and 1 after one continuous second inside. After catch confirmation, it pays up to 0.5 per second for the ball staying inside and up to 0.5 per second for a still box. The training reward uses simulation state, while the policy receives camera-estimated ball state.

The separate yellow-ball reward study and its 50k reference model are documented in [Reward experiments](REWARD_EXPERIMENTS.md). Its checkpoint and CPU actor export are stored in `artifacts/steady-motion-reference/`. They are not the active hardware model. The reference was trained using the experiment workspace snapshot, including the 50.8 mm, 19.96 g ball. The current project training script uses a different reward and ball model, so it does not reproduce the reference run.
