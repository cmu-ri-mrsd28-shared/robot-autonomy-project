# Steady-motion simulation

The simulation uses a 22-value observation: box-opening position and linear velocity; ball position and velocity; predicted intercept position, velocity and time; and three tracking, prediction and in-box flags. The actor outputs three bounded position actions.

The simulation command path uses the hardware `PolicyFrame`, workspace checks, Panda kinematics, restricted least-squares IK and joint limiter. Joints 1 and 4 move; joint 6 counter-rotates joint 4. Policy decisions run at 50 Hz, joint targets at the configured 100 Hz, and MuJoCo physics at 1 kHz. The simulation has its own box offset and translates the configured floor relative to the calibrated origin. Real robot dynamics, sensor latency and ROS timing are not simulated.

Run the 22-input checkpoint in MuJoCo:

```sh
python3 scripts/run_rollout.py
python3 scripts/run_rollout.py --no-view
```

The MuJoCo rollout script defaults to the checkpoint at `artifacts/steady-motion-22-model/final_model.zip`. The lab model node defaults to the 250k-step CrossQ actor in `artifacts/steady-motion-reference/`. It was trained with the earlier 40 mm ball. The export was checked against its saved checkpoint, but the actor has not been tested on the physical robot.

Despite its filename, `scripts/train_steady_motion_50k.py` currently starts a fresh 100,000-step steady-and-soft run. It refuses to overwrite existing results. The reward gives up to 1 for the first inside-bottom impact, based on relative impact speed, and 1 after one continuous second inside. After catch confirmation, it pays up to 0.5 per second for the ball staying inside and up to 0.5 per second for a still box. The training reward uses simulation state, while the policy receives camera-estimated ball state.

The yellow-ball reward study and its 50k model are documented in [Reward experiments](REWARD_EXPERIMENTS.md). That model used a 50.8 mm ball. The hardware default is now the earlier 250k-step model; Git history retains the previous 50k checkpoint and export.
