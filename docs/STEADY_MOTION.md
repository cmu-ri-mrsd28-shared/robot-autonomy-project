# Steady-motion simulation

The simulation uses a 22-value observation: box-opening position and linear velocity; ball position and velocity; predicted intercept position, velocity and time; and three tracking, prediction and in-box flags. The actor outputs three bounded position actions.

The simulation command path uses the hardware `PolicyFrame`, workspace checks, Panda kinematics, restricted least-squares IK and joint limiter. Joints 1 and 4 move; joint 6 counter-rotates joint 4. Policy decisions run at 50 Hz, joint targets at the configured 100 Hz, and MuJoCo physics at 1 kHz. The simulation has its own box offset and translates the configured floor relative to the calibrated origin. Real robot dynamics, sensor latency and ROS timing are not simulated.

Run the 22-input checkpoint in MuJoCo:

```sh
python3 scripts/run_rollout.py
python3 scripts/run_rollout.py --no-view
```

The checkpoint at `artifacts/steady-motion-22-model/final_model.zip` was trained with the previous simulation controller. Its historical scores are not evidence of performance under the aligned controller; evaluate again before comparing. It is the no-distance-reward model; the training script still uses the original steady-motion reward until the next reward experiment is implemented.

The hardware model node now uses this 22-input actor and the same observation ordering as simulation. The NumPy actor export was checked against the saved checkpoint. This change has not been tested on the physical robot.

`scripts/train_steady_motion_50k.py` starts a fresh 22-input training run when explicitly launched and refuses to overwrite its output. It uses the movement-required and overhead-drop held-out banks. No training starts on import.
