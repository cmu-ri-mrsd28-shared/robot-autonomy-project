# Catching reward experiments

The yellow-ball study is documented separately from the earlier 4 cm ball experiments below. Scores from different balls, throw sets, or controllers are not directly comparable.

## Evaluation and interpretation

- The earlier experiments below were evaluated on two held-out banks: 50 throws requiring arm movement and 50 overhead drops. The movement-required bank is conditioned on the stationary box missing and on feasibility; it is not a representative sample of all possible throws.
- A catch means the ball remained fully inside the box for one continuous second. This is not necessarily the same as the later bottom-contact reward criterion.
- Post-catch movement is the total path length of the box opening from catch confirmation until the episode ends, averaged only over catches. Successful throws and remaining episode time can differ between models, so compare these numbers cautiously.
- Episodes last at most 3.5 s from launch and can terminate earlier on ball loss or controller fault. Policy decisions are every 20 ms. The held-out metrics are simulated and do not by themselves establish hardware performance.
- Each fresh model below is a single training seed, not an average across training seeds. The steady-and-soft 150k and 250k checkpoints are continuations of the same 50k run, with model, optimizer and replay restored; the environment random stream was restarted at each continuation.
- The original steady-motion, no-angular-velocity and no-distance models used the earlier simulation controller. Later runs used the hardware-aligned command path. Changes in performance across that boundary cannot be attributed to reward alone.
- Input sizes: the no-angular-velocity and no-distance models and all nine 80k ablations used 22 inputs. The original steady-motion model, full-reward controller comparisons, joint-limit/braking runs (including the 30/50 low-limit run), and the subsequent 500k run used 25 inputs. The attempted calibrated-home simulation also changed the modeled box attachment and throw set, so its results cannot be attributed to the home pose alone. The reconstruction was abandoned and does not establish a problem with the physical calibration.
- The recent steady-motion mixed-throw generator does not receive the environment’s calculated curriculum level: it uses full difficulty from the start. This includes the recent reward ablations and the 50k/250k controller comparison. Older base-environment runs may use a curriculum; they have not all been checked.

## Yellow-ball reward study

Six fresh CrossQ models were trained with the same 22-input observation, starting pose, hardware-aligned controller, and training seed (`20270522`). The simulated yellow ball is 50.8 mm in diameter and has a measured mass of 19.96 g. The simulator models it as a rigid sphere, so the foam deformation is not reproduced. Each model trained for 100,000 steps and was evaluated at 50,000 and 100,000 steps.

The evaluation uses two fixed sets of 50 throws, generated separately from training with seed `20280523`. The movement-required set was selected so that a stationary box does not catch the ball. The overhead set was not required to need movement. These sets were used to select checkpoints, so they are validation sets rather than an independent final test. Post-catch movement is the box-opening path length after catch confirmation, averaged over successful catches.

The full reward at each 20 ms decision is:

```text
reward = catch + dt * (5 * in_box + steady - distance),  dt = 0.02 s
```

`catch` pays 1 once after one continuous second inside. `in_box` is 1 while the ball is fully inside. `steady` is `in_box * max(0, 1 - box_speed / 0.05)`. `distance` is `(1 - in_box) * min(ball_to_opening_distance / 0.20, 1)^2`. The implementation uses a fixed -0.02 distance coefficient per step, which equals -dt at the 20 ms decision interval. The in-box and steady rewards start before catch confirmation. Each ablation uses the same terms and rates, with the listed components enabled.

| Reward | Movement 50k | Movement 100k | Overhead 50k | Overhead 100k | Movement at 100k (cm) | Overhead at 100k (cm) |
|---|---:|---:|---:|---:|---:|---:|
| Catch only | 0/50 | 0/50 | 42/50 | 41/50 | — | 11.3 |
| Catch + distance | 0/50 | 0/50 | 42/50 | 42/50 | — | 21.7 |
| Catch + in-box | 19/50 | 24/50 | 44/50 | 44/50 | 11.2 | 15.9 |
| Catch + steady | 0/50 | 1/50 | 42/50 | 42/50 | 7.2 | 5.7 |
| Catch + in-box + steady | 24/50 | 26/50 | 42/50 | 42/50 | 9.3 | 10.4 |
| Full reward | 30/50 | 21/50 | 42/50 | 42/50 | 13.2 | 14.0 |

The full-reward 50k checkpoint is the **reference model**. It caught 30/50 movement-required throws and 42/50 overhead drops. Mean post-catch motion was 11.2 cm and 12.9 cm respectively. The 100k full-reward checkpoint caught fewer movement-required throws. The catch + in-box + steady model reached 26/50 at 100k and moved 9.3 cm after those catches. These are single-seed findings, not a general ranking.

The saved reference is `artifacts/steady-motion-reference/model.zip`, with a NumPy actor export at `artifacts/steady-motion-reference/actor.npz`. The test throws are in `data/yellow-ball-evaluation/`. The export matches the saved actor numerically. Neither the reference model nor its export has replaced the active hardware policy or been validated on the physical robot. The training implementation for this study and raw run files remain in the local experiment workspace rather than the production package.

## Earlier held-out results (40 mm ball)

Movement is in cm; a dash would indicate unavailable data. Each success count has a denominator of 50.

| Model | Steps | Movement-required catches | Mean movement, catches | Overhead catches | Mean movement, catches |
|---|---:|---:|---:|---:|---:|
| Original steady-motion | 50k | 39/50 | 12.9 | 46/50 | 16.8 |
| 22-input, no angular velocity | 50k | 47/50 | 25.6 | 50/50 | 30.6 |
| 22-input, no distance reward | 50k | 47/50 | 21.0 | 50/50 | 25.1 |
| No-ball-in-box (second reward model) | 50k | 20/50 | 4.2 | 41/50 | 3.7 |
| No-ball-in-box, fresh longer run | 100k | 17/50 | 2.7 | 42/50 | 2.7 |
| Terminal soft-catch | 100k | 12/50 | 7.2 | 34/50 | 9.3 |
| Soft-catch paid at one second | 100k | 1/50 | 8.9 | 40/50 | 15.8 |
| Steady-and-soft | 50k | 19/50 | 17.3 | 42/50 | 15.8 |
| Steady-and-soft continuation | 150k | 34/50 | 15.1 | 42/50 | 15.2 |
| Steady-and-soft continuation | 250k | 25/50 | 9.9 | 43/50 | 11.7 |
| Steady-and-soft, all terms at 5/s | 50k | 7/50 | 8.1 | 41/50 | 10.1 |
| Catch + steady at 5/s | 50k | 12/50 | 6.3 | 42/50 | 5.3 |
| Catch + steady + in-box at 5/s | 50k | 29/50 | 7.9 | 42/50 | 9.6 |
| Distance to bottom + steadiness | 50k | 20/50 | 3.9 | 43/50 | 5.6 |
| Original full reward, hardware-aligned controller | 50k | 28/50 | 6.4 | 43/50 | 6.9 |
| Original full reward, hardware-aligned controller; fresh longer run | 250k | 34/50 | 5.8 | 44/50 | 6.1 |
| Full reward, hardware-aligned, 2 rad/s and 3 rad/s²; earlier two-center clamp | 50k | 19/50 | 8.0 | 41/50 | 5.7 |
| Full reward, hardware-aligned, 2.175 rad/s and 12 rad/s²; earlier two-center clamp | 50k | 26/50 | 25.8 | 38/50 | 32.8 |
| Full reward, hardware-aligned, later braking, opening-centered sphere | 50k | 24/50 | 18.7 | 41/50 | 21.2 |
| Full reward, hardware-aligned, normal braking, opening-centered sphere | 50k | 41/50 | 21.4 | 45/50 | 24.9 |


### Nine 80k reward ablations

Each is a fresh 80,000-step CrossQ run with seed 20270522, the same hardware-aligned controller, 22-input observation and held-out banks. The reward uses catch after one second inside; in-box pays from entry; the steady term starts after one second of bottom contact with a 60 ms contact-gap tolerance; soft impact pays once on inside-bottom contact; distance measures proximity to the inside bottom over 0.5 m. Continuous terms pay 1/s unless absent. Movement columns are mean box-opening path in cm, computed only on successful throws; em dash means no successful throw.

| # | Reward terms | Movement-required catches | Mean movement, catches | Overhead catches | Mean movement, catches |
|---|---|---:|---:|---:|---:|
| 1 | 10 catch | 1/50 | 12.7 | 41/50 | 18.9 |
| 2 | 10 catch + in-box | 6/50 | 19.3 | 40/50 | 23.2 |
| 3 | 1 catch + in-box | 23/50 | 14.5 | 42/50 | 18.3 |
| 4 | 10 catch + steady | 19/50 | 19.2 | 44/50 | 25.3 |
| 5 | 10 catch + in-box + steady | 1/50 | 7.6 | 46/50 | 12.2 |
| 6 | 10 catch + in-box + soft impact | 19/50 | 10.5 | 41/50 | 18.5 |
| 7 | 10 catch + in-box + steady + soft impact | 0/50 | — | 45/50 | 13.8 |
| 8 | 10 catch + distance | 0/50 | — | 42/50 | 17.7 |
| 9 | 10 catch + in-box + distance | 27/50 | 25.8 | 43/50 | 26.6 |

These are single-seed results. Run 9 had the most movement-required catches, with considerable post-catch motion. Run 3 outperformed run 2 in this sample while differing only in catch-bonus size; that does not establish that the same ranking holds across seeds. Each reward graph includes an optimistic theoretical maximum, not a demonstrated achievable maximum.

### Controller comparison and training length

With the original full reward, 25 inputs, same training seed and 50k steps, the earlier simulation controller caught 39/50 movement-required throws and moved 12.9 cm on average after successful catches; the hardware-aligned controller caught 28/50 and moved 6.4 cm. The overhead results were 46/50 and 43/50 respectively. A fresh hardware-aligned 250k run scored 34/50 and 44/50, with 5.8 cm and 6.1 cm post-catch movement respectively. This suggests the controller change and training length matter, but it does not isolate which controller difference caused the gap. The planned further breakdown was not run as part of that comparison.

### Braking and sphere-center comparison

With the full original reward, 25 inputs, the same 50k seed and the opening-centered sphere, the hardware-aligned controller with normal braking caught 41/50 movement-required throws and 45/50 overhead drops. Mean post-catch box-opening paths were 21.4 cm and 24.9 cm. The matched later-braking variant scored 24/50 and 41/50 with 18.7 cm and 21.2 cm paths. Both used simulation-only limits of 2.175 rad/s and 12 rad/s². The later-braking variant used half the normal stopping-distance estimate and allowed joint-command overshoot, while normal braking prevented goal crossing; thus the experiment compares those two combined behaviors. The high-limit override was not applied to the hardware configuration.

The earlier 26/50 high-limit result used the earlier two-center target clamp and is not the matched normal-braking baseline. The 41/50 result is the highest movement-required rate among the hardware-aligned runs in this record; the earlier-controller 22-input no-angular and no-distance models scored 47/50. All are single seeds. The 41/50 model's post-catch movement is relatively high.

### Joint-limit investigation

A separate simulation study sampled 400 launches from the training generator and selected the 15 incoming throws with the largest intended landing displacements, 13.6–14.0 cm from the opening center. The fixed sphere has a 20 cm radius, so these cases do not test its outermost 6 cm. The 250k full-reward policy using the hardware-aligned controller caught 11/15; the four failures hit the rim without entering. The commanded joints stayed at least 0.36 rad from configured position bounds. Replaying the same 15 throws with velocity/acceleration limits increased to 2 rad/s and 10 rad/s² produced the same catch/miss outcomes. These tests do not show the four misses were caused by joint-angle or speed limits, though other timing or control constraints remain possible.

Static IK using the restricted joints had 0.0–4.9 cm position error at the 15 intended landing targets; a seven-joint position-only solve reduced this to approximately zero. The same policy with the seven-joint solve caught 0/15; this changes both motion and box orientation and is not proof that lifting the restriction cannot help after retraining. A reset-time prediction discrepancy was also observed: for one throw the prediction was near 20 cm from center while its intended ballistic landing target was about 9.7 cm away. This discrepancy needs separate investigation and was not treated as an actual boundary throw. Detailed local measurements are in `outputs/joint-limit-study/study_final.json`.

## Reward definitions

Continuous rates below use the 20 ms decision interval: for example, 0.1 per step is 5.0 per simulated second. Let `inside` mean the full ball meets the simulator's box-interior criterion; `v_box` is box-opening speed in m/s. In each model the reward is based on simulation state, while the policy receives camera-style observations.

### 22-input, no distance reward

At each step:

```
r = 0.8 * first_catch_event
  + 0.1 * inside
  + 0.1 * inside * max(0, 1 - v_box / 0.05)
```

The first catch event pays once after a full second inside. In-box and steadiness pay from entry, including before the catch is confirmed. No explicit distance, soft-impact or second-catch term. The steady term alone can pay up to 5/s, and the in-box term another 5/s; they can outweigh the 0.8 one-time catch bonus.

### No-ball-in-box (second reward model)

- First catch: 1 once after one continuous second inside.
- Second catch: 0.1 once after a recognized escape and a subsequent continuous second inside; escape requires 0.1 s outside in that reward implementation.
- Steadiness: up to 0.1 per decision step (5/s), after the first catch and while inside, scaled as `max(0, 1 - v_box / 0.05)`.
- No separate ongoing in-box or soft-impact term.

### Steady-and-soft

The 50k/150k/250k chain used first catch 1 once, an inside-base impact bonus up to 1 once (linearly decreasing to zero at 2.5 m/s relative impact speed), then while inside after the catch 0.5/s for in-box and up to 0.5/s for steadiness. The stronger 50k comparison used 5/s for each ongoing term, retaining the catch and impact terms.

The two 50k ablations used catch 1 once and up to 5/s steady; one had no other term, the other added 5/s in-box. Both omitted the second-catch and impact bonuses. The 100k no-ball-in-box comparison retained its second-catch bonus.

### Distance to bottom + steadiness

- Distance reward: up to 1/s, linearly decreasing to zero at a ball-surface distance of 0.5 m from the nearest point on the finite inside bottom. Contact/overlap gives zero distance; positions below the floor plane earn zero distance reward, avoiding an underside target.
- Detect inside-base contact at the 1 ms physics interval. The ball must remain inside; allow up to 60 ms of contact interruption and count that gap toward the one-second timer. Leaving the box or a longer gap resets the timer.
- Once the timer reaches one second, reward steadiness up to 5/s while the timer stays active, using `max(0, 1 - v_box / 0.05)`. No separate catch, impact, in-box or second-catch bonus.
- Implementation and tests for this experiment are saved in the separate workspace experiment directory, not integrated into the project training script. Saved model and logs are likewise in the workspace results directory.

## Observations and open questions

1. The strongest movement-required result recorded here is 47/50 from the two earlier-controller 22-input models, but they showed substantial movement after catching. The opening-centered, normal-braking hardware-aligned run achieved 41/50 but also moved 21.4 cm on average after catching; no model here simultaneously demonstrates the earlier 47/50 catch rate and low post-catch motion under the hardware-aligned controller.
2. At 50k, adding an in-box reward to catch + steady coincided with 12/50 increasing to 29/50. The all-terms model scored 7/50. These are single-seed results, so neither finding establishes causation.
3. For steady-and-soft, moving from 50k to 150k increased movement-required catches from 19/50 to 34/50; at 250k they fell to 25/50. Mean post-catch motion decreased between 150k and 250k. More training was not monotonic in this run.
4. Delaying a reward and removing intermediate reward can make the learning signal sparse. The terminal and one-second soft-catch experiments changed several details simultaneously, so their poor results do not isolate timing as the cause.
5. In 32 selected successful simulated replays, strict uninterrupted bottom contact triggered a one-second contact timer in 18/32; a 20 ms contact-gap tolerance triggered it in 32/32. The chosen 60 ms tolerance was a design choice, not separately validated as optimal. Ball speed relative to the box exceeded 5 cm/s in 63% of sampled bottom-contact physics steps, so a simple ball-speed threshold could misclassify rolling as failure to settle.
6. For hardware, the camera can lose sight of the ball inside the box. Exact simulated contact is available for training reward, but the policy's hardware observations must use camera-visible estimates and remain consistent with training.
7. The team reported four real catches on video over roughly 50 throws, with better behavior on the camera-facing side. This is an informal observation, not a controlled matched evaluation.

## Artifact locations

The shared experiment workspace on the development machine is `~/Documents/ChatGPT/Robot Autonomy/`. Its `results/` directory contains run specifications, checkpoints, replay buffers, logs and held-out JSONs. The four sequential comparison runs are under `results/reward-comparison-20261206/`, each with `reward.png`. The nine 80k runs, their graphs, checkpoints and held-out data are in `results/reward-ablation-80k/`; the generated source snapshots are in `work/reward-ablation-80k/`. The full-reward controller comparisons are in `results/steady-original-reward-new-controller-50k/` and `results/steady-original-reward-new-controller-250k/`. The matched braking runs are in `results/steady-normal-brake-centered-50k/` and `results/steady-late-brake-50k/`; source snapshots are in the corresponding `work/` folders. The latest distance reward source and its three successful movement-required videos are under `work/distance-bottom-50k/` and `outputs/distance-bottom-50k/`, respectively. These paths are local and are not guaranteed to be present on another machine.
