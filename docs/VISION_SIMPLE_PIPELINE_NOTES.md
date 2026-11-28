# Context for an assistant: what we learned from the simpler ball-vision pipeline

## Ported into the current tracker (2026-11-28)

What was taken from the simple tracker into `measure_ball.py` (so also the ROS node),
scored with `python3 -B scripts/compare_trackers.py` on the 16 hand-labelled throws:

| Tracker | Final in-box answer | In-box frames on bounce-outs |
|---|---|---|
| current before the port (with the 2-frame / 0.1 s lock) | 10/16 | 216 |
| simple tracker | 14/16 | 35 |
| **current after the port** | **14/16** | **5** |

- **No 3D jump gate in the lock** (`BallLock.fits` judges position and size in the
  picture only). Depth at the rim jumped, so a ball falling off the rim was rejected
  and then counted as vanished into the box (132410).
- **Hough circles to follow a locked ball** (`hough_follow`): when no round blob is
  near the predicted spot, a Hough circle on the color mask there continues the
  track, so a smeared ball falling past the box is still seen (183039, 183055,
  183112). Only near the locked ball's prediction: used everywhere, stray circles
  started locks outside the box and cleared real catches (131140 ... 132429).
- Not taken: Hough for new locks; dropping the scene-change mask (tested: no
  measurable effect either way on these throws or the yellow recordings, so it stays);
  look-ahead change to the vanish rule (no effect).
- Both trackers still miss 183027 and 183047 (30 fps streaks).
- `compare_trackers.py` now passes the old orange thresholds and `--box taped`, which
  match these recordings; it is not a test of the yellow ball / crate.
- Yellow-ball check (no labels yet): throw_20261128_153546 still counts its one catch;
  ball followed in 94% of flight frames (was 89%).

## Handoff after the yellow-ball rebase

The results below are **historical**: the simple tracker and comparison were built
for orange 40 mm balls and the earlier taped black box. The current setup uses a
bright-yellow 2-inch (50.8 mm) soft ball and a blue crate. The `current` tracker
has since changed; do not treat the old comparison scores or its pipeline description
as results for the yellow-ball setup.

For the host-PC assistant: inspect this branch and decide how to port the simple
tracker's useful ideas to the current camera pipeline. The simple tracker is an
offline experiment; it is not wired into the ROS node. In particular:

- `scripts/compare_trackers.py` currently requests `--ball orange`, which the new
  parser rejects. The original orange recordings and outcomes are still valuable,
  but replacing that argument with `yellow` would not be a valid comparison on them.
- `scripts/simple_ball_tracker.py` hard-codes orange thresholds and relies on shared
  camera functions whose default ball size, color and box handling have changed.
  Port and verify these assumptions explicitly; test on recordings of the yellow
  ball before claiming improvements. Preserve the historic recordings and scores.
- Evaluate detection and position **during flight**, plus false detections,
  loss/reacquisition, in-box state and latency; a high count while the ball is held
  does not establish flight tracking performance. Recorded depth and color frames
  are available alongside their timestamps. The original learned background was not
  saved for the older recordings, so a reconstructed background is approximate.
- `measure_ball.py` has a standalone camera preview trajectory fitted from observed
  camera-frame samples and the detected box. `ball_vision_node.py --preview` has a
  separate overlay based on the ROS-published position and velocity and the model's
  fixed starting-height plane. These answer different questions; do not assume the
  two overlays predict the same intercept. Neither validates robot behavior.

The yellow-ball ROS node should inherit the shared parser's yellow default; the
old `parser.set_defaults(ball="orange")` was a rebase conflict and was removed.
The model's optional throw gate is enabled with `--throw-gate`. Keep the existing
ROS message contract and verify behavior on the physical station before motion.

The following describes the earlier experiment. A RealSense
D435 on a fixed stand watches an orange table-tennis ball (40 mm) being thrown at a black catch
box (blue tape stripes) held by the arm. The vision code publishes ball position, velocity and
an "in box" flag on ROS for the policy. Use the findings below; don't re-derive them.

## Pipelines compared
- **Current** (`scripts/measure_ball.py`, `VisionTracker`, used by `scripts/ball_vision_node.py`):
  empty-scene background model → scene-change mask → orange HSV mask → round-blob scoring
  (circularity, fill, solidity, RANSAC edge circle) → 3D from depth patch, else apparent size →
  `BallLock` (5-frame lock, size/3D-jump gates, Hough recovery search at the predicted pixel) →
  in-box from box outline + depth vs the box's front wall.
- **Simple** (`scripts/simple_ball_tracker.py`): orange HSV mask (hue 6–25; sat ≥ 235 & val ≥ 100,
  or sat ≥ 160 & val ≥ 150) → `cv2.HoughCircles` on the blurred mask (param2 = 8, r = 2–60 px) →
  2-frame lock, nearest circle to a constant-velocity prediction, lost after 0.25 s → in-box =
  seen inside the 2D box outline, or vanished at it. Reuses `find_catch_box` (needs depth) and
  `locate` (depth patch, else size) for 3D. No background model.

## Results on 16 recorded throws (`python3 -B scripts/compare_trackers.py`)
- Ground truth is `data/videos/outcomes.json`, checked by eye: 9 in, 7 bounced out. The
  README's "tracker saw it enter" columns are NOT truth (183112, 183128, 132410 bounced out;
  183027, 183047 went in).
- Final in-box answer: current 12/16, simple 14/16. Current keeps "in box" after a ball rests on
  the rim and falls out; simple clears it when it sees the ball outside.
- False "in box" frames on bounce-outs: current 77, simple 35. The remainder happen while the
  ball is physically on the rim/back of the box; a depth gate (ball behind the front wall) did
  not help (35 → 34), so it was dropped.
- Ball frames tracked: current 398, simple 715. A random sample of 48 simple-only frames were
  all the real ball. Hough sometimes fits too large a circle on motion blur (hurts size-based
  distance).
- Both miss 183027 and 183047: at 30 fps the ball is a streak in flight, so neither holds a
  lock when it drops in. 60 fps recordings track the flight fine.
- Removing the scene-change mask changes nothing measurable (same outcomes, same false frames,
  0 false locks in 488 ball-free frames, ~0.01 stray circles per ball-free frame), and removes
  the 1.5 s empty-scene startup and relearning. The orange thresholds already reject the lab
  background and skin. Risk: a still orange object in view; fix by ignoring circles that don't
  move while searching, not with a background model.

## Depth
- Keep depth (decided). It gives ~70% of 3D positions (depth patch median); the rest come from
  apparent size, which is ±~17% range at 2 m (ball ≈ 6 px radius).
- Detection and locking use pixels only; depth is used for 3D position, the box finder's size
  and front wall, and (current only) the in-box depth check and 3D-jump gate.
- RGB-only range is possible in free flight by fitting a ballistic arc in pixel space with known
  gravity (`fit_arc` in `scripts/recording_to_sim.py` does this offline, depth as a soft prior).
  Not adopted; a candidate improvement for in-flight positions/velocities.

## Replay harness
`scripts/compare_trackers.py` replays `data/videos/throw_*/` (color.mp4 + depth.npz + track.csv
timestamps) with a small pyrealsense2 stand-in (recordings have zero distortion). The current
tracker gets the per-pixel median of the recording as its empty scene. `--sheets DIR` saves
annotated frames around each in-box event.

## Open items
- `ball_vision_node.py` still uses the current tracker; switching needs the simple tracker to
  provide the node's status/in-box interface (~20 lines), ideally behind a flag.
- A bounce reverses direction, so the constant-velocity gate can miss the ball for several
  frames after it (seen in 183102, both trackers).
- Prefer 60 fps; at 30 fps flight tracking is poor for any circle detector.
