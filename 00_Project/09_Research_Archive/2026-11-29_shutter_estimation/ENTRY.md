# 2026-11-29 — Measuring motion blur against motion (shutter fraction), first attempt

## Why
Owner's idea (2026-11-29): measure blur length against the distance an object moves, and use
it to set how much transparency motion-blurred edges get (and, later, to give inserted CG
elements such as a thrown ball the right blur). Physics: blur length L = shutter fraction s ×
motion per frame; a blurred edge's alpha is the sharp silhouette averaged along the motion over
L. If s is known per shot, blur alpha can be computed rather than guessed.

## Method (`scripts/estimate_shutter.py`)
Subject outline points (mask contour, every 6 px); motion v from DIS optical flow sampled 20 px
inside the subject (flow on the edge mixes in the static background; Farneback underestimated
24–48 px/frame motion); motion across the edge m = |v·n|; 10–90% width w of the image profile
along the normal. For a step edge blurred by a box of length L·|cos|, w ≈ w0 + 0.8·s·m.

## Data
Synthetic motion benchmarks `mb_flyaway_v{0,8,24,48}`, `mb_man_v{0,8,24,48}` (true s = 0.5,
16 shutter sub-samples, constant horizontal speed). `logs/shutter_synthetic.log`.

## Result
| clip | motion m (px/frame) | edge width w (px) |
|---|---|---|
| flyaway v0 / v8 / v24 / v48 | 0.9 / 8.2 / 22.5 / 43.7 | 10.5 / 13.5 / 19.5 / 27.5 |
| man v0 / v8 / v24 / v48 | 0.5 / 7.1 / 20.8 / 38.6 | 8.0 / 10.5 / 15.0 / 21.0 |

- **Across speeds** the model holds: slope of w on m = 0.398 (flyaway) and 0.342 (man), i.e.
  s = 0.50 and 0.43 against the true 0.5.
- **Within one shot** the estimate fails: the edge's own softness w0 (hair vs shoulder) is not
  known, and with constant speed the only variation is edge orientation, which also changes the
  edge type. Within-shot fits gave −0.97 to 2.9; the paired across-vs-along estimate 0.0–1.6.
  Not usable yet.

## Next
- Per-shot estimate needs speed variation over time (real shots accelerate) or a per-edge w0
  from the same edge at a slower frame; test on real footage (green-screen fighter clip).
- Practical default: 180° shutter (s = 0.5) is standard on drama/film cameras; use it unless
  camera reports say otherwise, and let the measurement flag disagreement.
- Then: physical blur alpha (sharp silhouette × motion kernel) blended into BiRefNet's alpha on
  moving edges, scored on the mb_* ground truth (with care: same physics as the truth) and on
  real blur.
