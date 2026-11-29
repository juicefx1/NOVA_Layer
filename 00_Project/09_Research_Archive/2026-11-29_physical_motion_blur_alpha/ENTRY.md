# 2026-11-29 — Physical motion-blur alpha (shutter × motion) on moving edges

## Idea (owner)
Measure how far the subject moves per frame, take the blur length from the shutter
(L = s × motion), and compute the alpha of motion-blurred edges instead of trusting the
matting model there.

## Method (`scripts/phys_blur.py`)
1. Motion: DIS optical flow (k−1→k, k→k+1, averaged), taken from the subject's core
   (alpha > 0.9, eroded) and spread outward with a normalised Gaussian (σ 15), so edge pixels
   carry the subject's motion, not the background's. `--field` = per-pixel; default = one
   translation per frame.
2. Physical alpha: the model's alpha (`matte`) or its 0.5 silhouette (`silhouette`) averaged
   along the motion over the shutter (s = 0.5, 16 samples).
3. Fusion: physical alpha replaces the model's within ±(L/2 + 2) px of the 0.5 edge, only when
   the 90th-percentile speed ≥ 2 px/frame.
Input matte: NOVA default 8 px (ComfyUI parity path).

## Results — synthetic motion ground truth (true s = 0.5; edge MAE / gross / dtSSD)
| clip | NOVA 8 px | physical (matte) | physical (silhouette) |
|---|---|---|---|
| flyaway 8 px/f | 0.0895 / 10.4% / 0.255 | 0.0900 / 10.5% / **0.247** | 0.0923 / 11.1% / 0.285 |
| flyaway 24 | 0.0997 / 11.8% / 0.284 | 0.1013 / 12.3% / **0.258** | 0.1008 / 13.1% / 0.271 |
| flyaway 48 | 0.1008 / 11.8% / 0.228 | **0.0986 / 11.4% / 0.196** | 0.1038 / 13.8% / 0.208 |
| man 8 (not used for tuning) | 0.0625 / 7.2% / 0.169 | 0.0627 / 7.2% / 0.166 | 0.0685 / 7.9% / 0.202 |
| man 24 | 0.0689 / 8.3% / 0.233 | 0.0699 / 8.1% / **0.221** | 0.0724 / 8.6% / 0.238 |
| man 48 | 0.0784 / 8.7% / 0.220 | **0.0768 / 8.5% / 0.196** | 0.0803 / 9.5% / 0.207 |
(Static clips unchanged: the speed gate leaves them alone. Per-pixel field on man 48: 0.0766.)

- Matte mode: **temporal steadiness −11 to −14% at 48 px/frame, −5 to −9% at 24**; edge
  accuracy −2% at 48, +1–1.5% at 24, neutral at 8. Silhouette mode is worse (binarising loses
  hair and soft edges).
- Edge position: BiRefNet's 0.5 edge is not pushed inward by blur — its offset from the truth
  is the same with and without motion (flyaway trailing edge +6.5 px static, +7.8 px at 48 px/f;
  `scripts/edge_offset2.py`). So there is no speed-dependent bias to learn and correct.
- Caveat: the synthetic truth was made with the same physics (translation, box shutter), so
  these numbers favour the method.

## Real footage — green-screen fighter (frames 91–118, fast non-rigid motion, no truth)
Reference-free flicker (`nova-temporal-stability --flow farneback`, a different flow than the
DIS used by the method): 0.0166 → **0.0164**; strong changes 3.54% → **3.19%** (−10%). Frame
102: a directional smear along the moving leg, otherwise the same matte.

## Decision
Promising but small. Not added to the product yet. Before that: (1) a real blur clip with
ground truth or artist review, (2) shutter per shot (2026-11-29_shutter_estimation: not yet
measurable within one shot; default 180°), (3) runtime (16 remaps per frame).
