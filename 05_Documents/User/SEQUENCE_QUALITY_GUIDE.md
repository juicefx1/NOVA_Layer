# Sequence Quality Evaluation

## Status

Draft

## Audience

Artist, Supervisor, Developer, Release Engineer

## Purpose

`nova-sequence-quality` measures how close a candidate alpha/mask sequence is to a
reference sequence across a whole shot, not only one Master Frame. Use it to:

- turn artist review into repeatable numbers for each shot
- compare providers and settings (for example SAM2 tiny vs small, ViTMatte vs edge refine)
- detect regressions between NOVA builds on the same footage
- find the worst frames to review first

It complements `nova-real-benchmark`, which scores a single Master Frame hypothesis.

## Inputs

| Input | Accepted formats |
|---|---|
| Reference | Numbered PNG sequence: 8-bit or 16-bit grayscale matte, gray RGB, or RGBA (alpha channel is used) |
| Candidate | Same formats. NOVA RGBA PNG exports and `masks/` folders work directly |

Frames are matched by the trailing number in each filename (`alpha_000120.png` ↔
`render_0120.png`). Use `--candidate-frame-offset` when the two sequences are numbered
differently, and `--first-frame` / `--last-frame` to limit the range.

Every reference frame in range must exist in the candidate. Missing frames, size
mismatches, or color RGB files without alpha stop the run (exit code 2). The tool
never fills gaps or resizes frames.

## Reference authorship

`--reference-authorship` is required and decides whether a report can support a quality claim.

| Value | Meaning | Official quality claim |
|---|---|---|
| `independent_human_authored` | Artist rotoscoped the reference without model output | Allowed |
| `model_seeded_human_corrected` | Artist started from model output and corrected every frame in range | Allowed |
| `model_seeded_review_only` | Model output or algorithmic matte that was only looked at | Never: diagnostic only |

A report is an **official quality claim** only when the authorship is official **and**
at least one gate is configured **and** every configured gate passes.

## Metrics

| Metric | Uses | Better | Notes |
|---|---|---|---|
| IoU, precision, recall | Alpha binarized at `--threshold` (0.5) | Higher | Region overlap |
| Boundary F1 | Binarized edges, `--boundary-tolerance` px (2) | Higher | Same definition as `nova-real-benchmark` (`boundary_f1_square_tolerance_v1`) |
| SAD | Continuous alpha | Lower | Sum of absolute differences / 1000 (matting convention) |
| MSE | Continuous alpha | Lower | Mean squared error |
| Gradient error | Continuous alpha, Gaussian σ = 1.4 | Lower | Edge softness / hair detail mismatch, / 1000 |
| Temporal error (dtSSD) | Consecutive frames | Lower | Flicker and chatter that per-frame metrics average out. Restarts after numbering gaps |

SAD and gradient error grow with resolution. Compare them only between runs at the same resolution.

## Gates

| Option | Gate |
|---|---|
| `--min-mean-iou` | Mean IoU over the range |
| `--min-frame-iou` | Worst single frame IoU |
| `--min-mean-boundary-f1` | Mean boundary F1 |
| `--max-mean-sad` | Mean SAD |
| `--max-mean-temporal-error` | Mean dtSSD |

Without gates the run is diagnostic and exits 0. With gates it exits 0 on pass and 1 on fail.

Gate values are not calibrated yet. Start with values derived from the first
human-reviewed shots (for example mean IoU 0.90, worst-frame IoU 0.80, mean boundary F1 0.70),
then tighten them per shot category once enough references exist.

## Outputs

Written to `--output` (default `06_Test/reports/`):

- `sequence_quality_<suite>_latest.json`: settings, SHA-256 of both frame sets, summary, gates and per-frame metrics
- `sequence_quality_<suite>_latest.md`: summary table, gate results and the five worst frames
- `sequence_quality_<suite>_latest_frames.csv`: per-frame metrics for spreadsheets or plotting

## Example

```bash
nova-sequence-quality \
  --reference refs/shot010/alpha \
  --candidate exports/shot010/NOVA_Smart_Layer_1_v0003_png_sequence \
  --reference-authorship model_seeded_human_corrected \
  --suite shot010_v0003 \
  --min-mean-iou 0.90 --min-frame-iou 0.80 --max-mean-temporal-error 0.02
```

Diagnostic comparison from the GIFT 0140 roto trial (SAM2.1 tiny output used as the
reference, small as the candidate; neither is approved):

| Subject | Mean IoU | Min IoU | Boundary F1 | dtSSD |
|---|---:|---:|---:|---:|
| player_27 | 0.870 | 0.848 | 0.588 | 0.063 |
| player_5 | 0.948 | 0.927 | 0.818 | 0.050 |

The larger disagreement on player_27 matches the visual trial review. It shows where
the models differ, not which one is correct. Reports are under
`06_Test/reports/gift_0140_roto_trial/sequence_quality/`.

## Building the first reference set

1. Pick 5–10 shots that cover the hard categories: hair, motion blur, occlusion, overlap, low contrast.
2. For each shot, export NOVA's current result as a PNG sequence.
3. An artist corrects every frame in range (Nuke, Silhouette or similar) and exports a grayscale matte.
   Record it as `model_seeded_human_corrected`. Fully manual roto is `independent_human_authored`.
4. Keep the reference read-only and versioned. Re-running the tool records both SHA-256 digests.
5. Run each NOVA build or provider setting against the same references and compare reports.

## Motion-compensated flicker (no reference needed)

`nova-temporal-stability` scores how much a matte changes over time **after removing
real motion**. It estimates optical flow between consecutive source frames, warps the
previous alpha into the current frame, and measures the remaining difference on the
matte's edge region. Pixels where the flow is unreliable (forward/backward mismatch or
a brightness mismatch after warping, such as occlusions) are skipped.

```bash
nova-temporal-stability --source shot010/frames --alpha shot010/NOVA_Smart_Layer_1_v0003_png_sequence \
  --suite shot010_v0003
```

Requires OpenCV (installed with the `[depth]` or `[pose]` extras). The report lists, per
frame pair, the motion-compensated flicker, the share of edge pixels changing by more
than 0.1, the raw (uncompensated) change and the share of edge pixels with reliable flow.

Reading the result:

- Compare candidates on the **same shot**. Flow error itself adds a floor that depends on
  the footage: about 0.03 on fast, low-contrast hair; much lower on slow shots.
- A low "reliable flow" share (for example under 40%) means fast or thin motion; treat
  the number as indicative only.
- During fast camera moves or whip pans the flow itself fails. A sharper matte then scores
  *worse* than a soft one even when it is visibly steadier (BiRefNet HR vs lite on
  LIE_103 f127–133). Judge those sections by eye.
- `nova-sequence-quality`'s dtSSD needs a reference matte; this tool does not.

Measured examples (2026-11-25, `06_Test/reports/birefnet_trial/temporal/`):

| Shot | Matte | Flicker | Strong changes | Reliable flow |
|---|---|---:|---:|---:|
| First-shot, slow, 33 frames | Colour matting | 0.0190 | 4.5% | 99% |
| First-shot, slow, 33 frames | BiRefNet | 0.0110 | 1.5% | 98% |
| Hair plate, fast wind, 24 frames | BiRefNet | 0.0622 | 17.0% | 27% |
| Hair plate, metric floor (brightness-consistent proxy matte) | — | 0.0331 | 3.8% | 50% |

`--flow farneback` uses a second, independent flow estimator. Use it when evaluating
output that was itself produced with DIS flow (such as `nova-temporal-smooth`), so the
smoother is not graded by the same flow it used.

## Reducing flicker (`nova-temporal-smooth`)

`nova-temporal-smooth` blends each frame's alpha with its previous and next frame's
alpha, warped along DIS optical flow into the current frame. Blending happens only
where the flow is reliable and where the warped neighbour is close to the current
alpha; larger differences are treated as real change and kept. The filter is symmetric
and non-recursive (no lag, no trails), and the gates are soft and spatially smoothed so
the blend has no patch edges.

```bash
nova-temporal-smooth --source shot010/frames --alpha shot010/birefnet_rgba \
  --output shot010/birefnet_rgba_smoothed --strength 0.8 --tau 0.3
```

The same filter is available inside Smart Layer renders (Matte Edge Settings →
Temporal smoothing: Standard = 0.5/0.12, Strong = 0.8/0.3; render diagnostics record it).
RGBA input keeps its RGB; only alpha is replaced. `--first-frame/--last-frame` process a
chunk while still reading the neighbouring frames, so chunks join seamlessly.
Defaults (`--strength 0.5 --tau 0.12`) are conservative; `0.8 / 0.3` is stronger.

Measured (2026-11-25):

| Test | Input | Default 0.5/0.12 | Strong 0.8/0.3 |
|---|---:|---:|---:|
| Ground truth: real hair matte, known motion, no flicker (edge MAE) | 0 | 0.0005 | 0.0007 |
| Ground truth, flicker σ 0.05 (edge MAE) | 0.0233 | 0.0163 | 0.0137 |
| Ground truth, flicker σ 0.10 (edge MAE) | 0.0467 | 0.0386 | 0.0288 |
| First-shot, slow, measured with Farneback (independent, 98% reliable) | 0.0111 | — | 0.0091 |
| Hair plate, measured with DIS (same flow as the smoother; optimistic) | 0.0622 | — | 0.0414 |
| Hair plate, measured with Farneback (independent) | 0.1428 | — | 0.1372 |

The ground-truth test moves a real plate and BiRefNet matte by a known rotation and
translation and adds edge flicker: the strong setting removes 38–41% of the error and
adds almost nothing when there is no flicker. On the slow first shot the independent
check shows 18% less flicker (strong changes 1.45% → 1.04%). On the fast hair plate
Farneback is too inaccurate to resolve the difference (its own floor is far above the
DIS result), so the hair improvement is likely but not independently proven. No
ghosting or patch edges were seen on moving strands
(`06_Test/reports/birefnet_trial/hair_plate/smoothing_ghost_check.png`), and hard edges
cannot move: the similarity gate is applied per pixel, so each output stays within about
0.11 of the per-frame alpha.
Always review moving edges in the comp before delivering a smoothed matte.
