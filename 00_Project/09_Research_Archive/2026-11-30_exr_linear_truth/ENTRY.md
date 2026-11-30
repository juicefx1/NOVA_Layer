# 2026-11-30 — Original EXR plates, linear-light truth, and a mask-quality rule candidate

## 1. Rule v6 candidate: a truth-free mask-quality signal (`../2026-11-29_fine_hair/scripts/mask_disagreement.py`)
After the correction that "48 px wins when the mask is wrong", a signal for a wrong mask:
**rej** = mask pixels more than 3 px inside the mask edge that the 48 px pass calls background
(a48 < 0.3), per perimeter pixel. 11 runs (`logs/mask_disagreement_runs.log`, `logs/rule_v6_policy.log`):
| policy (mean edge MAE) | |
|---|---|
| per-run best | 0.1141 |
| always 8 px / always 48 px | 0.1299 / 0.1182 |
| v5 (shape change on SAM 2.1 masks) | 0.1217 |
| **v6 = v5 or rej >= 1.0** | **0.1148** (0.75–1.25 all ≈ 0.1148–0.1150) |
| v6, threshold chosen leaving the run out | 0.1176 |
Static runs: man rej 0.28 and flyaway 0.08 (8 px right) vs messy 1.40, back 3.90, longback 2.36 (48 px
right). Caveat: the high-rej runs are exactly the ones whose tracker-like masks swallowed background
people; with SAM masks the signal has not been measured. Not shipped: validate on SAM-mask renders.

## 2. The owner's original plates (`/Volumes/Extreme SSD/Matte_data`)
| shot | original | vs the 04_Assets movie |
|---|---|---|
| LIE_101_012_0070 | EXR 1920×1080 half, PIZ, 131 frames with gaps; **denoised** (35% less fine texture, small files) | same size, frame n ↔ EXR n+1001 |
| LIE_102_013_0020 | EXR 1920×1080 half, all 189 frames (+ DNxHR HQX mov) | pixel-aligned (shift 0.02 px), same grain |
| LIE_101_056_0050 | DNxHR HQX mov only | |
| LIE_107_012_0030 | EXR v001/v002 | |
Both are log-encoded (black ≈ 0.093, consistent with ARRI LogC3); the movie carries another, non-linear
look (cubic RGB fit EXR→movie residual 0.02).

## 3. Keying the original vs the movie (same frame, same keyer)
Background key noise (relative to the screen level): man 0.046 → **0.031**, windhair 0.041 → **0.022**;
the clip point that zeroes faint alpha drops 0.139 → 0.094 and 0.122 → 0.067, so fainter strands survive.
Difference between the two truths on the scored band: 0.057 (man), 0.076 (windhair) — larger than the
differences between methods we have been ranking (0.01–0.03).

## 4. The key's colour space matters more than its noise
Colour-difference keying is exact only in linear light (light mixes linearly in the camera). Keying the
same EXR frame after LogC3 → linear: mean alpha on soft hair pixels **0.30 (log) vs 0.58 (linear)** on
windhair, 0.63 vs 0.72 on man (mean |diff| 0.28 / 0.16). A physical check — unmix the pixel with the
alpha and look at the recovered hair colour (blue − red excess; opaque hair −0.027): movie-space key
−0.046 (alpha too low), linear key +0.0002 (slightly too high, a little screen left). So **every keyed
benchmark so far (built in the movie's encoding) under-states strand opacity**, consistently for all
methods (the comps were built with the same alpha, so rankings stay internally consistent), but
absolute statements about "the AI makes strands too opaque" (tile review, fine-hair study) are suspect.

## 5. Tool: `build_keyed_benchmark.py --key-exr PATTERN [--linear]`
- `--key-exr`: truth from the original EXR sequence; frames without an EXR are skipped and recorded.
- `--linear` (LogC3 EXR): key and composite in linear light (background movie → EXR encoding → linear
  through a cubic colour map fitted on frames of the same shot), encode back to the movie look and add the
  movie's own residual so untouched pixels equal the movie exactly (grain kept). Where to swap and where
  to score come from the movie key (the linear key calls fewer pixels pure screen and left screen patches
  unswapped in a first version). Tests: `tests/test_build_keyed_benchmark_linear.py`.
- Built: `kbx_102_013_man`, `kbx_101_012_windhair` (EXR, log space) and `kbl_102_013_man` (24 frames),
  `kbl_101_012_windhair` (14 frames; EXR gaps) in linear light.
- Open problem: the linear composites still show some blue at thin hair (the linear key is slightly too
  opaque, see the physical check); needs a calibrated unmixing (solve alpha against the opaque-hair colour)
  before these benchmarks are used to re-rank methods.

## 6. Addendum (same day): calibration of the linear truth
**CG renders as exact truth — not usable for hair.** `LIE_101_004_0020/lighting/images/crowdA` beauty
(`*_filtered.*.exr`: `Ci.rgb` + `a`) carries exact alpha, but the crowd is ~60–90 px tall figures far
away (30k opaque px, 9k soft px per frame; soft = anti-aliasing and motion blur, no strands). `bgA`
renders are full-frame environments (alpha 1). Kept as a possible "small distant people" truth later.

**Despill along the screen colour.** The screen on 101_012 is teal (G and B both lifted), so the
one-channel limit (B ≤ max(R, G)) turned blue spill into a teal cast and touched a red strap.
New `despill_along_screen`: reference = the channel the clean plate lacks most (R); subtract the largest
multiple of the local clean-plate colour that leaves the first screen channel at the reference. Colours
not lifted towards the screen get k = 0 (red strap untouched). Applied to opaque pixels too (screen light
falls on opaque hair; an earlier variant that skipped alpha ≥ 0.98 left saturated blue strands).
Visual check `06_Test/reports/linear_despill_v3_review.jpg`: teal cast on the hair gone. Test added.

**Truth artefact found and fixed: solid-core blob over flying strands.** On windhair frame 130 the
linear truth had a hard-edged alpha-1 blob over separate strands (local mean alpha 0.83, 57 % > 0.95;
the log truth 0.30): hole filling + closing of the subject mask had enclosed a strand mesh, and the
"solid core" rule forced it opaque. Fix: force the core only where the local opaque fraction
(Gaussian σ 5 of alpha > 0.5) exceeds `DENSE_CORE = 0.85`. Effect on the existing movie-based kb_*
truths (rebuilt to scratch, band |Δ|): windhair 0.0040, flyaway 0.0037, messy 0.0038, longback / man /
green / field ≤ 0.0001 — below the method differences we rank (0.01–0.03), so earlier results stand and
the stored kb_* truths were not replaced. kbx_* / kbl_* were rebuilt with both changes.

**Log vs linear, re-measured with the fixed core** (`truth_compare.py`, valid ±24 px band, rows 45:1030,
pixels soft in either truth): windhair 0.354 (log) vs **0.613** (linear), band |Δ| 0.123; man 0.587 vs
0.585, |Δ| 0.025. So the colour-space gap is real but shot-specific: large on the denoised flying-hair
plate, negligible on the man (the §4 numbers used another pixel selection). The physical check in §4
puts the linear key nearer the truth; both truths are kept and every re-score will be reported on both
(conclusions that flip between them are not claimed).

## 7. Re-score on the original-plate truths (8 px vs 48 px, tracker-like masks v2)
Fresh renders on the Mac (ComfyUI HR-2K normfold 1280; segmentation `birefnet.safetensors` 1024 →
`model_masks_v2.py`, now with `BENCH:FIRST:COUNT` and gaps skipped). The scorer
(`tools/comfyui_matting_benchmark.py score`) now skips frames missing from the truth and does not
measure temporal change across a gap. Log `logs/exr_truth_score.log`.

| benchmark (truth) | frames | 8 px MAE / gross / dtSSD | 48 px MAE / gross / dtSSD |
|---|---|---|---|
| kb windhair (movie key) | 120–131 (12) | 0.1414 / 16.0% / 0.235 | **0.1306** / 12.7% / 0.189 |
| kbx windhair (EXR, log) | 120–131 (7) | 0.1584 / 18.2% / 0.253 | **0.1388** / 13.5% / 0.197 |
| kbl windhair (EXR, linear) | 120–131 (7) | 0.1858 / 23.0% / 0.289 | **0.1566** / 17.4% / 0.228 |
| kbx windhair | 120–143 (14) | 0.1326 / 14.6% / 0.244 | **0.1204** / 11.2% / 0.191 |
| kbl windhair | 120–143 (14) | 0.1724 / 22.1% / 0.282 | **0.1526** / 18.2% / 0.237 |
| kb man (movie key) | 60–71 | **0.0742** / 8.4% / 0.113 | 0.1064 / 11.3% / 0.095 |
| kbx man | 60–71 | **0.0702** / 8.0% / 0.090 | 0.0982 / 10.4% / 0.077 |
| kbl man | 60–71 | **0.0865** / 10.4% / 0.109 | 0.1092 / 12.5% / 0.059 |

**The 8 px vs 48 px ranking is the same under all three truths** (windhair: 48 px by 8–16 %; man: 8 px
by 21–30 %), and both agree with rule v5 (windhair shape change 0.036 → 48 px, man → 8 px). The
earlier conclusions built on movie-key truths therefore stand.

Absolute bias does not: signed error on soft-truth pixels (`signed_err.py`) is −0.036 / −0.002
(movie key, 8 / 48 px), −0.018 / +0.028 (log EXR), **−0.25 / −0.22 (linear)** on windhair, but
−0.04 (log) vs **+0.10** (linear) on man. The direction flips between shots under the linear truth,
and each truth comes with its own composite (the network sees a different image), so no claim
"the AI makes strands too opaque / too transparent" is made from these benchmarks. A truth where
the composite is fixed and only the alpha encoding varies is needed for that question.
