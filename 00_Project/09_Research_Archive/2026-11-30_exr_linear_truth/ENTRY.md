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

## 8. Rule v5 vs v6 on real SAM 2.1 Small masks — v6 rejected, v5 threshold questioned
Renders from the SAM 2.1 Small masks of the shape check (`sam2s_shape_masks`, 11 frames per clip,
9 clips; HR-2K 1280 via ComfyUI, presets default 8 px / flying_hair 48 px → `model_s8` / `model_s48`).
Script `scripts/sam_v6_check.py`, logs `logs/sam_v6_check.log`, `logs/sam_v6_score.log`.

| clip | shape (SAM) | rej | 8 px MAE / dtSSD | 48 px MAE / dtSSD | better | v5 | v6 |
|---|---|---|---|---|---|---|---|
| man | 0.004 | 0.70 | **0.0604** / 0.064 | 0.1016 / 0.073 | 8 | 8 | 8 |
| flyaway | 0.006 | 0.06 | **0.0383** / 0.066 | 0.0451 / 0.062 | 8 | 8 | 8 |
| short_hair | 0.005 | 0.00 | **0.0368** / 0.058 | 0.0427 / 0.074 | 8 | 8 | 8 |
| long_hair | 0.050 | 0.02 | 0.1161 / 0.223 | **0.0897** / 0.156 | 48 | 48 | 48 |
| windhair | 0.036 | 1.28 | **0.1136** / 0.240 | 0.1226 / 0.183 | 8 | 48 | 48 |
| field | 0.037 | 6.83 | **0.1109** / 0.130 | 0.1833 / 0.088 | 8 | 48 | 48 |
| messy | 0.006 | 3.20 | **0.0712** / 0.100 | 0.1158 / 0.106 | 8 | 8 | 48 |
| longback | 0.008 | 14.71 | **0.0893** / 0.124 | 0.2346 / 0.156 | 8 | 8 | 48 |
| green | 0.010 | 17.36 | **0.0601** / 0.090 | 0.0987 / 0.078 | 8 | 8 | 48 |

Policy means: always 8 px **0.0774**, always 48 px 0.1149, per-clip best 0.0745, **v5 0.0835**, v6 0.1089.

- **v6 is rejected.** With SAM masks, `rej` is high exactly where 8 px wins (messy 3.2, longback 14.7,
  green 17.4): the 48 px pass itself leaks or drops regions (longback: it spreads onto the
  soft-focus man beside her, `06_Test/reports/longback_sam_48.jpg`), so "48 px disagrees with the
  mask" is not evidence that the mask is wrong. The earlier v6 gain came from tracker-like masks that
  swallowed neighbours — a property of the proxy masks, not of SAM.
- **v5 is worse than always-8 px on SAM masks** (0.0835 vs 0.0774): its two borderline picks
  (windhair 0.036, field 0.037, both just above 0.035) lose on MAE (+8 %, +65 %). Only long_hair
  (0.050) gains from 48 px. 48 px still has lower dtSSD on windhair/field (−24 %, −32 %), the old
  accuracy-vs-steadiness trade-off. A threshold of ~0.045 would give the per-clip best on these 9
  clips, but it is chosen in-sample on 9 clips (2 of them the same shot) — not shipped; noted as the
  candidate for the next shot-rule revision, together with the "0.03–0.04 zone" question.
- Mask quality again decides the answer: ideal masks → 8 px, tracker-like proxies → 48 px often,
  real SAM masks → 8 px except genuinely fast long hair.

## 9. Threshold check on new windows (set up; prediction written before any render)
Scan of every screen shot for 12-frame windows by ideal-mask shape change (`scripts/scan_shape.py`):
only LIE_101_012 reaches the 0.03–0.07 zone (107_012 0.006–0.012 ideal, but 0.037 with SAM during the
camera pan; 101_056, 116_028 ≤ 0.012). Seven new windows of 101_012 that do not overlap windhair
(120–143) or long_hair (180–203): w000 (ideal 0.066), w042 (0.039), w078 (0.074), w096 (0.038),
w162 (0.037), w216 (0.033), w240 (0.077) → `kb_101_012_wNNN` (movie key, background 116_039 from 40).
Caveat: same shot and actress as windhair / long_hair — new motion, not a new shot.

Truth-tool fix found while checking these: the §6 density test also refused to fill grain speckle that
a bluish sheen leaves in dark hair (interior holes 2.7k → 11.8k px on w162 frame 168). Now only wide
gaps count (opening 9×9 of alpha < 0.5 before the density): 3.7k px, the strand-mesh blob stays fixed.
Effect in the scored band ≤ 0.002 (kbl windhair 0.0022, w162 0.0014), so stored kbx/kbl are kept.

**Prediction** (SAM 2.1 Small masks, `Claude outputs/run_sam2_threshold_windows.command`): windows with
SAM shape change ≥ 0.045 favour 48 px on edge MAE, windows in 0.035–0.045 favour 8 px. If the
0.035–0.045 windows favour 48 px instead, the current threshold stands.

SAM 2.1 Small tracking (MPS ~0.78 s/frame, IoU vs truth 0.95–0.96; `logs/sam2_threshold_windows.log`),
shape change ideal → SAM: w000 0.066 → 0.065, w042 0.039 → **0.033**, w078 0.074 → 0.070, w096 0.038 →
**0.032**, w162 0.037 → **0.026**, w216 0.033 → 0.029, w240 0.077 → 0.073. SAM masks read lower than
the ideal ones in the middle zone, so **no window falls in 0.035–0.045**: the 0.035 and 0.045 rules
choose the same here (48 px for w000/w078/w240, 8 px for the rest). These windows can only test the
two ends (≥ 0.065 → 48 px better? < 0.035 → 8 px better?), not between the thresholds.

**Result** (HR-2K 1280, SAM masks, frames a+1…a+11; `logs/threshold_windows_score.log`):

| window | SAM shape | 8 px MAE / gross / dtSSD | 48 px MAE / gross / dtSSD | v5 pick |
|---|---|---|---|---|
| w000 | 0.065 | **0.1019** / 11.5% / 0.234 | 0.1192 / 11.1% / **0.202** | 48 ✗ |
| w042 | 0.033 | **0.0843** / 8.3% / 0.188 | 0.0964 / 7.9% / **0.180** | 8 ✓ |
| w078 | 0.070 | **0.1065** / 12.1% / 0.233 | 0.1228 / 11.8% / **0.188** | 48 ✗ |
| w096 | 0.032 | **0.0921** / 9.0% / 0.215 | 0.1027 / 8.1% / **0.190** | 8 ✓ |
| w162 | 0.026 | **0.1063** / 12.1% / 0.206 | 0.1413 / 13.3% / **0.160** | 8 ✓ |
| w216 | 0.029 | **0.1093** / 11.8% / **0.221** | 0.1707 / 16.8% / 0.286 | 8 ✓ |
| w240 | 0.073 | **0.0876** / 9.1% / 0.214 | 0.1126 / 9.5% / **0.193** | 48 ✗ |

**The prediction failed at the top end**: 8 px has the lower edge MAE in all 7 windows, including the
three with SAM shape change 0.065–0.073 (by 14–28 %). 48 px keeps its steadiness advantage (lower dtSSD
in 6 of 7, −4 to −22 %) and gross errors are similar, except w216 where 48 px spreads onto the woman
behind and the haze (`06_Test/reports/w216_review.jpg`). Note the truth still shows a speckle cluster
inside the hair there (interior, outside the scored band).

**Across all SAM-mask runs now (16: §8's 9 clips + these 7)**, 48 px wins edge MAE once (long_hair,
0.050 — a benchmark built differently: keyed subject over the LIE_103 crowd plate). Shape change alone
does not separate that case from w000/w078/w240. Conclusion for the product: with real tracker masks
the narrow 8 px region is the accurate default even on wind-blown long hair; 48 px buys temporal
steadiness at an accuracy cost. Product change (rule v5 → always 8 px, 48 px as an opt-in for
steadiness) needs the owner's decision.

## 10. Final check with a production artist matte (LIE_107_012_0030) — set up, prediction first
The owner copied the shot's comp folder: `comp/precomp/src/alpha/alpha_v001` (Nuke, 93 frames, EXR n+1001,
data window around the two people) = premultiplied **linear** foreground + A, made by a compositor. Its RGB
equals LogC3→linear of the plate EXR in opaque areas (ratio 1.000 on R, G, B), which confirms the LogC3
assumption of §2/§4. Alignment with the movie key: n+1001, no shift (upper-body |Δ| 0.0076).

**What it says about our keyed truth** (`kb_107_012_field`, frames 12–35):
- In the band of the key's subject mask, key vs artist MAE 0.171 / 16 % gross — almost all at the
  **top edge of the concrete wall**: the key's subject mask merges the opaque, non-screen wall, and a
  strip of its top edge is screen-backed and scored (`06_Test/reports/prod_err_20.jpg`). A set edge was
  being scored as subject edge (like the car window on `green`, §2026-11-29).
- In a band around the artist's silhouettes (people only), key vs artist MAE **0.070**, signed +0.025,
  gross 5.1 %. On the bob hair the key has a ring of ~0.85 alpha on an edge that is opaque in the plate
  and in the artist matte (`prod_zoom_18.png`): the colour-difference key reads edge spill / sheen as
  transparency. So keyed truths carry a ~0.07 edge error of their own on clean opaque edges.
- Existing field renders scored in the people band: against the artist matte 48 px wins
  (SAM masks 0.0501 vs 0.0780; proxy masks 0.0395 vs 0.1017), against the key 8 px wins (0.0594 vs
  0.0904). The two truths disagree on the ranking — but these comps were built from the key, so neither
  is the exact truth for them.

**New benchmark that is exact by construction** (`scripts/build_production_benchmark.py`): the artist's
foreground (unpremultiplied, despilled along the screen colour, premultiplied again) over the CG
station environment `LIE_101_004_0020 bgA` (no people, scene-linear) in linear light, encoded to the
movie look, plate grain on the foreground. Truth = artist A, valid everywhere. Windows `kp_107_012_a`
(12–23, CG 1001), `_b` (40–51, CG 1040), `_c` (70–81, CG 1080). Visual check `kp_review*.jpg`: no spill
line, no lookalike people (the first try over TEST_0020 had a person in a puffer jacket behind them).

**Prediction** (before SAM tracking and rendering): on SAM 2.1 Small masks 8 px has the lower edge MAE
on all three windows (16 earlier SAM runs: 15 for 8 px), with 48 px steadier. If 48 px wins here, the
keyed truths' opaque-edge ring is suspected of favouring 8 px, and the 16-run conclusion must be
re-examined before any product change.

**Result** (SAM 2.1 Small IoU vs the artist matte 0.983–0.985; SAM shape change 0.012 / 0.008 / 0.008 →
rule v5 picks 8 px; `logs/production_windows_score.log`, `06_Test/reports/kp_b_zoom.png`):

| window | 8 px MAE / gross / dtSSD | 48 px MAE / gross / dtSSD |
|---|---|---|
| kp_a (12–23) | **0.0278** / 3.8% / **0.056** | 0.0284 / 3.9% / 0.057 |
| kp_b (40–51) | **0.0287** / 4.2% / 0.043 | 0.0299 / 4.5% / **0.038** |
| kp_c (70–81) | **0.0289** / 4.7% / **0.041** | 0.0297 / 4.9% / 0.042 |

- The prediction held, but narrowly: 8 px is 2–4 % better on all three; steadiness is a tie. The large
  8-vs-48 gap on `kb_107_012_field` (0.111 vs 0.183 with SAM masks) was mostly the scored wall edge.
- Errors against an exact truth are about **3× lower** than on keyed benchmarks of comparable shots
  (0.028 vs 0.06–0.11): a large part of what keyed benchmarks call "error" is the key's own edge error.
  Rankings on keyed benchmarks have so far survived every truth change (§7, here); absolute numbers do not.
- Against the artist matte the AI matte is slightly **too transparent on soft edge pixels**
  (−0.14 on pixels with 0.05 < A < 0.95; −0.016 over the band), the same for 8 and 48 px. The artist's
  edge is a little wider and softer — a production convention as much as physics, so this is reported
  relative to the artist, not as a physical bias.
- Limitation: this shot has a still, clean bob and a short-haired man; no production matte with flying
  hair exists in the data yet. The question "48 px for fast long hair" is answered only by keyed truths.

## 11. Conclusion of this entry (for the product decision)
Across every real-tracker-mask run (19: 9 clips + 7 windows on keyed truths, 3 windows on a production
matte), 8 px has the lower edge MAE in 18; 48 px wins once (long_hair) and is usually steadier.
Shape change does not identify the one case. Candidate product change (owner's decision): recommend
8 px by default; keep Flying hair (48 px) as an opt-in for steadiness. Truth-construction lessons:
score the set out (opening/wall edges), prefer production mattes when they exist, and key in linear light.

## 12. New camera originals: BIB_101_051 (ALEXA 35, ACES linear) — set up, prediction first
The owner added BIB_101_022_0080 (sofa, no person), BIB_101_051_0100 / 0370 / 0410 / 0480 (blue screen,
woman with long dark hair) and, for LIE_101_004_0020, the main1/src1 EXR plates plus **vendor roto** (10
layers, 198 frames; nearly hard edges: 1–8k soft px vs 0.1–0.6M opaque px per layer → silhouette truth,
not hair truth). BIB EXR headers: ARRI ALEXA 35, `acesImageContainerFlag` 1 (ACES2065-1 / AP0, linear),
5592×1920, shutter 180°.

Tool `scripts/build_bib_benchmark.py`. Lessons while building it (each visible in `kbb_review*.jpg`):
1. In AP0 RGB the blue screen is almost neutral (B − R tiny) and the colour-difference key **inverted**
   (screen opaque, face transparent): convert AP0 → AP1 (ACEScg) first.
2. The lens vignette (dark ellipse corners) is "opaque, not screen" and became the subject component:
   give the keyer a subject box inside the vignette.
3. The vignette also darkens the screen far below the keyer's global screen level (half the screen
   left unswapped): key on a copy flattened by a smooth gain from the blurred screen signal (alpha is
   invariant to a smooth multiplicative gain), composite with the unflattened plate and clean plate.
4. 0100 (hands in hair, the richest hair) is dropped: navy flags and a white prop on both sides key
   as opaque and merge into the subject mask. 0370 has too little screen.
Benchmarks (16:9 crop around the subject → 1920×1080, exposure-normalised, LogC3-encoded frames over the
CG station): `kbb_051_0410` (1001–1012), `kbb_051_0410b` (1035–1046), `kbb_051_0480` (1001–1012),
`kbb_051_0480b` (1050–1061, walking away, box widened so she is not cut). Ideal-mask shape change
0.001 / 0.001 / 0.022 / 0.040.

**Prediction** (before SAM tracking and renders): 8 px has the lower edge MAE on all four; on
`0480b` (moving long hair, shape ≈ 0.04) the margin is smallest and 48 px is steadier.

**Truth-tool bug found on 0410**: SAM vs key mask IoU 0.48. The keyer's hole filling flood-filled from
the top-left corner, so for a subject spanning the full frame height everything on her other side became
a "hole" and joined the subject mask. Now a hole is a background component that touches no image border
(`build_keyed_benchmark.py`). 0480 unchanged, 0480b ≤ 0.05 % px (its SAM masks kept); 0410/0410b rebuilt
and re-tracked (SAM IoU 0.978 / 0.954). Earlier benchmarks: subjects did not span the full height.

**Result** (`logs/bib_windows_score.log`):

| window | SAM shape | 8 px MAE / gross / dtSSD | 48 px MAE / gross / dtSSD | better |
|---|---|---|---|---|
| 0410 (static, front) | 0.001 | 0.0785 / 9.5% / 0.079 | **0.0775** / 7.9% / **0.067** | 48 (−1 %, tie) |
| 0410b | 0.001 | **0.0803** / 10.8% / 0.078 | 0.0939 / 11.1% / **0.065** | 8 (+17 %) |
| 0480 (front) | 0.022 | **0.0518** / 4.6% / 0.143 | 0.0552 / 3.6% / **0.119** | 8 (+7 %) |
| 0480b (walking away, hair moving) | 0.040 | 0.0755 / 9.3% / 0.211 | **0.0671** / 8.1% / **0.172** | **48 (−11 %)** |

The prediction failed on 0480b (48 px wins on accuracy and steadiness) and was a tie on 0410.

## 13. All real-tracker-mask runs (23) and a second signal
`scripts/second_signal.py`, `logs/second_signal.log`. Policy means (edge MAE): **always 8 px 0.0764**,
per-run best 0.0748, rule v5 0.0809, always 48 px 0.0992; 48 px better in 3 of 23 (long_hair −23 %,
kbb 0480b −11 %, kbb 0410 −1 %). Always-8 is within 2 % of the per-run oracle; v5 is 6 % worse than it.

Truth-free second signals tried for the 48 px cases — `ext` (48 px alpha mass > 4 px outside the SAM
mask per perimeter px), `gap` (ext − same for 8 px), `dis` (|a48 − a8| in the band): long_hair has a
large gap (5.3), but so do man, messy, field and longback where 8 px wins by 63–163 % (the wide region
spreads onto busy backgrounds), and 0480b has a small one (0.21). Neither these nor shape change
separate the three 48 px cases. What the 48 px wins share by eye: long hair moving away from the
body over a plain or soft background — not yet a measurable rule.

Product conclusion: recommend 8 px by default (it is also the most accurate fixed choice on every truth
type tested: keyed movie/log/linear, production artist matte, camera-original linear key); offer
Flying hair (48 px) for long hair in motion when temporal steadiness matters, as a user choice.

**Product change made (owner's decision, 2026-11-30)**: `shot_rules_v6` — Analyze shot recommends 8 px on
every shot; shape change only adds temporal smoothing and a note offering Flying hair (48 px) for
steadiness (commit 12fc7f1; Qt-free tests pass here, the full UI suite must run on the Mac).

## 14. Vendor roto on a real plate (LIE_101_004_0020 main1) — set up, prediction first
No screen: station platform, crowd, steam. Truth = vendor roto v002 layer `sc_char` (main characters,
several people in one layer; near-hard edges). Layers are full silhouettes (`mg_char_1st_layer`
overlaps `sc_char` by 68 % → dropped as a truth); for `sc_char`, the area hidden by `fg_char` is
excluded from scoring. Frames = the LogC3 plate EXR as a flat 8-bit image (`scripts/build_roto_benchmark.py`).
Windows `kr_101_004_sc_a` (1040–1051), `kr_101_004_sc_b` (1120–1131).
**Prediction**: 8 px has the lower edge MAE against the roto on both (busy background: the wide region
spreads onto neighbours, as on the crowd-background keyed benchmarks); absolute errors are larger than on
screen benchmarks because a hard roto edge scores every soft AI edge pixel (hair, motion blur) as error.

**Result** (SAM 2.1 Small IoU vs roto 0.972 / 0.909; `logs/roto_windows_score.log`, `06_Test/reports/kr_b_review.jpg`):

| window | 8 px MAE / gross / dtSSD | 48 px MAE / gross / dtSSD |
|---|---|---|
| kr_sc_a (1040–1051) | **0.0893** / 10.1% / **0.212** | 0.2004 / 21.8% / 0.215 |
| kr_sc_b (1120–1131) | **0.2073** / 21.8% / 0.337 | 0.5100 / 51.7% / **0.280** |

- Prediction held, by a wide margin: on a real crowd plate the 48 px region is 2–2.5× worse. With one
  mask over a whole group of people the crop is large, the model sees each person small, and inside the
  wide unknown band it decides its own salient object: heads, hats and arms of the roto'd people vanish
  (kr_b frame 1126). 8 px stays tied to the mask.
- On kr_sc_b SAM drifted (one roto'd man swapped for the man at the train door, a raised arm grew a
  blob), so 8 px also fails there (0.207): with a group in one layer the tracker, not the matting, sets
  the ceiling. For roto replacement on crowds, track people one by one.
- The roto edge is near-hard; part of every AI error here is soft edge vs hard spline, equal for both
  regions.
- With these two runs: 25 real-tracker runs, 48 px more accurate in 3; the v6 decision stands.

## 15. Per-person tracking on the crowd plate (set up; prediction first)
Question: §14 showed one mask over a group fails (tracker drift; the model drops heads and arms). Does
tracking each person separately fix it, fully automatically?
Initial objects (`scripts/split_people.py`): SAM 3.1 text detection in ComfyUI (`SAM3_Detect`,
prompt `person:40` — the `:N` suffix sets max detections; plain `person` returns only the top one),
instances kept if ≥ 60 % inside the group roto, clipped to it, made disjoint; uncovered group parts
(carried bags, a missed person) become extra objects. kr_sc_a: 8 people + 5 leftovers (98 % of the
group), kr_sc_b: 7 + 4 (97 %). Each object is tracked alone with SAM 2.1 Small
(`run_sam2_people.command`), matted at 8 px, and the per-object alphas are merged (max) and scored
against the group roto like §14.
**Prediction**: per-object tracking + 8 px beats the group mask + 8 px on both windows (0.0893, 0.2073),
most on kr_sc_b where the group track drifted.

**Result** (8 px; group mask = §14, per object = merged max of per-object mattes; `logs/people_score.log`,
`06_Test/reports/people_b_err.jpg`):

| window | group mask MAE / gross / dtSSD | per object MAE / gross / dtSSD |
|---|---|---|
| kr_sc_a (13 objects) | 0.0893 / 10.1% / 0.212 | **0.0773** / 8.7% / 0.212 (−13 %) |
| kr_sc_b (11 objects) | 0.2073 / 21.8% / 0.337 | **0.1532** / 16.8% / **0.283** (−26 %) |

Prediction held. The error map shows why: with one group crop every silhouette carries a band of
too-low alpha (the group crop is large, so each person is matted at low resolution and the edge erodes);
per-object crops remove that band almost everywhere. What remains on kr_sc_b is tracking: one leftover
object latched onto the man at the train door (not in the roto) and one person is lost behind another
(her mask empties from frame 1129 — empty frames get alpha 0). Cost: 24 objects × 11 frames = 257
inferences (~20 s each on the Mac) instead of 22.
Conclusion: for crowds, split the group automatically (SAM 3.1 `person:N` detection inside the
user's selection), track and matte per person, merge. Worth a product option ("matte people
separately") — not built yet; needs a re-detection step for people who leave and come back.


## 16. Product: per-person matting option (owner's request, 2026-11-30)
Recipe field `matting_subjects` (together | per_person; Schema 1.9, migration 1.8 → 1.9, snapshot
export and NOVA Comp accept 1.9, fingerprint omits the default). `app/per_person_matting.py` (split,
track, clip to the confirmed selection + 8 px, merge by max alpha with the strongest part's RGB),
`adapters/capabilities/comfyui_sam3_detect.py` + `sam3_detect_graph` (SAM3_Detect, `person:40`), wired in
`app/alpha_clip_service.py` (diagnostics `per_person`; frames where every part is lost matte the
selection itself, `per_person_parts: 0`). Matte Edge Settings → Subjects. Tests:
`tests/test_per_person_matting.py`, dialog test.

**End-to-end in the app (Mac, 2026-12-01, `scripts/app_per_person_e2e.py`).** `extract_alpha_clip`
with the production engine (ComfyUI BiRefNet HR-2K @1280, provider 1.6.0), kr_sc_a frames 1041–1051,
group mask = the SAM 2.1 Small group track, recipe radius 8, Subjects per_person vs together.
Per-person diagnostics: 9 people + 1 leftover part (97 % of the selection), master frame 1051, 3 empty
part-frames, tracker SAM 2.1 Small on MPS. Time: per-person 2302 s vs together 204 s (**11×**).

| run | edge MAE (±24 px) | full-frame MAE (rows 45:1030) | subject px missed / frame |
|---|---|---|---|
| app together 8 px | 0.1024 | **0.0143** | **17 112** |
| app per-person 8 px | **0.0931** | 0.0181 | 25 892 |
| research model_s8 (§14) | 0.1017 | 0.0143 | 17 345 |
| research model_pp8 (§15) | 0.0964 | 0.0185 | 17 504 |

The app reproduces the research edge gain (−9 %, research −5 % on this window), but the **edge band
hides a regression**: over the whole frame per-person is 27 % worse, in the app and in the research
merge alike. Two causes, seen on the frames (`Claude outputs/app_per_person_1047.png`):
1. *Holes:* inside the selection, regions no part covers (a person lost by its own tracker, the adult
   in the dark coat behind the girl from f1046) drop to zero; the group matte keeps them. 10–21 k px of
   subject lost per frame, largest hole 13 k px (f1048).
2. *Haze:* per-person crops give soft, wide halos around heads (alpha on background), which is why the
   research merge loses full-frame MAE with no more missed pixels.
Where it does help (heads in the back row, f1044–1051 around x≈1770) the shape matches the roto better
than the group crop's eroded edge.

*Scoring note (2026-12-01):* `app_per_person_e2e.py` scored without the validity mask, so it also
counted the parts of the roto hidden behind people in front (excluded in §14–15). Re-scored with the
§14 rules in §17: app together 0.0899 / per-person 0.0742 edge, full-frame 0.0120 / 0.0150. The
direction (edges better, whole frame worse) is unchanged.

**Verdict:** the §15 conclusion (per-person beats the group) holds only for the edge band and is
**corrected here**: not better overall. Keep `together` as the default; per-person stays an opt-in
and should not be recommended until (a) gaps — selection pixels no part covers — are filled from the
group matte and (b) the halo is measured again. Lesson: score full-frame MAE and missed-subject pixels
next to edge MAE whenever the matte's coverage can change, not only its edges.

## 17. Merging the selection's own matte with the parts (union)
Question: §16's holes come from parts the tracker lost. Does filling the uncovered selection, or simply
taking the max of the selection's matte and the parts' mattes, keep the edge gain without the losses?
No new inference: variants of existing renders (`scripts/gap_fill_study.py`), scored like §14 (edge
band ±24 px of the roto, validity mask, rows 45:1030) plus full-frame MAE, missed subject px (roto > 0.5,
alpha < 0.5) and extra px (roto < 0.5, alpha > 0.5), per frame. `fill` = per-person plus the group matte
where the selection is not covered by any part (+8 px); `clip` = per-person limited to the selection
+8 px; `union` = max(group matte, per-person merge).

| kr_sc_a 1041–1051 | edge | full | missed | extra |
|---|---|---|---|---|
| research group 8 px | 0.0893 | 0.0119 | 12 637 | 7 289 |
| research per-person | 0.0773 | 0.0136 | 16 781 | 5 404 |
| research fill | 0.0679 | 0.0119 | 13 542 | 5 523 |
| research fill + clip | 0.0673 | 0.0118 | 13 650 | 5 388 |
| **research union** | **0.0610** | **0.0081** | **4 152** | 8 991 |
| app together | 0.0899 | 0.0120 | 12 405 | 7 498 |
| app per-person | 0.0742 | 0.0150 | 19 443 | 5 223 |
| app fill (coverage ≈ alpha > 0.05) | 0.0717 | 0.0140 | 17 556 | 5 245 |
| **app union** | **0.0656** | **0.0088** | **5 334** | 8 828 |

| kr_sc_b 1121–1131 (group track drifted) | edge | full | missed | extra |
|---|---|---|---|---|
| research group 8 px | 0.2073 | 0.0506 | 68 523 | 15 729 |
| research per-person | 0.1532 | 0.0423 | 50 825 | 19 120 |
| research fill | 0.1535 | 0.0425 | 50 349 | 19 862 |
| **research union** | **0.1425** | **0.0360** | **36 813** | 22 944 |

The union wins every accuracy measure on both windows: against the group matte edge −32 % / −31 %,
full-frame −32 % / −29 %, missed subject pixels −67 % / −46 %; the price is more extra pixels (+23 % /
+46 %, background near people). Filling only uncovered pixels recovers little: the group matte and the
parts miss *different* things (the group crop erodes heads and arms, the parts lose whole people), so
each fills the other's gaps everywhere, not only outside the parts. Clipping the halo changes ≤ 1 %.
Frames (`Claude outputs/union_1047.png`, f1047): the lost adult behind the girl comes back from the
group matte, the back-row heads keep the per-person shape; extra alpha sits in gaps the roto leaves
between people, which both mattes fill.
Product (same day): `per_person_v2` — the render mattes the selection as well and merges it with the
parts (max alpha, RGB of the strongest). The app's union above is exactly what v2 produces (same
engine, same inputs), so no Mac re-run was needed. Cost: one more matting pass per frame (≈ +9 % over
per-person alone; per-person is still ≈ 12× slower than together on this 9-person shot).
Open: identity across frames (re-detection + DINOv2 / RTMPose matching, models in
`03_AI/09_REID_POSE_MODEL_RECORD.md`) for a lost person to get their own sharp part back; speed.

