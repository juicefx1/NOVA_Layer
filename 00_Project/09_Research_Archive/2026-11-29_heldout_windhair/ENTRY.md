# 2026-11-29 — First held-out test of the shot rules: wind-blown long hair (rule v3 fails → v4)

## Question
shot_rules_v3 recommends the 48 px edge region when the silhouette changes shape between
consecutive frames (deformation >= 0.035). It was fitted in-sample, with a single positive
case (long_hair, 0.059). Does it hold on a clip that was never used to set it?

## Data (held out)
- Plate `LIE_101_012_0070` (blue screen, never used before): woman, long hair blown by wind.
- Benchmark `kb_101_012_windhair`, frames 120–143, `tools/build_keyed_benchmark.py --screen blue
  --box 400,40,1750,1035`, background `LIE_116_039_0120` (crowd) from frame 40. Edge valid 72%,
  soft 27%. The see-through gap between neck and hair is real screen (checked at full size);
  tracking markers fall outside the valid region.

## Pre-registered prediction (written before any matte was rendered; `logs/heldout_prediction.log`)
`shot_rules_v3`: deformation 0.040 (composite and plate) → edge region **48 px**, smoothing
standard, bilinear (plate: + edge colour).

## Method
NOVA ComfyUI parity path (HR-2K normfold at 1280, 16-bit masks, NOVA bilinear resampling),
presets `default` (8 px) and `flying_hair` (48 px), each also with `nova-temporal-smooth`
(standard). Scored against the key alpha on valid edges, rows 45:1030.

## Result (`logs/heldout_score.log`; edge MAE / gross / dtSSD)
| output | MAE | gross | dtSSD |
|---|---|---|---|
| 8 px | **0.0836** | **7.90%** | 0.1855 |
| 48 px (Flying hair) | 0.1142 | 10.39% | 0.1837 |
| 8 px + smoothing | **0.0835** | 7.89% | 0.1852 |
| 48 px + smoothing | 0.1139 | 10.36% | 0.1831 |

**Prediction wrong**: 8 px is 27% more accurate; 48 px is only 1% steadier. Frames
(`wh_err135`): both miss the flying strands outside the mask; 48 px adds a soft haze (alpha too
high) over the dark crowd next to the hair.

## Decision: shot_rules_v4
- Analyze shot recommends 8 px on every shot. Shape change still triggers smoothing (standard)
  and a hint to try the Flying hair preset if strands are cut off.
- Evidence for 48 px is now 1 clip for (long_hair, −7%) and 1 against (windhair, +37% error);
  over all 16 keyed tests 8 px is better on 15.
- Flying hair preset kept as a manual option.

## Meaning (thesis)
- The value of a held-out test: a rule that fit 15/15 in-sample cases failed its first unseen
  case. The variable "shape change" was real but did not decide the outcome.
- Open question: what made long_hair different (mask tightness vs hair spread, hair density,
  background contrast)? Needs more positive cases (final mattes from past shows).

## Addendum: why 48 px helped only on long_hair (`logs/zone_analysis.log`, `scripts/zone.py`)
Zone = valid pixels outside the subject mask, 8–48 px away (only the wide region can put
alpha there). Mean per zone pixel:

| clip | true alpha in zone | zone error 8 px | zone error 48 px |
|---|---|---|---|
| long_hair | **0.151** | 0.134 | **0.111** |
| windhair (held-out) | 0.051 | **0.054** | 0.080 |
| short_hair | 0.010 | **0.011** | 0.029 |
| kb_102_013_man | 0.000 | **0.008** | 0.105 |
| kb_101_056_flyaway | 0.039 | 0.037 | 0.037 |
| kb_102_008_messy | 0.034 | **0.041** | 0.116 |
| kb_116_028_longback | 0.012 | **0.017** | 0.208 |
| kb_102_014_green | 0.035 | 0.034 | **0.010** |

- The wide region pays off only where much real hair lies far outside the mask (long_hair:
  3× more true alpha in the zone than any other clip). Elsewhere it mostly adds haze or leaks
  onto lookalike background (man, longback, messy).
- On windhair there is real hair in the zone (0.051), but the wide pass puts alpha in the wrong
  places (zone error 0.080 > the 0.054 of leaving it empty).
- The decisive variable is **how far the true hair spreads beyond the mask**, which the
  runtime cannot see. The texture of the extra alpha does not separate the cases either (smooth
  share 0.72–0.95 on all clips). Implication: improve mask coverage of hair (tracker, e.g.
  SAM 3.1 gained on long_hair) rather than widen the matting band.

## Correction (same day): not a held-out shot, and the masks were ideal
- `long_hair` (11-26) and `kb_101_012_windhair` come from the **same shot** (LIE_101_012,
  frames 180–203 vs 120–143), with different backgrounds and keyers. The test above is held out
  in frames and construction, **not** in shot. "First held-out test" overstated it.
- The mask differs: long_hair uses MatAnyone 2 alpha > 0.5 (a model's mask, tight on the hair);
  windhair and every kb_* benchmark use the key's own alpha > 0.5 with holes filled, i.e. an
  **ideal** mask. 8 px trusts the mask edge, so ideal masks favour 8 px. With real SAM 2.1 masks
  on long_hair, 48 px won clearly (0.104 vs 0.139).
- Oracle check (`scripts/cover_masks.py`, mask ∪ key alpha > 0.1, holes filled, 8 px): long_hair
  0.2035, windhair 0.1485, both far worse; hole filling makes the gaps between strands solid.
  A wider mask is not a fix by itself.
- **shot_rules_v4 is provisional.** The deciding test is windhair with real tracker masks
  (SAM 2.1 Tiny/Small: `Claude outputs/run_windhair_sam2_masks.command`, runs on the Mac).
  SAM 3.1 in ComfyUI could not provide them: since ComfyUI was restarted with `--gpu-only`
  (11-28, for MoGe) it returns a tiled mask on frame 2 and empty masks after, on long_hair too
  (it tracked fine on 11-28). Probable cause: MPS fp16 under `--gpu-only`; unconfirmed.

## Confirmed (same day): `--gpu-only` breaks SAM 3.1 in ComfyUI on Apple MPS
After the owner removed `--gpu-only` from the instance's startup arguments and restarted, the same
graph (`SAM3_VideoTrack` from a first-frame mask, 7 frames of long_hair 180–186) tracked normally:
IoU vs truth 0.975, 0.972, 0.973, 0.974, 0.973, 0.971, 0.967. With `--gpu-only` it returned a tiled
mask on frame 2 and empty masks after. Trade-off on the Mac: SAM 3.1 needs the option off; fast MPS
BiRefNet and MoGe-3 need it on (05_Documents/User/COMFYUI_INTEGRATION.md).
