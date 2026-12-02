# 2026-12-01 — New BIB screen shots as keyed ground truth (5 shots, 2 usable)

## Research question / hypothesis
The owner copied five new BIB shots (camera originals, no artist matte) to the SSD. Can they become
ground truth for the shot DB / learning (keyed alpha over a CG background, as `kbb_051_*`)?
Prediction before keying: the clean, static blue/green ones key well; shots with heavy screen spill,
defocused foreground people or mostly set behind the actors do not.

## Conditions
- Data: `Matte_data/BIB_107_030_0030` (blue, 53 f), `BIB_107_024_0050` (blue, 16 f), `BIB_108_013_0075`
  (green, 186 f), `BIB_108_025_0140` (green, 37 f), `BIB_108_015_0140` (green + set, retime v002 48 f, with
  vendor `remove_v04` and comp precomps). All ARRI ALEXA 35, ACES2065-1 (AP0) linear EXR 5592×1920,
  shutter 180°, Hawk anamorphic 65/110 mm. None has an alpha channel (BG_precomp / denoise have A only as comp
  helpers).
- Software: VM, `scripts/build_bib_benchmark_v2.py` (v1 from `2026-11-30_exr_linear_truth` + screen and plate
  folder as arguments, parts with fixed crop/exposure via `KBB_X0`/`KBB_SCALE`/`KBB_PART`), keyer
  `02_Source/tools/build_keyed_benchmark.py` (unchanged).
- Regression: v2 on `BIB_101_051_0410` 1001 gives a keyer and mask identical (max diff 0) to the existing
  `kbb_051_0410` (frames differ only by the CG background frame).

## Method
1. Survey: key 3–4 frames per shot (start/middle/end) with the screen colour, review plate | key | valid
   (red = not screen-backed, not scored) | comp (`figures/survey_*.jpg`). Metrics: key noise on pure
   background (std of the raw key, earlier kbb ≈ 0.018), soft pixels, screen-backed share.
2. Build 24-frame benchmarks for the usable shots (two parts of 12, same crop and exposure).

## Results (survey)
| shot | screen | key noise bg | screen-backed | verdict |
|---|---|---|---|---|
| 107_030 (woman, long wavy dark hair, static) | blue | 0.018–0.020 | 0.58 | **usable** |
| 108_025 (man, short hair, turns slightly) | green | 0.015–0.016 | 0.76–0.80 | **usable** |
| 107_024 (close-up, white hoodie, hand with motion blur) | blue | 0.064–0.098 | 0.21–0.32 | no: white hoodie and skin key as transparent (blue spill), hand/blur breaks the subject |
| 108_013 (man, messy short hair, defocused person in front) | green | 0.025–0.073 | 0.25–0.37 | no: dim green, spill on face keys holes; the defocused foreground head merges with the subject |
| 108_015 (two people fighting, flying long hair) | green (top only) | 0.021–0.081 | 0.17–0.40 | no: mostly set behind them (pillars, AC units) → key = set; the hair over set has no truth |

Benchmarks built (`06_Test/benchmarks`): `kbb_107_030` (1001–1024, CG frames 1100–1123, mean key noise
0.0183, 43.8k soft px/frame) and `kbb_108_025` (1001–1024, CG 1140–1163, noise 0.0159, 38.8k soft px). Zooms
at the part boundary (1012/1013): `figures/zoom_*.jpg`.

## Interpretation and limits
- New coverage: the first **green-screen** BIB truth (108_025) and a second long-hair woman on blue (107_030,
  static like `kbb_051_0410`, different hair: wavy, lighter ends). Neither has fast hair motion — the case
  where 48 px won (`kbb_051_0480b`) gets no new example.
- Known key defects: 107_030 has a few small holes inside the opaque hair (alpha < 1, interior, outside the
  edge band); 108_025 keeps green spill on the ear in the comp (opaque pixels are despilled only along the
  screen axis) and the pink tracking markers stay in the comp (they are not screen-backed → not scored).
- 107_024 / 108_013 / 108_015 might give truth with more work (a spill-aware foreground signal, a manual
  garbage matte for the foreground head, or the vendor remove pass of 108_015 as a silhouette difference),
  not now.

## Rescue attempt: foreground-signal key (`KBB_FGSIG=1`)
The keyer's `foreground_signal` solve (alpha against the local opaque foreground's own screen signal) on
107_024 f1001/1016 and 108_013 f1060: background key noise 0.074/0.060/0.024 (was 0.098/0.064/0.025) and
**more** soft pixels (186k/266k/85k vs 130k/211k/67k) — the white hoodie under blue light is still read as
partly screen. Not a rescue; the shots stay out.

A VM run of BiRefNet HR-2K is not possible (3 GB RAM, the model needs ~6 GB), so the 48 px ideal-mask
matte runs on the Mac (`scripts/ideal_mask_matte.py`, test 4 of the command below).

## Next (Mac, owner)
`Claude outputs/run_bib_new_test.command` (start ComfyUI first): click vs person detection, SAM 2.1 Small
tracking + BiRefNet HR-2K 8 px matte vs the key alpha on both benchmarks
(`single_person_compare.py` now accepts `kbb_*`). Prediction: det = click on both (one clear person, plain
screen background → SAM click already gets the whole person); 8 px edge MAE on 108_025 below 107_030
(short hair vs long wavy hair), both within the kbb range 0.05–0.08.

## Results (Mac M1 Pro, 2026-12-01; `Claude outputs/bib_new_test.log`, `bib_new_48.log`)
8 px matte = BiRefNet HR-2K through the ComfyUI fast runtime; edge MAE in a ±24 px band around the key
mask, screen-backed pixels only, rows 45–1030. "truth" = the key mask itself (upper bound).

| benchmark | truth mask 8 px | truth mask 48 px | click 8 px (mask IoU*) | det 8 px (mask IoU*) |
|---|---|---|---|---|
| kbb_107_030 long wavy hair | **0.0568** | 0.0753 | 0.223 (0.52) | 0.0729 (0.85) |
| kbb_108_025 short hair | **0.0349** | 0.0403 | 0.375 (0.23) | 0.0466 (0.89) |

\*IoU inside the screen-backed region only, which is mostly the edge zone; over the full frame det/truth
IoU ≈ 0.97 on both (`figures/masks_*.jpg`).
- **The click fails on a lone person on a plain screen**: SAM 2 takes the face only on 108_025 (half the
  person) and leaves out the lower right of the hair on 107_030 — the jacket-only failure of 0211 again.
  Person detection takes the whole person on both; its remaining gap to the truth mask (+0.012–0.016) is a
  1–2 px boundary offset. Prediction "det = click" **failed** (click much worse); "108_025 below 107_030" held.
- 8 vs 48 px on the ideal mask: 8 px better on both (+33 % / +15 % for 48 px); frame-to-frame error
  (change of matte vs change of truth) 0.0127 vs 0.0146 and 0.0345 vs 0.0352 — 48 px not steadier here.
  Consistent with rule v6 (always 8 px). Neither shot has the fast flying hair where 48 px wins.
- Red specks in the mask figures are key-truth holes (hair interior, the ear's green spill), not det errors.
- Shot DB: not added yet — the DB rows need SAM-mask 8 and 48 px renders; here 48 px exists only on the
  ideal mask.

## Reproduce
```
S=00_Project/09_Research_Archive/2026-12-01_bib_new_screen_truth/scripts/build_bib_benchmark_v2.py
KBB_PART=1 python $S BIB_107_030_0030 06_Test/benchmarks/kbb_107_030 1001 12 1100 - blue
KBB_PART=2 KBB_X0=574 KBB_SCALE=<part1 exposure_scale> python $S BIB_107_030_0030 06_Test/benchmarks/kbb_107_030 1013 12 1112 - blue
KBB_PART=1 python $S BIB_108_025_0140 06_Test/benchmarks/kbb_108_025 1001 12 1140 - green
KBB_PART=2 KBB_X0=1622 KBB_SCALE=<part1> python $S BIB_108_025_0140 06_Test/benchmarks/kbb_108_025 1013 12 1152 - green
```
(then merge `benchmark_part1/2.json` into `benchmark.json`).

## Related
`2026-11-30_exr_linear_truth` §12 (BIB_101_051, v1 builder), `2026-12-01_shot_db` (where these go next),
`2026-12-01_single_person_extraction` (test runner).

## Tracked-mask 48 px (`bib_new_det48.log`, 2026-12-02)
Same metric, person-detection track as the mask:

| | det 8 px | det 48 px | (ideal mask 8 / 48) |
|---|---|---|---|
| kbb_107_030 long wavy hair, static | **0.0729** | 0.0768 | 0.0568 / 0.0753 |
| kbb_108_025 short hair | 0.0466 | **0.0396 (−15 %)** | 0.0349 / 0.0403 |

On 108_025 the ranking flips between ideal and tracked masks: the tracked mask is 1–2 px off, and the
48 px band absorbs that offset. Same pattern as 2026-11-29 (mask source decides 8 vs 48). Rule v6 (always
8 px) loses here; this is a shot-DB row for "short hair, plain screen, tracked mask 1–2 px off".
