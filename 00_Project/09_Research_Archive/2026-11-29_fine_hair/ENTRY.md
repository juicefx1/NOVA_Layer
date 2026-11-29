# 2026-11-29 — Fine flyaway hair: what recovers it, and a per-shot learned matte

## Question (owner)
What is the best way to add fine flyaway hair? Can a stack of transforms of the plate (colour
spaces, channels, line/orientation filters, the AI passes, depth...) be made to recognise only the
fine hair?

## Fine-hair metric (`scripts/fine_hair_score.py`)
Zone 2–48 px outside the benchmark subject mask (rows 45:1030, valid mask): recall = recovered
strand alpha mass / truth mass, false = added alpha mass / truth mass, plus MAE and strand F1.

## 1. Existing options (ideal masks, `logs/connected_fringe_*.log` first rows)
| | short recall / false | long recall / false |
|---|---|---|
| 8 px (HR-2K) | 0.51 / 0.11 | 0.36 / 0.09 |
| 48 px (HR-2K) | 0.52 / 0.52 | **0.82** / 0.45 |
| HR 1024 | 0.58 / 0.70 | 0.75 / 0.41 |
| general BiRefNet | 0.48 / 0.26 | 0.43 / 0.43 |
| MatAnyone 2 (research) | 0.45 / 0.02 | 0.11 / 0.01 |
The wide region is what reaches strands; its cost is false alpha. In short_hair 87% of that false
mass is opaque (alpha > 0.6): neighbouring heads in the crowd plate.

## 2. Connected-fringe veto (`scripts/connected_fringe.py`) — small effect
Keep outside alpha only if connected (alpha > tau) to the mask. long_hair tau 0.2: false 0.45 →
0.26 but recall 0.82 → 0.66, MAE 0.1146 → 0.1091. short_hair: no change (the false blobs touch
the head). Not pursued.

## 3. Learned matte from a feature stack (`scripts/fh_features.py`, `fh_learn.py`, `fh_score.py`)
22 per-pixel features in the edge zone (8 px inside to 48 px outside the run's own mask): the two
passes (8/48 px) and derived maps, signed distance, Lab, local std, high-pass, Hessian line
responses at sigma 1 and 2, structure-tensor coherence, gradient, local background/foreground
colour estimates and a projected colour alpha. Gradient-boosted trees (scikit-learn HGB).
Runs: the 7 model-mask / SAM 2.1 runs of the core+fringe study. Edge MAE = ±24 px band.
Training uses only valid truth (rows 45:1030 and the valid mask; the keyed truth also contains set
pieces and slate text — a first run without this filter was badly wrong) and samples chosen from
the inputs only (a first run that sampled by truth > 0.02 biased the alpha upward).

**a) Across shots (leave one shot out; long_hair+windhair are one shot) — fails.**
Direct alpha 0.1125 mean, pass selector 0.0991, vs 8 px 0.0958 / rule v5 0.0903
(`logs/cross_shot_*.log`). With four shots there is nothing to learn the 48 px cases from once
LIE_101_012 is held out.

**b) Within a shot (truth on the first frames, predict later frames) — large gain.**
| run | 8 px | 48 px | rule v5 | oracle (needs truth) | learned, 1/3 frames | learned, **1 frame** |
|---|---|---|---|---|---|---|
| long | 0.1627 | **0.1223** | 0.1223 | 0.0988 | | 0.1326 |
| windhair (model) | 0.1645 | **0.1446** | 0.1446 | 0.1171 | | 0.1507 |
| short | 0.0383 | 0.0357 | 0.0383 | 0.0318 | | **0.0223** |
| man | 0.0693 | 0.0969 | 0.0693 | 0.0657 | | **0.0440** |
| flyaway | 0.0385 | 0.0429 | 0.0385 | 0.0323 | | **0.0294** |
| windhair SAM Tiny | 0.1024 | 0.1039 | 0.1039 | 0.0760 | | 0.1023 |
| windhair SAM Small | 0.1026 | 0.1035 | 0.1035 | 0.0754 | | **0.0909** |
| mean | 0.0969 | 0.0928 | 0.0886 | 0.0710 | 0.0715* | **0.0817** |
(1-frame column: trained on the run's first frame only, scored on the last half of the run.
*1/3-frames column scored on the other 2/3 frames, `logs/within_shot_third.log`: 0.0715 vs 8 px
0.0973 / v5 0.0883.) Fine-hair zone, 1 frame: recall 0.66 / false 1.51 vs 8 px 0.42 / 1.99 and
48 px 0.56 / 4.53 — more strands and less false alpha than either pass.
- Beats the per-pixel oracle on short, man, flyaway (it can produce alpha neither pass has).
- Loses to 48 px on fast flying hair (long, windhair model masks): the hair one frame shows is not
  the hair half a second later.
- Ablation (1 frame, `logs/within_shot_one_frame_ablation.log`): passes only 0.0967 (no gain);
  without colour context 0.0807 (not needed); without texture 0.0841; image features only (no AI
  passes) 0.0841. The image features carry the gain; texture adds some; the AI passes add a little.

## Caveats
- The truth is a colour key composited over another plate with the matting equation; any
  per-shot learner of colour is helped by that exact model. Backgrounds here are mostly static.
- A per-shot model needs one good matte frame. In production that is the artist's corrected frame
  (key or paint on a keyframe, as with Nuke CopyCat) — a workflow change, not a free default.
- Seven runs from five shots; no temporal-stability check of the learned mattes yet.

## Decision / next
Not shipped. The most promising route found so far for fine hair: **per-shot learning from one
corrected frame** (CopyCat-style), with the AI passes and image features as input. Next: flicker
check; stricter tests (training frame far from test frames, moving backgrounds); temporal and
depth features for fast flying hair; a small CNN vs trees; what a "corrected frame" costs the
artist in the NOVA UI.

## Addendum (same day): flicker, transfer, and how far one frame reaches
**Flicker** (Farneback, last-half frames, `logs/flicker_one_frame.log`, warp error):
| run | 8 px | 48 px | learned 1 frame |
|---|---|---|---|
| long | 0.2566 | **0.0850** | 0.1479 |
| windhair (model) | 0.1831 | **0.1044** | 0.1084 |
| short | 0.0828 | 0.0579 | **0.0492** |
| man | 0.1430 | 0.1502 | **0.0884** |
| flyaway | 0.0287 | 0.0317 | **0.0266** |
| windhair SAM Tiny | 0.1422 | **0.0977** | 0.1056 |
| windhair SAM Small | 0.1394 | 0.1004 | **0.0993** |
Steadier than 8 px on all seven; versus 48 px it follows the accuracy pattern (better where it is
more accurate). The learned matte does not add flicker.

**Transfer to another segment of the same shot fails** (`logs/transfer_across_segments.log`):
one long_hair frame (181) predicting windhair 120–131 (~50 frames away, other hair pose):
0.2138 vs 8 px 0.1432 / 48 px 0.1323; windhair 120 → long_hair: 0.1448 vs 48 px 0.1062.

**Error vs distance from the training frame** (windhair, trained on f121 only,
`logs/error_vs_gap_windhair.log`, edge MAE per frame):
- SAM 2.1 Small masks: learned is best at 20 of 22 gaps up to 17 frames (gaps 1–3: 0.055–0.072 vs
  8 px 0.073–0.088 and 48 px 0.102–0.116), and loses at gaps 18–21 to 48 px.
- SAM 2.1 Tiny masks: clearly best only for gaps 1–5 (0.056–0.119 vs 0.078–0.133), about equal after.
→ One corrected frame carries about 5–15 frames on this fast-hair shot: a keyframe workflow
(a corrected frame every ~10 frames, the model re-learned or blended between keys), not one frame
per shot.

## Addendum 2: keyframe workflow simulation (`scripts/fh_keyframes.py`)
A corrected frame (here: the truth) every K frames; in-between frames filled by `blend` (per-key
models mixed by distance) or `pooled` (one model trained on all keys). Only non-key frames scored.
| run | 8 px | 48 px | rule v5 | oracle | keys every 5, blend | keys every 5, **pooled** |
|---|---|---|---|---|---|---|
| long | 0.1293 | 0.0962 | 0.0962 | 0.0713 | 0.0872 | **0.0866** |
| windhair (model) | 0.1473 | 0.1351 | 0.1351 | 0.1099 | 0.1220 | **0.1196** |
| short | 0.0538 | 0.0532 | 0.0538 | 0.0377 | 0.0359 | **0.0336** |
| man | 0.0771 | 0.1074 | 0.0771 | 0.0717 | 0.0377 | **0.0341** |
| flyaway | 0.0391 | 0.0454 | 0.0391 | 0.0329 | **0.0201** | 0.0202 |
| windhair SAM Tiny | 0.1120 | 0.1128 | 0.1128 | 0.0774 | 0.0793 | **0.0750** |
| windhair SAM Small | 0.1099 | 0.1134 | 0.1134 | 0.0765 | 0.0789 | **0.0757** |
| mean | 0.0955 | 0.0948 | 0.0896 | 0.0682 | 0.0658 | **0.0635** |
Fine-hair zone (pooled): recall 0.72 / false 1.60 (8 px 0.43 / 2.38, 48 px 0.57 / 5.33).
Keys every 10 (windhair 23 frames): pooled 0.0796 / 0.0795 (Tiny/Small) vs 8 px 0.1137 / 0.1104,
48 px 0.1135 / 0.1140.
- Pooled beats rule v5 by 29% and even the per-pixel oracle on average, now also on fast long hair
  (0.0866 vs 48 px 0.0962).
- **Popping at keys** (`logs/keyframes_flicker_windhair_s2s.log`): sequences with the key frames
  pasted in flicker more (every 10: 0.1437, worst 0.308 at the frame after a key; every 5: 0.1720)
  than 48 px (0.0977). The key frame and its predicted neighbour differ in character. Needed:
  predict the key frames too (use the model's output, not the pasted key) or ease between them.

## Addendum 3: automatic sample-frame labels (no artist) — first two candidates fail
Owner: an artist keying sample frames is uncertain and slow; find a way to label them automatically.
- **Closed-form matting teacher** (`scripts/teacher_matting.py`, pymatting MIT; trimap from the two
  passes: both > 0.97 = fg, both < 0.02 and > 4 px outside the mask = bg): on the key frames edge
  MAE 0.1065 vs 8 px 0.0963 / 48 px 0.0968 (`logs/teacher_closed_form_keyframes.log`). The local
  colour-line model fails over the busy crowd background. ~1–4 s/frame. Rejected as a teacher.
- **Self-training on agreement** (`scripts/fh_selftrain.py`): labels only where the passes agree
  (|a8 − a48| ≤ 0.05), sample frames every 5, model predicts all frames. All features 0.0958
  (= 8 px), image features only 0.1015 (`logs/self_training_k5.log`). The labels omit exactly the
  pixels that matter, so nothing is learned about them.
→ The gain of the keyframe workflow comes from real information about the disputed pixels. An
automatic teacher must add information the two passes do not have: higher-resolution or
multi-scale/flip inference on the sample frames, zoomed hair tiles, other models (research models
only as opt-in), or evidence from neighbouring frames. Next: a teacher bank on the Mac, scored on
the key frames first.

## Addendum 4: teacher bank on the Mac, and how little labelling is enough
Key frames as in addendum 2 (25 frames). ComfyUI HR-2K normfold, flying_hair (48 px) crops,
replayed through NOVA (`scripts/teach_replay.py`; the 1280 replay reproduced model_f48 exactly).
CPU inference (ComfyUI without --gpu-only): 1280 ~20 s, 2048 ~175 s per crop.
| automatic teacher (key frames) | edge MAE | vs |
|---|---|---|
| closed-form matting (addendum 3) | 0.1065 | 8 px 0.0963 / 48 px 0.0968 |
| temporal median of 48 px, ±2 frames (DIS) | 0.1014 | 48 px 0.0968 |
| temporal median of 8 px, ±2 frames | 0.0970 | 8 px 0.0963 |
| flip-averaged 1280 (48 px) | 0.0984 | 48 px 0.0968 |
| 2048 (48 px), one key per run | 0.0953 | 48 px 0.0975 on the same frames |
2048 helps short hair a lot (0.0492 vs 0.0674 at 1280; long 0.0835 vs 0.0886) and hurts man,
flyaway, windhair (model masks). No automatic teacher is close to a real corrected frame.

Simulated minimal labelling (keys every 5, labelled pixels per key frame, pooled model,
`logs/sparse_labels_*.log`):
| labels per key frame | edge MAE |
|---|---|
| none: rule v5 / 8 px | 0.0896 / 0.0955 |
| "hair / not hair" marks (binary 0/1), 200 / 2000 | 0.0931 / 0.0861 |
| marks + the AI's own soft value on hair, 200 / 2000 | 0.0859 / 0.0833 |
| exact alpha at 200 / 2000 pixels | 0.0751 / 0.0673 |
| full corrected frame | 0.0635 |
→ What the passes get wrong is mostly **how transparent** the hair is, not **where** it is: saying
where hair is (classification) buys 4–7%, giving the true transparency at only 200 pixels buys 16%.
Next: automatic density (opacity) estimates for strands — resolution (2048 helped short hair),
physical strand-width/coverage models, or opt-in research models — rather than better detection.

## Addendum 5: keyframes without popping (`scripts/fh_nopop.py`)
Owner: slow is fine, it must not pop. Keys every 5 frames, one pooled model, three ways to build the
full sequence:
- `paste`: key frames pasted in, model in between (addendum 2)
- `pall`: the model predicts every frame, keys included (nothing pasted)
- `ease`: `pall` + each key's correction (key − prediction) carried to the neighbouring frames with
  chained DIS flow and faded linearly to zero at the next key; equals the key at the key
| | 8 px | 48 px | paste | pall | **ease** |
|---|---|---|---|---|---|
| flicker, mean of 7 runs (all frames) | 0.1487 | 0.0989 | 0.1671 | 0.0935 | **0.0872** |
| edge MAE, non-key frames | 0.0955 | 0.0948 | 0.0635 | 0.0636 | **0.0548** |
| edge MAE, all frames | 0.0958 | 0.0954 | 0.0482 | 0.0618 | **0.0415** |
| fine hair recall / false, non-key | 0.43 / 2.38 | 0.57 / 5.33 | 0.72 / 1.60 | 0.72 / 1.61 | **0.78 / 1.49** |
(`logs/nopop_*.log`; rule v5 non-key 0.0896.)
- `ease` removes the popping (flicker 12% below 48 px, the steadiest pass) and is the most
  accurate: −14% vs `pall`, −39% vs rule v5 on frames that were not corrected.
- Worst pair flicker drops from 0.29–0.40 (paste) to 0.12–0.22 (ease).
- Exception: flyaway — ease 0.0526 vs pall 0.0249 flicker while more accurate (0.0182 vs 0.0203);
  the chained flow is less reliable on its thin strands. `pall` is the safe fallback.
- Cost: one DIS flow per frame pair per key direction (here ~2 s/frame on 4 CPU cores).

## Addendum 6: strand-local colour alpha as teacher — fails (`scripts/teacher_strand.py`)
Background sampled 3 px to both sides of the pixel along the normal of the local orientation (the
side least like hair), hair colour from opaque hair nearby (sigma 15), alpha by projection; used on
1–2% of the frame (edge zone, contrast > 0.1). Key frames: 0.1158 vs 48 px 0.0968
(`logs/teacher_strand_local_background.log`). On the replaced pixels (`logs/teacher_strand_diag.log`)
MAE 0.20–0.25 vs 48 px 0.11–0.19, and alpha biased low (e.g. long 0.29 vs truth 0.35). Strand
colour varies (highlights, shade) and one pixel's colour cannot fix alpha, hair colour and background
at once. Rejected.

## Addendum 7: zoomed tiles and AI-upscaled tiles as teachers — both fail
Each key-frame crop cut into 2×2 overlapping tiles (~56% of each side) and inferred at 1280 (about
1.6–2× zoom), stitched with linear feathering (`scripts/tile_stitch.py`); `_band` keeps the tiles
only in the soft band near the subject. Plain zoom = ComfyUI's own resize; AI upscale = Real-ESRGAN
x2plus (`RealESRGAN_x2plus.pth`, sha256 49fafd45…; repo BSD-3-Clause, the weights' licence is not
stated) before matting, mask brought back to tile size (area). CPU: ~22 s per plain tile, ~23–55 s
per upscaled tile. Key frames (`logs/teacher_zoomed_tiles.log`, `logs/teacher_ai_upscale_tiles.log`):
| teacher | edge MAE | fine hair recall / false |
|---|---|---|
| 8 px / 48 px (1280, whole crop) | 0.0963 / 0.0968 | 0.43 / 1.47 · 0.57 / 5.12 |
| zoomed tiles (all / band) | 0.1045 / 0.1045 | 0.49 / 4.72 |
| AI-upscaled tiles (all / band) | 0.1254 / 0.1226 | 0.51 / 5.07 |
| HR-2K 2048, whole crop (addendum 4) | 0.0953 vs 0.0975 | — |
- Tiles lose the whole-subject context: fewer strands (recall 0.57 → 0.49), worse everywhere except
  a hair's breadth on short hair (0.0426 vs 0.0441).
- The AI upscaler is worse still (+30% vs 48 px; short hair false alpha 0.54 → 1.28): the
  sharpened, partly invented detail is matted as hair. Rejected for matting.
- Only whole-crop higher resolution (2048) helped, and only on short hair.

## Addendum 8: tile follow-up — visual check, head-centred zoom, 8 px tiles
Owner asked whether the tile test was fully validated. It ran end to end, but with one setting.
- **Visual check** (`06_Test/reports/fine_hair_tiles_review.jpg`, `..._seams.jpg`): the tiles do
  resolve finer strand texture (long hair, flyaway) but make strands too opaque or shift them; the
  keyed truth itself is speckled with grain in hair, which penalises sharper detail somewhat. No
  visible feather seams; one faint band at a tile border (long) and one block near the glasses arm
  (short) where a tile disagreed.
- **Head-centred zoom** (one tile, 60% of each side, centred on the head's soft band, 48 px crop,
  `scripts/head_stitch.py`): 0.1001 vs 2×2 tiles 0.1045 and 48 px 0.0968; strand recall back to
  0.58. Better than 48 px on short (0.0423 vs 0.0441) and man (0.1006 vs 0.1033), worse on wind
  hair (`logs/teacher_head_zoom.log`). Keeping the whole head in view matters.
- **2×2 tiles on the 8 px crops**: 0.1015 vs 8 px 0.0963 (the 8 px whole-crop replay reproduced
  model_d8 exactly); better on short (0.0474 vs 0.0514) and man (0.0627 vs 0.0655), worse on
  flyaway and wind hair (`logs/teacher_tiles_8px.log`).
- Consistent but weak pattern across 2048, tiles and head zoom: looking closer helps short,
  static hair and hurts long flying hair. Not strong or consistent enough (flyaway, static, gets
  worse) for a rule yet.
- Fixed a replay bug found here: variant names like `s1280_8` were mapped to the `s1280` folder.

## New keyed benchmark from 04_Assets (data for a general, automatic refiner)
Owner's goal is full automation (no artist frame), so the per-shot learner has to become a general
model trained on many shots. `LIE_107_012_0030` (back view, bob hair woman + man, blue, camera pan)
→ `kb_107_012_back`, frames 12–35, edge valid 78%: hair edges clean; a grey band along the man's
suit outline is likely spill (truth error); tracking markers are keyed as objects outside the band.
`LIE_101_004_0020` (crowd under blue sky) → `kb_101_004_crowd`, valid 86% but **unusable**: blue haze
punches holes through the crowd. Review image `06_Test/reports/new_benchmarks_review.jpg`.

## Addendum 9 (2026-11-30): toward a general, automatic refiner — more shots, same failure
Owner: the goal is full automation (an artist frame already costs most of the work), so the
per-shot learner must become a model trained beforehand on many shots.
- **Tracker-like masks v2** (`scripts/model_masks_v2.py`): general BiRefNet segmentation limited to
  40 px around the subject. v1 kept whole components, so background-plate people touching the subject
  were swallowed (the reason messy/longback/green were excluded). Edge distance to the truth edge on
  the scored boundary, median / p90: back 1.1 / 61.7 px, messy 2.6 / 38.6, longback 8.3 / 51.9,
  green 1.0 / 40.4. `kb_107_012_back` (crowd background) was replaced by `kb_107_012_field`
  (TEST_0020 background) — both background plates contain people.
- **Eight shot groups** (old four + back, messy, longback, green), leave one shot out
  (`logs/cross_shot_8groups.log`), mean edge MAE over 11 runs:
  8 px 0.1310, 48 px 0.1194, oracle 0.0972, learned alpha 0.1481, learned pass selector 0.1300.
  Still no gain across shots; the selector stays close to 8 px.
- **The new shots disagree with rule v5.** By ideal-mask shape change (0.002–0.009) they are static,
  so v5 picks 8 px, but 48 px is better on back (−24%), messy (−29%) and longback (−9%) — hair or
  soft edges reaching far past the mask, not motion. A truth-free signal tried here, extra 48 px
  alpha outside the mask per perimeter px (`logs/outer_extra_signal.log`), does not separate them
  either (man 4.05 favours 8 px, back 5.33 / messy 7.46 favour 48 px, long 3.04 favours 48 px).
- **Shape change measured on tracker-like masks is unstable**: man 0.114, back 0.101, longback 0.110
  vs 0.002–0.009 on ideal masks (mask jitter). If SAM masks jitter like this, rule v5 will call
  static shots "deforming". To check with real SAM 2.1 masks.
- Caution: all methods score 0.17–0.30 on back and longback — truth problems likely (spill on the
  suit outline, soft focus); these runs need a visual truth review before they are trusted.
Conclusion so far: the features carry the information (per-shot learning works), but with eight
shots — two of them doubtful — a general model does not transfer. Clean, varied data (the owner's
original screen plates) is the bottleneck.

**Correction (same night, after a visual review, `06_Test/reports/new_shots_truth_review.jpg`):**
the "static shots favour 48 px" finding above is mostly an artefact of the v2 tracker-like masks.
On back and messy, a person in the background plate stands right next to the subject (white hood;
dark jacket), inside the 40 px window, so the mask swallows it; the 8 px pass trusts the mask and
makes it opaque, the 48 px pass lets the model reject it. The truth is clean on back; longback is a
genuinely hard soft-focus edge where both passes are wrong along the whole band. So these runs say
"when the mask is wrong, 48 px is safer", not "rule v5 fails on static hair". The jittery shape
change on tracker-like masks probably has the same cause (background people entering and leaving
the mask). Real SAM 2.1 masks are needed to judge both: `Claude outputs/run_sam2_shape_check.command`
(SAM 2.1 Small on nine clips; shape change on ideal / tracker-like / SAM masks).

## Addendum 10: rule v5's shape-change signal on real SAM 2.1 masks (`logs/sam2_shape_check.log`)
SAM 2.1 Small (MPS, 0.8–1.05 s/frame) tracked from the first frame's benchmark mask on nine clips.
| clip | ideal | tracker-like (v1/v2) | **SAM 2.1 Small** | rule v5 on SAM |
|---|---|---|---|---|
| man | 0.003 | 0.114 | 0.004 | 8 px |
| flyaway | 0.005 | 0.004 | 0.006 | 8 px |
| short_hair | 0.005 | 0.020 | 0.005 | 8 px |
| long_hair | 0.052 | 0.067 | 0.050 | 48 px |
| windhair | 0.048 | 0.045 | **0.036** | 48 px (just above 0.035) |
| back (field) | 0.009 | 0.101 | **0.037** | **48 px (just above; pose is static, camera pans)** |
| messy | 0.007 | 0.017 | 0.006 | 8 px |
| longback | 0.002 | 0.110 | 0.008 | 8 px |
| green | 0.009 | 0.013 | 0.010 | 8 px |
- SAM masks are as steady as the ideal masks on 7 of 9 clips: the jitter seen earlier was the
  segmentation proxy, not a property of a tracker. Rule v5 decides the same on SAM as on ideal masks
  for 8 of 9 clips.
- Margin is thin: windhair (0.036) and back (0.037) sit right at the 0.035 threshold; on back the
  pose is static but SAM's mask (IoU vs truth 0.70 — it also follows parts the key leaves out)
  changes with the camera pan, so v5 would choose 48 px there. Which region is better on back with
  SAM masks is not measured yet.
- SAM 2.1 Small mask quality vs truth: 0.96–0.99 IoU on the hair clips (man 0.993, flyaway 0.976,
  short 0.978, long 0.962, windhair 0.960, green 0.950, messy 0.919, longback 0.910).
Decision: keep rule v5; note the borderline zone (0.03–0.04) as uncertain for a later
"hold the previous choice" or two-signal rule. No product change tonight.
