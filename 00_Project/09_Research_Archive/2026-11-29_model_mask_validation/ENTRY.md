# 2026-11-29 — Edge region with realistic (model) masks: v4 withdrawn, shape-change rule restored (v5)

## Question
shot_rules_v4 ("always 8 px") rested on keyed benchmarks whose subject masks are the key itself
(alpha > 0.5, holes filled): ideal masks, which favour the narrow 8 px region because 8 px trusts the
mask edge. With real SAM masks long_hair had favoured 48 px (0.104 vs 0.139). SAM 2.1 needs the Mac and
SAM 3.1 in ComfyUI is broken (2026-11-29_heldout_windhair). Is there a realistic mask source available
from the cloud, and does the decision flip?

## Masks (`scripts/model_masks.py`, `logs/model_mask_quality.log`)
General BiRefNet segmentation weights (`birefnet.safetensors`, ComfyUI, 1024) on the full composite
frame, alpha > 0.5, components overlapping the subject, holes filled (as SAM masks are). 12 frames per
clip. Quality vs truth > 0.5: IoU 0.952–0.982 with the edge off by 1.6–2.4 px (in or out) on five clips,
comparable to SAM 2.1 Tiny (0.981 / 0.947). On messy, longback and green the model also took other
people or set pieces (IoU 0.57–0.68), which a tracker seeded on the subject would not: excluded.

## Method
NOVA ComfyUI parity path (HR-2K 1280, 16-bit, NOVA bilinear), presets `default` (8 px) and
`flying_hair` (48 px), these masks; scored against the key alpha, band from the benchmark masks,
valid edges for kb_* clips, rows 45:1030. Scripts: `cap_model.sh`, `replay_model.sh`, `score_model.sh`.

## Result (`logs/model_mask_score.log`; edge MAE / gross / dtSSD)
| clip | shape change | 8 px | 48 px | better |
|---|---|---|---|---|
| long_hair 181–192 | 0.059 | 0.1324 / 14.1% / 0.278 | **0.1009 / 5.8% / 0.192** | 48 (−24%) |
| windhair 120–131 | 0.040 | 0.1414 / 16.0% / 0.235 | **0.1306 / 12.7% / 0.189** | 48 (−8%) |
| short_hair 101–112 | 0.009 | 0.0530 / 5.0% / 0.105 | **0.0507 / 4.9% / 0.102** | 48 (−4%) |
| kb man 60–71 | 0.003 | **0.0742 / 8.4%** / 0.113 | 0.1064 / 11.3% / 0.095 | 8 (−30%) |
| kb flyaway 20–31 | 0.005 | **0.0392 / 2.4%** / 0.065 | 0.0453 / 2.7% / 0.064 | 8 (−14%) |

- With realistic masks the windhair result **reverses** (ideal masks: 8 px 0.0836 vs 48 px 0.1142).
- Policies (mean MAE over the five clips): shape-change rule (v3/v5) **0.0796**, best per clip 0.0791,
  always 8 px (v4) 0.0880, always 48 px 0.0868. The rule picks the better region on 4 of 5; its miss
  (short_hair) costs 4%.

## Decision
`shot_rules_v5` = v3's rule again: shape change ≥ 0.035 → 48 px + standard smoothing + bilinear;
otherwise 8 px. Reasons in the app cite this entry.

## Meaning (thesis)
- Benchmarks must use masks like the ones the product will see. An ideal mask from the ground truth
  flipped a setting decision (windhair) and led to a wrong rule change (v4) for one revision.
- Caveats: one model as the mask source (not SAM), 12 frames per clip, long_hair and windhair are the
  same shot, short-hair evidence is mixed (48 px won short_hair by 4% here; with SAM 2.1 masks 8 px had
  won it 0.0326 vs 0.0404). SAM 2.1 masks on windhair (`run_windhair_sam2_masks.command`) remain a check.

## Check with real SAM 2.1 masks on windhair (same day, Mac)
Tracking (`scripts/run_windhair_sam2_masks.command`, MPS, master = frame 120): IoU vs truth Tiny 0.957
(1.56 s/frame), Small 0.960 (0.84 s/frame). Frames 121–143 (master excluded), NOVA parity path:

| masks | 8 px MAE / gross / dtSSD | 48 px MAE / gross / dtSSD |
|---|---|---|
| ideal (key) | **0.0836** / 7.9% / 0.186 | 0.1142 / 10.4% / 0.184 |
| model (BiRefNet general), f120–131 | 0.1414 / 16.0% / 0.235 | **0.1306 / 12.7% / 0.189** |
| SAM 2.1 Tiny | **0.1106** / 12.3% / 0.228 | 0.1122 / **9.9% / 0.185** |
| SAM 2.1 Small | **0.1073** / 11.6% / 0.227 | 0.1126 / **9.9% / 0.183** |

With real tracker masks windhair sits between the two: 48 px is 1.4–4.7% worse in mean edge error
but has fewer gross errors (−2 points) and ~20% less flicker. v5 recommends 48 px here; the cost in
MAE is small and it buys steadiness. Keep v5; the Analyze-shot reason should mention the trade-off.
SAM 2.1 Small tracked better and faster than Tiny on this clip (0.960 vs 0.957, 0.84 vs 1.56 s/frame;
8 px MAE 0.1073 vs 0.1106).
