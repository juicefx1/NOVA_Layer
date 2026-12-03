# 2026-12-01 — Shot DB v0: fingerprints + outcomes, leave-one-shot-out

Owner's direction: NOVA's core should be data — what worked on which kind of shot — applied to
similar shots, with the error range shrinking automatically. v0 tests whether the windows we already
have support that.

## Data (`scripts/build_shot_db.py` → `shot_db_v0.json`)
25 benchmark windows from 11 shots (LIE_101_012 ×9, LIE_107_012 ×4, BIB 0410 ×2, BIB 0480 ×2,
LIE_101_004 ×2, five single-window shots) that have a truth, the real SAM 2.1 Small track and its 8
and 48 px BiRefNet mattes. Per window, a truth-free fingerprint (area, outline complexity, shape
change, speed, soft-edge width of the 8 px matte, background busyness, edge contrast, noise, 8/48
disagreement, 48 px spread beyond the mask) and the outcome (edge and soft MAE of 8 and 48 px).

## Evaluation (`scripts/evaluate_shot_db.py`, `evaluation_all.json`, `evaluation_no_crowd.json`)
Leave-one-shot-out (all windows of the held-out shot removed from the reference set).

| expected 8 px edge MAE | Spearman | prediction MAE |
|---|---|---|
| mean of the other shots | — | 0.0330 |
| k-NN (k = 3) | 0.06 | 0.0301 |
| ridge | 0.49 (0.68 without the crowd plate) | 0.0265 |

| 8 / 48 px choice | mean edge MAE |
|---|---|
| always 8 px (rule v6) | 0.0844 |
| k-NN on the neighbours' (48 − 8) | 0.0848 |
| rule v5 (shape change ≥ 0.035 → 48) | 0.1038 |
| oracle | 0.0829 |

Single truth-free signals across windows (Spearman, in-sample, same-shot windows are correlated):
the 8 px matte's soft-edge width ranks the error best (0.53; 0.77 without the crowd plate), then
shape change and speed (0.6); 48 px spread and 8/48 disagreement rank how much 48 px loses
(0.67–0.75).

## Verdict
Nearest-neighbour recommendation does not beat "always 8 px" (only 3 of 25 windows prefer 48 px:
the room is 1.8 %), and k-NN cannot yet predict a new shot's error (11 shots, 9 windows from one).
A ridge model ranks difficulty moderately and single signals (soft-edge width, motion) already order
shots by difficulty → usable now as a **difficulty / confidence indicator**, not yet as a recommender.
The bottleneck is the number of distinct shots with truth: the planned truth harvester (artist
cutouts, comp mattes, vendor roto from past jobs, as with GIFT 0211) is the next step for the DB;
each new window is one `build_shot_db.py` call. Records keep the method description so new methods
(person snap, roto core, per-shot learning) become new outcome columns.

## Feather: a global softness correction does not help (`scripts/feather_study.py`, `feather_study.json`)
Owner's goal includes "the right feather" on plates without a matte. Is the 8 px matte's edge
systematically too hard or too soft? 23 windows (the crowd plate's hard spline roto left out).
Edge transition width (0.1 < α < 0.9 per edge length): the matte is narrower than the truth on BIB,
107_012 (comp matte), field and longback (too hard), wider on flyaway, messy, green (too soft).
Feather variants applied within 24 px of the matte edge (Gaussian blur σ 0.5–3 px, or gain 1.25–2):

| choice | mean edge MAE |
|---|---|
| matte as rendered | 0.0788 |
| best variant per window (oracle, needs truth) | 0.0781 (−0.9 %) |
| variant from the true width ratio (needs truth) | 0.0788 |
| variant predicted from the fingerprint, leave-one-shot-out (`evaluate_feather.py`) | 0.0790 (r = −0.48) |

A uniform feather change buys at most 0.9 % even with the truth: the error is local (alpha wrong
inside hair, mis-selected regions), not a global softness bias — consistent with 11-29 ("the AI
matte misses opacity, not position") and with per-shot learning's 30–40 %. Feather must be learned
per pixel (features + a few truth/keyframe pixels), not set per shot.

## Truth harvester (`02_Source/tools/harvest_truth.py`)
The DB needs more shots with truth; past jobs hold them (artist cutouts, precomp alpha, vendor roto,
matte movies). The tool turns plate + matte (PNG folders or movies) into a benchmark folder with the
checks done by hand for GIFT 0211: timeline fitted by measurement (retimes such as k → 2.5 k, whole-
frame offsets; RGBA cutouts by grade-fitted luma residual, alpha-only mattes by alpha-edge/gradient
overlap), only exact plate frames kept, burn-in boxes excluded from scoring (and ignored by the
straight-cut check, since cutouts often contain them), frames cut by a straight line dropped, loose
garbage mattes (≥ 25 % soft) flagged identity-only; every check recorded in benchmark.json.
Tests (`tests/test_harvest_truth.py`): a 2.5× retimed RGBA cutout (only the even k kept), a grey
matte with a 7-frame offset, straight-cut detection. Simulated GIFT 0211 run (plate frames 0–100,
cutouts rebuilt on the 2.5× timeline): timeline 2.5 k + 0, both burn-in boxes, 20 / 20 exact frames.
Next: run it on past jobs (needs the SSD), then SAM track + 8/48 px renders for each new window
(Mac) and `build_shot_db.py`.

## Per-pixel alpha (feather) correction: across shots vs within a shot
Toward the owner's goal (learn from mattes, then separate with the right feather on plates without a
matte). `scripts/pixel_feather_features.py`: 66 000 edge-band pixels per window (within 24 px of the
8 px matte's edge, chosen without the truth), 20 truth-free features (8/48 px alpha, signed distance,
local alpha mean/std, Lab, texture, gradient, colour-unmix alpha from nearby fg/bg colours and their
separation, shot soft-edge width and speed); target truth − matte. `scripts/pixel_feather_loso.py`:
gradient boosting; leave-one-shot-out, and an in-shot reference (train on the window's first frame,
test on its other frames). MAE on the sampled band pixels:

| training data | matte | corrected (full) | corrected (half step) | windows better |
|---|---|---|---|---|
| all other shots (23 windows, mixed truth types) | 0.0847 | 0.1049 (+24 %) | 0.0919 (+8 %) | 3 / 23 |
| other keyed-truth shots only (14 windows) | 0.0962 | 0.1015 (+5 %) | **0.0951 (−1.2 %)** | 6 / 14 |
| other BIB linear-key windows only (2 shots, 4 windows) | 0.0845 | 0.0822 (−3 %) | **0.0792 (−6 %)** | 3 / 4 |
| **same window, one truth frame** | 0.0849 | **0.0630 (−26 %)** | | 22 / 23 |

(`pixel_feather_all.json`, `pixel_feather_keyed_only.json`, `pixel_feather_bib_only.json`.)

Findings: (1) learning across shots fails when truth types are mixed — keys, linear keys and artist
comp mattes draw the edge differently (the artist's comp matte is softer and wider), so the model
learns conflicting edges; within one truth type it starts to transfer (−1 % to −6 %). (2) One truth
frame of the shot itself cuts the band error by a quarter on 22 of 23 windows (as on 11-29). So:
(a) the DB must store the truth type and train per type (or normalise conventions), and needs many
more shots per type; (b) the strongest lever today is in-shot learning from one corrected frame —
in practice the artist's one fixed frame (person snap + roto edit + matte) can teach the whole shot.

## Product: `nova-shot-learn` — one corrected frame teaches the shot (same day)
`02_Source/src/nova_layer/shot_learning.py` (extra `[learn]`: scikit-learn): the artist fixes one or a
few frames precisely (Nuke or anywhere) and saves the alpha; NOVA learns this shot's edge correction
(gradient boosting, the in-shot recipe above without the 48 px features since the product renders one
matte) and corrects the edge band (24 px) of every other frame; pixels away from the edge and the
reference frames themselves are kept. Scored like every benchmark (full truth band ±24 px, valid,
rows 45:1030), first truth frame as the reference, 23 windows (`/tmp/evsl.py` run, product module):

| | edge MAE | better / worse |
|---|---|---|
| 8 px matte | 0.0792 | |
| learned from one frame | **0.0662 (−16 %)** | 18 / 5 (worst +3 %) |

Largest gains where the truth has a house style the matte lacks: 107_012 artist comp matte
0.028 → 0.010 (−64 %), short_hair −47 %, long_hair −36 %, BIB −21 to −39 %. Small losses on fast
flying-hair windows of 101_012 and flyaway (the reference frame's hair shape differs). Frame-to-frame
change in the band stays between the matte's and the truth's (no added flicker: kp_a 0.0208 vs
matte 0.0197 / truth 0.0205; long_hair 0.102 vs 0.090 / 0.113). Visual (`Claude outputs/
shot_learning_check.jpg`): strands appear in long hair; the leg gap takes the artist's half-opaque
fill — the model adopts the reference's convention. Limits: strands beyond 24 px are not added; give
a reference every ~15–20 frames on long shots.
Real run (same day) on GIFT_101_045_0211 (original log MOV, plate frames 0–180; the artist's
`0211_minyong` cutouts): first run fitted a wrong line (1·k + 58) because cutouts beyond the plate
range matched the last plate frames → timeline now fitted RANSAC-style (every pair of matches
proposes a simple-ratio line, the one most matches agree with wins). Second run: 2.5·k + 0 from
4 of 8 matches (the rest lie beyond frame 180), 37 / 37 exact frames, both burn-in boxes, the cut
cutout (k 106 = plate 265) caught on the first run — the 37 truth frames are pixel-identical to the
hand-built `kg_101_045_0211`. The first run's stale files were moved to `_to_delete/`; the tool now
refuses to write into a folder that already holds a truth unless `--overwrite` (which clears it).

## Update 2026-12-02: two new BIB windows (27 windows, 13 shots)
`kbb_107_030` (blue, long wavy hair, static) and `kbb_108_025` (green, short hair) added with their
person-detection SAM 2.1 Small track (`det_masks`, `det_m8`, `det_m48`; `build_shot_db.py` now falls back
to these when `model_s8` is absent). Outcomes: 107_030 edge 8/48 = 0.0729/0.0768, 108_025 0.0466/**0.0396**
(48 px better: the tracked mask is 1–2 px off; on the ideal mask 8 px wins 0.0349/0.0403).
LOSO re-run (`evaluate_shot_db.py`): always 8 px 0.0825, k-NN choice 0.0832, rule v5 0.1005, oracle 0.0809
(headroom 2 %); 48 px better on 4 of 27 (0410, 0480b, long_hair, 108_025) and k-NN picked none of the
new one. Error prediction: ridge ρ 0.57 (0.49 before), k-NN 0.19. Conclusion unchanged: no setting
recommendation beats always-8 yet; more windows help the error-rank model a little.

## Update 2026-12-02 (evening): two TAM windows per shot (31 windows, 15 shots)
`kr_tam_231_1900_a/b` (real ALEXA 35 plate, actress medium close-up, long dark hair, DEX hard roto) and
`kr_tam_231_2100_hair_a/b` (defocused foreground head, hair edge only; see `2026-12-02_tam_artist_mask_truth`).
Outcomes edge 8/48: 1900 0.0335/0.0337, 0.0356/0.0350; 2100 hair 0.077/**0.434**, 0.120/0.423 (48 px carves
an alpha-0 ring inside a heavily defocused dark head). LOSO: always 8 px 0.0805, k-NN 0.0815, rule v5 0.0962,
oracle 0.0790 (headroom 1.9 %); ridge error-rank ρ 0.666 (0.57 with 27 windows). Conclusion unchanged:
no recommendation beats always-8; the error-rank model keeps improving with windows.

## Update 2026-12-03: 34 windows, 17 shots
Added `kr_tam_224_0900` (motion-blur torso roto; edge 8/48 0.214/0.196, truth ceiling 0.096, low-trust truth) and the
two keyed AI green-screen windows `ka_107_012_0010_a/b` (ai_video_key; det 8 px 0.016/0.019, 48 px 0.059/0.056).
LOSO: always 8 px 0.0807, k-NN 0.0825, rule v5 0.0945, oracle 0.0789; ridge error-rank ρ 0.693. Unchanged conclusion.

## Update 2026-12-04: fingerprint `blur_soft` (plate edge blur width / matte soft width)
Added to `build_shot_db.py` (`--rebuild` recomputes); 0.8–3.7 on 32 windows, 17.8 on kr_tam_231_2100_hair_b and
9.4 on kr_101_004_sc_b — the two windows where the 8 px matte came out hard on a blurred edge, and the only two
where an alpha-side soft extension helps (−45 % / −27 %, see the TAM entry §6–7). LOSO ridge error-rank ρ
0.693 → **0.736** (MAE 0.0221 → 0.0207); setting choice unchanged (always-8 0.0807).
