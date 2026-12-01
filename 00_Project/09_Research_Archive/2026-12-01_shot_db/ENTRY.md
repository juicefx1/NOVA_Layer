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
