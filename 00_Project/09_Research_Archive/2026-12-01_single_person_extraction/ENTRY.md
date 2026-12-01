# 2026-12-01 — One person, no matte: person detection + re-detection vs click tracking

Owner's direction (2026-12-01): splitting overlapping crowds into people matters little; use person
recognition to pull **one** person out of a plate with no matte (no screen, busy background) accurately
and fast. Tests on harder GIFT shots (not sky backgrounds).

## 1. Benchmarks (built from the owner's SSD, `/Volumes/Extreme SSD`)
- `kg_101_045_0211` (`scripts/build_gift_0211_benchmark.py`): the man (민용) from behind walking toward a
  stadium — dark hair against dark stands and fences, an ochre jacket against the dirt and grass,
  players behind him, he grows and leaves the frame. Plate = original log ProRes (frames 0–360, 8-bit
  PNG). Truth = the artist's RGBA cutout (`0211_minyong`, near-hard spline edges). The cutout sits on a
  2.5× timeline (cutout k = plate 2.5 k; grade-fitted luma residual 0.8–3.0 at 2.5 k vs 2.0–4.5 at its
  neighbours, every 4th k), so the 72 even k are the truth frames (plate 0, 5, …, 355). Rows ≥ 1030
  (burn-in TC, which the cutout also contains) are excluded. Overlay check: `Claude outputs/kg0211_truth_check.jpg`.
- `kg_101_045_0140_hero` (`scripts/build_gift_0140_hero.py`): wide shot, the man in the yellow jacket
  among staff and players (≈120 px tall); players walk in front from ≈ f240. The comp's HERO matte is a
  loose blurred garbage matte (≈40 % soft pixels, arm gaps filled) → **identity only** (does a track
  stay on him), not accuracy.
- GIFT_108_041_0022 (close-up, defocused background) has no truth: visual only, later.

## 2. Methods (`scripts/single_person_compare.py`, Mac, `run_single_person.command`)
Same click for all (truth / HERO-core centroid on the first frame). `click` = SAM 2.1 image mask from
the click, tracked with SAM 2.1 Small (the app today). `det` = SAM 3.1 person detection, the instance
under the click, tracked the same. `verify` = det + every 24 frames: detect again, match the person
(IoU with the track, DINOv2-base appearance vs the first frame, Lab colour histogram); restart tracking
from the matched detection if the track drifted from it (IoU < 0.85) or was lost. Tracking in 90-frame
chunks. 0211: 8 px BiRefNet HR-2K (ComfyUI fast) on the 72 truth frames, plus the truth mask as an
upper bound. Scores: mask IoU, edge MAE (±24 px of the truth), full-frame MAE, missed / extra px.

**Prediction (before the run):** on 0211 `det` ≥ `click` on mask IoU (a person-shaped first mask instead
of a click blob), and `verify` keeps IoU higher in the second half (growing subject, exit); on 0140 the
click track jumps to a neighbour or a passing player at least once, `verify` stays on him.

## 3. Results (Mac M1 Pro, 2026-12-01; log `Claude outputs/single_person.log`, `single_person_compare.json`)
Truth check after the run: cutout f265 is cut by a vertical line at x = 201 (the only such frame) →
excluded; 71 truth frames.

**kg_101_045_0211** (8 px matte vs the artist cutout, rows 45:1030):

| first mask | mask IoU (mean / median / frames < 0.9) | edge MAE | full-frame MAE | missed px | extra px | tracking |
|---|---|---|---|---|---|---|
| truth mask (ceiling) | 1 | 0.0403 | 0.0023 | 491 | 1 715 | — |
| click (SAM 2.1, the app) | 0.820 / 0.841 / 63 | 0.1859 | 0.0337 | 60 014 | 2 697 | 380 s |
| **det (SAM 3.1 person)** | **0.967 / 0.985 / 3** | **0.0422** | **0.0024** | **666** | **1 879** | 411 s |
| verify (re-detect every 24 f) | 0.960 / 0.976 / 6 | 0.0497 | 0.0039 | 1 083 | 4 571 | 2 660 s |

The click on the jacket gives SAM 2 the jacket: the head is missing from the first frame and the error
is tracked through the shot. The detected person (head to hands) is tracked almost unchanged; its
matte is within 0.002 of the truth-mask ceiling. Only the last frames, where he leaves the frame, fall
(f355 IoU 0.35). `verify` is slightly worse here: restarting the tracker every 24 frames drops SAM 2's
memory (drift at f300–310), its one restart (f312) did not help, and it is 6.5× slower (detection +
DINOv2 per keyframe; ComfyUI and the in-process SAM 2 share the 16 GB).

**kg_101_045_0140_hero** (identity, loose HERO matte):

| first mask | track inside HERO (+6 px) | HERO core covered | frames off target | px outside HERO, f130–250 / 250–274 / 274–362 |
|---|---|---|---|---|
| click | 1.000 | 0.499 | 119 / 233 | 0 / 0 / 4 |
| det | 0.984 | 0.998 | 0 | 289 / 965 / 686 |
| verify | 0.993 | 0.994 | 0 | 185 / 860 / 125 |

No track jumped to another person (prediction wrong): the click track again held only the jacket
(legs and head missing on 119 frames). det holds the whole man but from ≈ f250 leaks onto the person
standing right behind him (frames `Claude outputs/kg0140_det_vs_verify.jpg`); the IoU between the
track and its own fresh detection falls 0.94 → 0.82 over f154–274. verify restarts at f274 and cuts
the leak by 82 % (686 → 125 px/frame), visibly cleaner at f300, but it creeps back by f330.

**Verdict.** The first mask decides most of the quality: snapping the click to the detected person is a
large, clear win on both shots (0211 edge MAE −77 %, at the truth-mask ceiling; 0140 the whole person
instead of half). Periodic re-detection is not worth its cost as built (restarts lose tracker memory);
its useful signal is the falling IoU between the track and a fresh detection, which marks a leak
onto a neighbour. Next: feed the matched detection to SAM 2 as a *correction keyframe*
(`propagate_with_corrections`, memory kept) only when that IoU drops.

## 4. Product (same day): person snap
`adapters/capabilities/person_snap_segmentation.py` wraps the SAM 2 click (`NOVA_PERSON_SELECT`:
auto (default: on when SAM 3.1 detection in ComfyUI is ready at start-up), on (error if not ready),
off). A click whose points are all positive (no region) and fall on one detected person, with SAM 2's
own mask ≥ 80 % inside that person, selects the whole person; negative points, regions and clicks off
any person stay SAM 2. Provenance records `person_snap_result` (person / no_person_under_click /
click_mask_outside_person / no_person_detected / refinement_uses_sam2). Tests:
`tests/test_person_snap_segmentation.py`; the test suite runs with `NOVA_PERSON_SELECT=off`.
