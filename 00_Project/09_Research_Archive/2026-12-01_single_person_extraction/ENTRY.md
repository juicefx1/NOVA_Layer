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

## 5. Re-detection as SAM 2 correction keyframes (set up; prediction first)
`correct` (`METHODS=correct`): det seed; each 90-frame chunk is tracked once with SAM 2 (memory kept);
at every 24th frame of the chunk the person is detected again and matched (highest overlap among
detections with DINOv2 cos > 0.6; if none overlaps, the most similar with cos > 0.75); where the
track's IoU with its detection is < 0.85, the detection becomes a correction keyframe
(`propagate_with_corrections`) and the chunk is tracked once more. Detection/match time is logged.
**Prediction:** 0211 equal to det (≥ 0.96 IoU, no memory loss); 0140 leak outside HERO in f274–362
≤ 50 % of det's (686 px/frame); cost ≤ 2.5× det's tracking time.
**Result** (`Claude outputs/single_person_correct.log`, `single_person_compare.json`):

| | det (earlier run) | correct |
|---|---|---|
| 0211 mask IoU / worst / 8 px edge MAE | 0.960 / 0.345 / 0.0448 | 0.973 / 0.442 / 0.0439 (truth mask 0.0415) |
| 0211 corrections / tracking time | — / 411 s | **0** / 3640 s (8.9×) |
| 0140 px outside HERO (+6 px), f130–250 / 250–274 / 274–362 | 351 / 1127 / 858 | 160 / 68 / 133 |
| 0140 corrections / tracking time | — / 426 s | 1 (f291, track-vs-detection IoU 0.843) / 2672 s (6.3×) |

(Leak recomputed for all three methods with one script, 13 px ellipse dilation; verify 226 / 965 / 162. The
table above in §3 used a slightly different dilation: 289 / 965 / 686 for det.)

**Caveat — the comparison is confounded.** `propagate` *is* `propagate_with_corrections` with no
corrections (same code path), yet on 0211 correct made **no** correction and still differs from det
(mean per-frame IoU between the two tracks 0.977, 0.37 at f360). The click mask also changed between the
runs (292,778 → 332,720 px): the correct run had person snap on (`NOVA_PERSON_SELECT` unset), and SAM 2 on
MPS is not bit-reproducible; small seed differences grow at the end of 0211 (f355–360). So the 0211 gain
is run-to-run variation, and part of the 0140 gain may be too (f130–250 dropped 351 → 160 before any
correction). Prediction check: 0211 "equal to det" — yes (no correction fired); 0140 leak ≤ 50 % of det —
yes on these numbers (−84 % on f274–362) but needs a repeat of det to size the noise; cost ≤ 2.5× — **no**
(6–9×: SAM 3.1 detection through ComfyUI takes 114–137 s per check on the M1 Pro).
Next: `METHODS=memory` (the same path, never re-detects = a repeat of det) on 0140 with person snap off.
**Noise check done** (`single_person_memory.log`, person snap off): `memory` repeats det's tracking
(same seed, no re-detection). Leak px outside HERO f130–250 / 250–274 / 274–362: det 351 / 1127 / 858,
memory **223 / 859 / 677**, correct **160 / 68 / 133**. Run-to-run variation is 20–36 %; the correction
cuts the leak after f250 by **80–92 %** against either det run — far beyond the noise, so the correction
keyframe works (the f291 correction also fixes f250–274: SAM 2 uses all conditioning frames of the chunk).
Mean track IoU det–memory 0.975 (min 0.948), det–correct 0.929 (min 0.832). Before f250 (no correction yet)
correct 160 vs 223–351 is within noise. Cost stays the issue (6–9×, ~2 min per SAM 3.1 check on the M1 Pro).

## 6. Mask → editable Nuke Roto shape (owner: data Nuke can import, few points)
Goal: deliver the separation as an animated Bezier shape an artist can edit in Nuke's Roto node, not
only as pixels. Source: the `det` track of `kg_101_045_0211` (361 frames); scored against the artist
cutout (71 frames, rows < 1030).
- v1 (`scripts/mask_to_bezier.py`): many points (Douglas–Peucker 2 px → 68 points), Catmull-Rom
  tangents: IoU 0.970 vs 0.967 for the mask itself. Owner's feedback: too many points to control.
- v2 (product, `roto_shapes.py`): **a point at every corner** (turn > 40° over ±1 % of the outline),
  then one more only where a segment misses the outline by > 3 px; between points the curve comes
  from least-squares fitted handles. Points chosen on the first frame and kept (fixed count).
  - Keeping points at fixed arc-length places failed as the man grows ×3 and turns: median segment
    error 13 px (p90 28); choosing them on the largest frame was worse (29 px).
  - Each frame, corner points snap to the sharpest nearby turn and **every point slides along the
    outline** to where its two segments fit best (order kept): median 3.3 px, p90 10 px.
  - Sliding makes points travel (boil 7.6 px/frame); a stay-put cost of 0.05 px per sample moved
    halves it (4.3) at no accuracy cost.

| v2 setting (26 points) | IoU vs artist cutout | worst frame | point boil px/frame |
|---|---|---|---|
| mask it came from | 0.967 | — | — |
| slide, no stay-put, σ 1 | 0.971 | 0.813 | 7.6 |
| slide, stay-put 0.05, σ 1 (default) | **0.971** | 0.816 | **4.3** |
| slide, stay-put 0.15, σ 1 | 0.970 | 0.817 | 4.0 |
| slide, σ 2 / σ 3 | 0.968 / 0.965 | 0.795 / 0.747 | 5.5 / 4.7 |

Frames (`Claude outputs/bezier_minimal.jpg`): points sit at the neck, collar, shoulders, elbows and
hands; the jacket's long curves are single segments. Where he leaves the frame the joining points lie
off-screen along the edge. Worst frames are the exit (f330–340) where the shape changes fastest.
Open: holes (arm–body gaps) as subtracted shapes; splitting into a new shape when the fit degrades
(Roto lifetime); test the import in a real Nuke session (only a simulated API so far).

## 7. Burned-in shot info is not the subject (owner's rule)
Publish movies carry black timecode / clip-name boxes at the bottom; SAM's mask (and the artist
cutout) took the box where the man walks behind it, and the roto shape then traced the box.
`burnin.py` (numpy only): per frame, dark (≤ 30), wide, nearly rectangular regions near the top or
bottom edge holding bright text; kept when found at the same place in ≥ 2 of 24 frames spread over
the shot; applied only on frames that show it (0140's burn-in fades in at the very end). Found both
boxes on 0211 and 0140, none on 101_004, BIB 0480b, short_hair, 107_012. `clean_mask` continues the
subject straight through a box (each column copies the row above it).
Wired into the render (`alpha_clip_service`: mask cleaned before matting and the matte after it,
diagnostics `burnin`) and into `nova-roto-shapes --frames`. 0211 roto with it: IoU vs cutout 0.972
(was 0.971), max fit error 34 → 14.5 px, boil 3.9 px; the shoulder line now runs through the
timecode box to the frame edge (`Claude outputs/bezier_burnin.jpg`).

## 8. Hair: Bezier core + edge matte / key in a band (owner's question)
Comp practice for hair is a core roto plus a key for the edge. Tested on existing renders
(`scripts/core_plus_edge.py`, `Claude outputs/core_plus_edge.json`): 14 windows with a real SAM 2.1
Small track and its 8 px BiRefNet matte (BIB 0410/0410b/0480/0480b and 101_012 w000–w240 with
linear/keyed truths, 107_012 a/b/c with the artist's comp matte). Core = Bezier (roto_shapes) of the
solid matte (> 0.95); holes = background the outline encloses (arm–body gaps, ≥ 300 px), subtracted.
Means over 14 windows (relative to the matte):

| result | edge MAE | soft (hair) MAE | full MAE | missed | extra |
|---|---|---|---|---|---|
| NOVA matte | 0.0783 | 0.1352 | 0.0110 | 8 157 | 5 011 |
| Bezier of the mask (hard roto) | +35 % | +41 % | +32 % | +22 % | +14 % |
| core without holes + matte | +3.2 % | +6.2 % | +2.6 % | −2 % | +24 % |
| **core with holes + matte (max)** | **−0.1 %** | **0.0 %** | **−0.1 %** | −0.2 % | +0.6 % |
| core with holes + matte in a 16 px band | +4.6 % | +4.6 % | +4.8 % | +8 % | −4 % |
| core with holes + matte in a 48 px band | +1.0 % | +1.0 % | +1.2 % | +2 % | 0 % |
| core + automatic difference key, 16 px band (107_012, original blue screen) | 0.0719 vs matte 0.0285 (+152 %) | | | | |

Findings: (1) a hard roto alone is a third worse at the edges: hair needs the soft matte. (2) Core +
matte equals the matte (6 windows better, 3 worse, all within 1 %): the matte already carries the
core; the core's value is editability, not accuracy. (3) The core must cut its holes, or it fills the
gap between arm and body (+3 %, +24 % extra pixels). (4) Restricting the matte to a band around the
core loses flying strands beyond it (16 px: +4.6 %); no band is best. (5) An automatic difference key
on the original screen plate (median screen colour, clip-black at the screen grain) is 2.5× worse
than the matte — grain, tracking markers and a cyan screen need an artist-tuned keyer; consistent with
the 11-29 screen test. Product consequence: the Nuke package should be **roto core (with hole shapes)
+ NOVA matte, merged by max, no band clip**; a keyer node can be offered for the artist to tune, not
as an automatic source. Open: hole shapes in the roto export.

## 9. Defocused foreground passer-by (LIE_101_004, vendor roto `fg_char`) — set up, prediction first
The vendor roto's layers hold groups; `fg_char` holds a single man for long runs (one component on
1074–1110, 1131–1169, 1178–1198): a defocused head and shoulders walking past the lens, train and
crowd behind — the first defocus-edge test. Windows (`build_roto_benchmark.py`): `kr_101_004_fg_a`
1140–1163, `kr_101_004_fg_b` 1080–1103 (frames = LogC3 plate as flat 8-bit; truth = the roto, near-hard
spline drawn through the blur). Methods click vs det (`run_single_person_fg.command`), 8 px matte.
**Prediction:** det ≥ click on mask IoU on both (the click on the coat gets the coat); the 8 px matte
scores worse against the hard spline than on the screen truths because the defocus blur is wide
(edge MAE ≥ 0.06), the same for both methods once the mask covers the whole man.
**First run (2026-12-01) stopped:** both methods tracked fg_a (click 103 s, det 295 s, no restarts), then the
matting step failed — ComfyUI was not reachable (http://127.0.0.1:8188 timed out). Re-run with ComfyUI up.
**Re-run (person snap off, `single_person_fg.log`):**

| window | truth mask | click (IoU) | det (IoU, worst) |
|---|---|---|---|
| fg_a 1140–1163 | 0.0536 | 0.207 (0.80) | **0.0550** (0.974, 0.965) |
| fg_b 1080–1103 | 0.1092 | 0.294 (0.41) | **0.183** (0.827, 0.605) |

det ≥ click on both (prediction held). fg_a: det is at the truth-mask bound and the defocus edge scores
0.055, not ≥ 0.06 (prediction failed, slightly). fg_b is hard even for the truth mask (0.109: the spline
roto is drawn through a wide blur) and det's mask drifts (worst IoU 0.61; its first mask 80k px vs the
click's 113k px — the detection there is a smaller instance), so mask quality, not the matte, limits it.

## 10. Identity re-check in the product (opt-in) — set up, prediction first
`adapters/capabilities/identity_recheck_propagation.py` (`identity_recheck_v1`, `NOVA_IDENTITY_RECHECK=on`,
default off): wraps the SAM 2 tracker; tracks once, detects people every 24 frames from the master (both
directions), takes the detection with the largest overlap with the track and uses it as a correction
keyframe when 0.5 ≤ IoU < 0.85, then tracks once more (artist corrections win). Differences from the
research `correct`: one SAM 2 call over the whole range (as the app does, no 90-frame chunks) and no DINOv2
appearance check (overlap ≥ 0.5 guards against jumping to another person). Unit tests
`tests/test_identity_recheck.py`. Measured with `METHODS=app` (`run_identity_recheck_test.command`).
**Prediction:** 0140 leak f250–362 within 2× of research `correct` (68 / 133) and well below the det runs
(≥ 677); 0211 no correction (as research), mask IoU and edge MAE within run-to-run noise of det; cost ≤ the
research version (no DINOv2).
**Result (product path, `identity_recheck_0140.log` / `identity_recheck_0211.log`; 0211 matting stopped by
the owner, masks scored against the cutout inside the valid area, f265 excluded as a truth artefact):**
- 0140: **no correction fired** — track/detection IoU at the checks 0.853–0.939, just above REDO 0.85 (the
  research run, chunked, saw 0.843 at f291). Leak f130–250 / 250–274 / 274–362: app 334 / 805 / 622 = det level
  (det 351/1127/858, det repeat 223/859/677; research correct 160/68/133). Prediction failed. A leak of
  600–800 px on a ~92k px person barely moves IoU: IoU is the wrong trigger for a small leak.
- 0211: 3 corrections (f240/264/288, IoU 0.69–0.75; research made none); f336/f360 overlap 0.000 (no
  detection on the track). Mask IoU vs cutout mean det 0.954 / correct 0.966 / **app 0.970**; f≥230 0.897 /
  0.932 / **0.938**; f355 0.345 / 0.871 / **0.895** — the corrections help, no harm.
- Cost: 0140 1285 s (SAM 2 ~160 s + 9 SAM 3.1 checks ≈ 1080 s); 0211 2484 s (two full passes 285 s + 573 s).
  Matting through ComfyUI ran ≈ 24 s/frame vs 4.8–5.5 s measured with `--gpu-only` → suspect SAM 3.1 and
  BiRefNet both on CPU (ComfyUI started without `--gpu-only` because SAM 3.1 breaks with it). Not verified.
Next: a leak-direct trigger (share of track pixels outside the detection) checked offline on the saved
masks; device check of ComfyUI; re-track only around a correction instead of the whole range.

## 11. Leak-blob trigger (identity_recheck_v2), offline on saved tracks + saved detections
`scripts/save_check_detections.py` saved SAM 3.1 detections at the 24-frame checks of 0140 (9) and 0211 (15)
(`<bench>/check_people/`, `Claude outputs/check_detections.json`). ComfyUI runs on **MPS** (not CPU, my
guess was wrong); one detection takes **83–126 s**, rising with the number of people found (14–23 per frame,
≈ 5 s per person) — so the cost is per instance, not a CPU fallback.
`scripts/trigger_offline.py` (`Claude outputs/trigger_offline.txt`): for each saved track (det, memory,
correct, app) at each check, the best-overlap detection, its IoU, and the leak blob = largest connected
piece of the track outside the detection dilated 5 px (opened 2 px), as a share of the track; next to the
truth-side leak (0140: px outside HERO +6).
- 0140, all 36 track/check pairs: leak < 200 px ↔ blob share ≤ 0.0115; leak > 400 px ↔ share ≥ 0.014
  (one pair 0.0143 at 390 px). IoU at the same pairs spans 0.80–0.94 with no clean cut (0.851–0.872 at
  1000+ px leaks, 0.885–0.913 at 430–675 px).
- 0211: share ≤ 0.006 everywhere the track is good, 0.0133 at f312 of the det track (where it degrades
  late), ~1.0 at f336/360 where no detection overlaps (lost track; MIN_MATCH keeps it uncorrected).
→ `identity_recheck_v2`: correct when 0.5 ≤ IoU and (IoU < 0.85 or blob share ≥ 0.012). On the saved app
track it would fire at 0140 f202–346 (share 0.014–0.022), where v1 never fired. Caveat: the threshold is
fitted on these two shots (in-sample); the product run must confirm the leak drops.

## 12. Faster SAM 3.1 detection for the re-check (`detect_speed_probe.py`, `Claude outputs/detect_speed_probe.log`)
One frame each, matched person's mask IoU vs the current setting (full frame, refine_iterations 2, max 40):

| variant | 0140 f274 (22 people) | 0211 f240 (14 people) |
|---|---|---|
| full, refine 2 (current) | 125.7 s | 80.0 s (repeat 79.1 s) |
| **full, refine 0** | **10.4 s, IoU 0.994** | **9.5 s, IoU 0.988** |
| crop (track box + 50 %), refine 2 | 45.8 s, 0.963 | 20.3 s, 0.994 |
| crop, refine 0, max 5 | 6.9 s, 0.950 | 6.1 s, 0.987 |

(The 0140 repeat took 3.1 s: ComfyUI returned the cached result of the identical prompt — not a real timing.)
The per-instance refinement is the cost. Decision: the identity re-check uses full frame + refine 0
(8–12× faster, same person at IoU ≥ 0.988; cropping adds little and changes the mask more). Person snap and
per-person matting keep refine 2 (their masks are the selection itself; unmeasured at refine 0).

## 13. Product path v2 measured (`identity_recheck_v2_0140.log` / `_0211.log`, tracking only)
| | det | research correct | product v1 | **product v2** |
|---|---|---|---|---|
| 0140 leak px f130–250 / 250–274 / 274–362 | 351 / 1127 / 858 | 160 / 68 / 133 | 334 / 805 / 622 | **23 / 0 / 6** |
| 0140 corrections | — | 1 | 0 | 6 (f226–346, leak share 0.015–0.020; IoU 0.85–0.89) |
| 0211 mask IoU vs cutout mean / f≥230 / f355 | 0.954 / 0.897 / 0.345 | 0.966 / 0.932 / 0.871 | 0.970 / 0.938 / 0.895 | **0.983 / 0.973 / 0.886** |
| 0211 corrections | — | 0 | 3 | 3 (f240/264/288, IoU 0.69–0.75) |
| tracking time 0140 / 0211 | 426 / 411 s | 2672 / 3640 s | 1285 / 2484 s | **908 / 1072 s** |

Leak on 0140 is essentially gone (HERO still covered: inside 1.000, cover 0.993); 0211 improves further.
Prediction from §11 (v2 fires on 0140 f202+) held (it fired from f226). Caveat: the leak threshold was fitted on
these two shots; it needs a held-out shot before calling it general.
Where the time goes now: detection ≈ 10 s × checks; the **second SAM 2 pass with the corrections** is
3.7× slower per frame than the first (0140 9:50 vs 2:39; 0211 10:08 vs 4:13): SAM 2 attends to every
conditioning frame. Note the leak before the first correction also dropped (f130–250: 334 → 23), because
SAM 2 uses future conditioning frames too — re-tracking only from the first correction onward would be
faster but would lose that.

## 14. Held-out shot search (none yet) and a correction cap (set up; prediction first)
Held-out search on the SSD (2026-12-02): LIE_101_004 vendor roto layers hold several people each and their
connected components switch people from frame to frame (two benchmarks built and discarded,
`06_Test/benchmarks/_to_delete/kh_*`); GIFT_105_032 alpha movies are whole marching columns; GIFT 0140
OTHERS/PEOPLE mattes are the same shot; GIFT 0131 `sc` is a stand element. No one-person-in-a-crowd matte
besides 0211 → owner: validation postponed, v2 stays opt-in.
Cap: `max_corrections` (`NOVA_IDENTITY_RECHECK_MAX`, 0 = all, default) keeps the most severe corrections
(largest leak share, then lowest IoU). Runner `METHODS=app2,app1` on 0140.
**Prediction:** cap 2 keeps the leak f250–362 below 100 px/frame (v2 0/6, det ≥ 677) with the second pass
≤ 2× the first; cap 1 lets the leak return late in the shot (f322–362) above 200 px.

## 15. Overnight run 2026-12-02 (`run_overnight_1202.command`)
1. **0140 cap test (app2/app1/app0) did not run**: the first SAM 3.1 detection's history poll timed out
   (ComfyUI busy for > 30 s, `UNREACHABLE`), which ended the whole job. Fix: `ComfyUIClient` keeps polling
   a queued prompt through `UNREACHABLE` until its own deadline (test
   `test_history_poll_survives_a_busy_server_until_the_deadline`). Cap test still to do.
2. **0211 v2 with the 8 px matte** (`identity_recheck_v2_0211_matte.log`): 2 corrections this run (3 before:
   run-to-run variation), mask IoU 0.983 (worst 0.890), **edge MAE 0.0411** vs truth-mask bound 0.0403; det
   0.0448 (worst IoU 0.345), research correct 0.0439. Tracking 1098 s. The matte is now within 2 % of what
   the exact cutout mask gives.

## 16. Correction cap measured (`identity_recheck_cap_0140.log`, 2026-12-02 rerun after ComfyUI restart)
| 0140 | leak px f130–250 / 250–274 / 274–362 | HERO cover | tracking | 2nd SAM 2 pass |
|---|---|---|---|---|
| det | 351 / 1127 / 858 | 0.998 | 426 s | — |
| v2, all 6 corrections | 23 / 0 / 6 | 0.993 | 908 s | 9:50 |
| **v2, cap 2** (kept f250, f346) | **24 / 2 / 27** | 0.995 | **589 s** | 5:22 |
| v2, cap 1 (kept f250) | 25 / 3 / 162 | 0.997 | 482 s | 3:30 |

Predictions: cap 2 leak < 100 px and 2nd pass ≤ 2× the first (2:42) — held (27 px; 1.99×). Cap 1 lets the leak
come back late — held in direction (162 px on f274–362), but below the 200 px I predicted.
Decision: `DEFAULT_MAX_CORRECTIONS = 2` (`NOVA_IDENTITY_RECHECK_MAX`, 0 = all): same leak removal at 0.65×
the time, 1.4× det. The feature stays opt-in (thresholds fitted on two shots).
The first attempt of this run (morning) crawled at 60–150 s/frame and the ComfyUI server stopped answering;
after quitting the test and restarting ComfyUI, the same run took the normal 0.7 s/frame.
