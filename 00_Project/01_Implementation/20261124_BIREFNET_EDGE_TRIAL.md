# BiRefNet edge and temporal trial — 2026-11-24

Scope: compare the new `birefnet_onnx` matting mode with `color_affinity` on real
footage. This is an engineering trial on one shot, not artist approval.

## Setup

- Footage: `07_Build/neural_firstshot_verification_20260914/source_sample`, frames 0–32,
  640×360, one person in a white jacket against a bright sky.
- Masks: the shot's existing SAM 2 propagated masks (`.nova/masks`), unknown radius 12 px.
- Model: BiRefNet lite matting, ONNX 1024×1024 (`03_AI/08_BIREFNET_MATTING_LICENSE_RECORD.md`).
- Runtime: CPU, onnxruntime 1.32 in a 4 GB Linux VM (memory arena disabled for the trial;
  default settings peaked at 3.8 GB per process).
- Scripts and outputs: `06_Test/reports/birefnet_trial/` (`seq_matte.py`, `flicker.py`,
  `seq/`, `birefnet_vs_color_frame2.png`, `seq_compare_green.png`).

## Single-frame result (frame 2)

Color matting treated much of the white jacket and parts of the face as semi-transparent
(colour too close to the sky) and left blocky artefacts and background fragments.
BiRefNet produced a solid, clean silhouette. Hair outline is slightly rounded; the source
is low resolution, so fine-hair quality still needs a high-resolution shot.

## Temporal result (frames 0–32)

Flicker is measured without a reference: mean |Δalpha| between consecutive frames on
pixels within 15 px of the mask boundary whose source RGB changed by at most 3/255.

| Metric | color_affinity | birefnet_onnx |
|---|---:|---:|
| Mean static-edge flicker | 0.0088 | 0.0028 |
| Worst frame | 0.0455 | 0.0072 |
| Static edge pixels with |Δalpha| > 0.1 | 1.59% | 0.33% |
| Soft-alpha share in edge band | 28.0% | 9.7% |

Visually (over green), colour matting shows background bleeding into the cheek,
headband and jacket zip in every sampled frame; BiRefNet is clean and consistent.

## Timing

About 4–6 s per frame for BiRefNet lite on the VM CPU versus 0.3 s for colour matting.
Apple GPU timing is pending (`tools/benchmark_onnx_providers.py`).

## Real 1080p shots (2026-11-25)

Same decoded frames and the same SAM 2.1 tiny masks (candidate 0) as the
`05_Documents/Development/REAL_SHOT_EDGE_REVIEW_2026-11-24.md` review, compared with
the statistical colour matting from that review. Composites are in
`06_Test/reports/birefnet_trial/real_shots/`.

| Shot | Frame | Time | Statistical | BiRefNet |
|---|---:|---:|---|---|
| `LIE_103_031_0020_comp_comp_02_v001.mov` | 67 | 7.4 s | Light sky halo around the hair; background chunks and smears on both shoulders | Clean hair outline without halo; clean shoulders. Bob haircut has few fly-aways, so fine-strand quality is still untested |
| `GIFT_106_051_0040_comp_comp_comp_v002.mov` | 53 | 6.4 s | Jagged left arm with green fragments; smeared shoulder; part of the background pole kept beside the glove | Clean arm, glove and cap; pole excluded. A faint semi-transparent dark band near the burnt-in bottom letterbox |

Both inputs are composited deliveries with burn-ins, not clean plates; the GIFT band
comes from the letterbox and should be rechecked on an original plate.

## Hair test on a blue-screen plate (2026-11-25)

Plate: `04_Assets/LIE_101_012_0070_main1_v001_veloz_publish_plate_v001.mov` (1920×1080,
ProRes 10-bit, 256 frames), long wind-blown hair. Frames 128 and 192. Masks: SAM 2.1
small image predictor with a box plus include/exclude points (`hair_plate/sam_prompts.json`).
Outputs and scripts: `06_Test/reports/birefnet_trial/hair_plate/`.

| Setup | Result |
|---|---|
| Statistical matting, band 48 | Hair turned into grey translucent noise with blocky tiles; unusable |
| BiRefNet, band 12 | Solid hair mass with correct colour; stair-step cut edges; fine strands lost |
| BiRefNet, band 48 (v1) | Strands recovered, but cut along straight/rectangular lines at the band limit (square trimap dilation) and blue screen colour on strands |
| BiRefNet, band 48 + outer falloff + edge colour estimation (v2, committed) | Strands fade out naturally with no cut lines; blue cast reduced |

Remaining issues:

- Strands keep some blue spill. This is light spill on the hair itself; despill belongs in
  compositing (for example Nuke), not in the matte.
- Frame 192: BiRefNet lite gives ~0.5 alpha to blue screen visible in the gap between the
  neck and the flying hair (outside the SAM mask, so not a mask error). A larger BiRefNet
  model or an artist exclusion is needed there.
- The trimap band was built with square kernels (band 1.4x wider on diagonals). It is now
  a round band (`round_band_v2`, matting provider 1.3.0). On the hair plate the visible
  change is small: for BiRefNet the falloff already hid it (frame 192: 21,512 px changed
  by more than 8/255; frame 128: 1,584 px), and the large rectangles in statistical
  matting come from that algorithm, not from the trimap (`statistical_round_vs_square.jpg`).

Negative result: a "screen guard" that capped alpha near the measured screen colour
detected the screen correctly (on for the blue-screen plate, off for LIE_103/GIFT_106)
but on this flat, log-like plate removed 76–83% of edge alpha including hair and parts of
the face. It was not adopted (`screen_guard_proto.py`, `screen_guard_192.jpg`).

## Hair plate sequence (2026-11-25)

Frames 180–203 of the blue-screen hair plate: SAM 2.1 tiny propagated from frame 192
(CPU, 85 s, motion-aware selection, no overrides, minimum confidence 0.96), then
BiRefNet v2 with band 48 and edge colour estimation (~6–9 s/frame). Outputs:
`06_Test/reports/birefnet_trial/hair_plate/seq/`.

- Static-edge flicker measured 0.0241 (worst 0.0858 at frame 194), but the difference
  maps (`hair_seq_flicker_193_195.jpg`) show the alpha change is almost entirely real,
  wind-driven hair motion; low-contrast moving strands are misclassified as static by
  the colour-difference test. A motion-compensated (optical-flow) metric is needed to
  measure true flicker on fast hair.
- Edge colour estimation overshoots on motion-blurred strands: soft hair averaged RGB
  (65, 92, 105) in the source and (109, 82, 62) after estimation, against opaque hair
  near (79, 77, 76) — blue screen pushed to orange (`colour_fix_194.jpg`). Cause:
  alpha is underestimated on the blurred strands, so the compositing equation removes
  too much background. A guard clamping each channel between the source and the local
  opaque-foreground colour was tried and rejected: flying hair has no opaque reference
  nearby, so the orange cast stayed, while the synthetic halo test lost accuracy.
  Guidance changed: on screen plates keep source colour and despill in compositing.

## Motion-compensated flicker (2026-11-25)

`nova-temporal-stability` (optical-flow warp error) separates motion from flicker.
On the hair plate, raw edge change 0.224 dropped to 0.062 after compensation, so most
change was motion. A brightness-consistent proxy matte on the same pairs gives the
metric's floor for this footage, 0.033 (3.8% strong changes); BiRefNet measured 0.060
(15.9%) on those pairs, so BiRefNet does flicker on fast, thin hair beyond flow error.
On the slow first-shot footage BiRefNet (0.011) remains steadier than colour matting
(0.019). Temporal stabilisation is therefore worth considering for fast hair.

## Motion-compensated smoothing (2026-11-25)

`nova-temporal-smooth` (`motion_compensated_alpha_smoothing_v1`) blends flow-warped
previous/next alpha into each frame, gated by flow reliability and alpha similarity.

- First version used hard 0/1 reliability gates: visible patchwork blotches in soft
  hair regions (rejected). Soft gates plus a 4 px blur of the weight map removed them.
- Ground truth (real plate + BiRefNet matte moved by a known warp, added edge flicker):
  edge MAE 0.0233 → 0.0136 (σ 0.05) and 0.0467 → 0.0276 (σ 0.10) at strength 0.8,
  tau 0.3; with no flicker it adds 0.0007.
- Hair plate 180–203: DIS-measured flicker 0.062 → 0.040 (circular: same flow as the
  smoother); Farneback-measured 0.143 → 0.137. Farneback's floor on this footage is too
  high to confirm the gain independently.
- No ghosting on moving strands (frames 193–195 crops).
- Second bug found on the slow first shot: blurring the *whole* weight (including the
  alpha-similarity gate) leaked weight across hard 0→1 edges and moved them (up to
  0.55 alpha on 59 pixels). Fixed by blurring only the flow-reliability gate; maximum
  per-pixel change is now 0.11. After the fix: first shot Farneback flicker 0.0111 →
  0.0091 (independent, 98% reliable flow); hair DIS 0.062 → 0.041, Farneback
  0.143 → 0.137; ground truth σ 0.05: 0.0233 → 0.0137, σ 0.10: 0.0467 → 0.0288.

Status: also available in renders as an opt-in recipe field (`temporal_smoothing`
off|standard|strong, Schema 1.6, default off), applied in the clip service with a
one-frame delay. Replaying the hair-plate BiRefNet frames through the clip service
reproduces the standalone tool exactly (max difference 0); about 0.8 s per 1080p frame
on a 4-core VM CPU. Still to check in comp on more shots before recommending it.

## Multi-person shot: LIE_103 frames 60–133 (2026-11-25)

Lead actress walking with passers-by behind her; the camera tilts down at the end so a
dark-coated passer-by stands directly behind her black hair (f133). SAM 2.1 Small image
prompt at f60, SAM 2.1 Tiny propagation on CPU (motion-aware selection) in three chunks
re-anchored at f75 and f106 (a test-harness limit, not product behaviour), BiRefNet lite
with Edge region 48 px and Edge colour on. Files: `06_Test/reports/birefnet_trial/crowd_LIE_103/`.

- Tracking stayed on the lead for all 74 frames (min confidence 0.81 at the fast tilt;
  motion overrides at f105 and f133). Mask area changes only with the tilt (max 15%/frame).
  The f133 mask covers just her head and does not reach the dark coat behind it.
- f60–62: SAM split the mask at the dark bag strap; BiRefNet filled the strap back in.
- Alpha outside the SAM mask (>10 px) is negligible except during the fast tilt
  (f129 ~850 px-equivalent, f131 ~550) and f131 has ~875 px of holes inside: motion blur.
- Flicker 60–133: Farneback 0.0615 → 0.0593 (Standard) → 0.0569 (Strong); DIS (optimistic)
  0.0257 → 0.0215 → 0.0173. Worst pairs at the tilt (f131–133).
- Visual review (`crowd_review.jpg`): f60/f115 clean. At the fast tilt (f129/f131) the
  motion-blurred hair top is soft *inside* the SAM mask (BiRefNet alpha 0.09 → 0.89 over
  the top 50 px, source luma between the dark coat and the hair core, i.e. plausible
  blur), but clamping definite foreground to 1 left a visible arc (jump up to 0.106).

### Inner falloff (birefnet_crop_matting_v3, provider 1.4.0)

Definite-foreground alpha now eases to 1 over a quarter of the edge band (12 px at 48)
instead of being clamped: the model's transparency is scaled by `1 - depth/falloff`, so
alpha is continuous at the band edge and never below the model's value. Boundary jumps
on f129/f131 drop from max 0.106/0.094 to 0.020 and the arc disappears
(`crowd_LIE_103/inner_falloff_check.jpg`). On the hair plate the same change removes the
hard white shards (definite-foreground pockets forced to 1 inside semi-transparent hair)
seen since the first sequence trial (`hair_plate/inner_falloff_hair_check.jpg`); f192 is
unchanged, f193/f194 change 1850/1012 px, all inside definite foreground.

### Dark teal tint at the blurred hair top (f129)

Estimated edge foreground there is near black (sRGB ~15,16,17) while the blurred pixels
are brown (48,45,35) and the opaque hair nearby is (42,36,27). The local background is
the bright ground between passers-by (~99,88,63): with BiRefNet's alpha of ~0.5 the
compositing equation forces a near-black foreground; with the true hair colour it implies
alpha ~0.9. So the root cause is alpha underestimation in heavy motion blur, which
foreground estimation amplifies (same mechanism as the orange strands on the blue plate).
ViTMatte (tiled) on the same masks fills the blurred top but makes every edge about twice
as soft, including clean frames (f115), and tints its own blurred side: not a fix.
Edge colour off (source RGB) composites naturally on f129/f131
(`crowd_LIE_103/edge_colour_on_off.jpg`); guidance added: turn Edge colour off for shots
with heavy motion blur. A colour-side guard was already tried and rejected; the next
lever is alpha accuracy (BiRefNet HR weights).

## BiRefNet HR (Swin-L) vs lite (2026-11-25)

HR weights (`BiRefNet-matting-epoch_100.pth`) run through the same NOVA path (crop, outer
and inner falloff, Edge colour on, Edge region 48) via a torch session wrapper, then
exported to ONNX (parity max 8.3e-5). `06_Test/reports/birefnet_trial/lite_vs_hr.jpg`.

| Frame | Soft px lite → HR | Notes |
|---|---|---|
| LIE_103 f115 (clean) | 21,977 → 20,319 | nearly identical |
| LIE_103 f129 (fast tilt) | 40,862 → 26,621 | HR: solid blurred hair top, no haze or teal patch |
| LIE_103 f131 | 36,544 → 26,349 | same |
| Hair plate f192 | 233,482 → 278,802 | HR: strands near-opaque, blue gaps transparent |
| Hair plate f194 | 306,708 → 292,707 | lite grey mush with blue; HR separates strands/gaps |

HR resolves the alpha under-estimation behind the motion-blur colour artefacts. Cost:
~30–38 s/frame on 2 CPU cores (≈5× lite), ~6 GB peak with basic ORT graph optimisation
(full optimisation exceeded 7 GB). NOVA now prefers the HR file when installed.
Pending: Mac timing/CoreML parity for HR.

### HR vs lite on sequences (same code, Edge region 48, Edge colour on)

Rendered in the cloud workspace from the original .mov files with the stored SAM masks
(lite via ONNX ~21 s/frame, HR via torch ~30 s/frame on 2 cores).

| Clip | Model | Farneback flicker | DIS flicker | Raw change |
|---|---|---:|---:|---:|
| Hair plate 180–203 | lite | 0.1395 | 0.0564 | 0.221 |
| Hair plate 180–203 | HR | **0.1006** | **0.0482** | 0.171 |
| LIE_103 110–133 | lite | 0.1250 | 0.0321 | 0.255 |
| LIE_103 110–133 | HR | 0.1448 | 0.0309 | 0.272 |

Hair: HR is steadier on both flows (Farneback -28%). LIE_103: identical up to f126;
during the fast tilt (f127–133) HR scores worse on Farneback, but the frames show the
opposite (`crowd_LIE_103/crowd_tilt_lite_hr.jpg`): lite's haze and teal patch come and
go frame to frame while HR keeps a stable head outline. When flow fails (fast camera
motion, reliable flow ~40–60%), a sharper matte produces larger warp errors, so the
metric penalises sharpness there; treat tilt/whip sections visually.

## Staircase edges and strand detail (2026-11-25)

- Staircase: with HR, model alpha often extends well past the edge band; the outer
  falloff then multiplied it by a weight built from the octagonal chamfer distance, whose
  contours are 0°/45° polygons, leaving straight vertical/diagonal steps (hair f198).
  `chamfer_distance` now computes exact Euclidean distance (two separable passes capped
  at the limit; matches brute force to 5e-7; 0.29 s for two 1080p calls). Trimap
  `round_band_v3`, provider 1.5.0. The steps disappear (`hair_plate/stairs_fix.jpg`).
  The SAM mask's own pixel stairs do not reach the final alpha (checked at 4x zoom).
- Edge colour with HR on the blue plate: blue excess in soft pixels ON +1..+4, OFF
  +13..+17, simple despill −12..−16 (over-pulls). Guidance changed: HR → Edge colour on.
- Strand detail: BiRefNet_HR-matting (trained at 2048, GitHub release
  `BiRefNet_HR-matting-epoch_135.pth`, sha256 93842d02…) run at 1280 (fp32; 1536 and
  2048 exceed 7 GB, bf16 gives non-finite output) separates gaps slightly more
  confidently than the 1024 Swin-L model (`hair_plate/strands_compare.jpg`), ~37 s/frame.
  This plate is motion-blurred and grainy, so individual strands are mostly not resolved
  in the source; no model can recover strands the plate does not show. A sharp-hair
  plate is needed to judge strand-level separation; the 2K model at 2048 is a candidate
  for the RTX 3090 (24 GB) once Windows tuning starts.

## GIFT_106 frames 30–59 with HR (2026-11-25)

Baseball player (cap, glove, jersey) beside a composited graphic card; SAM 2.1 Small
prompt at f30, Tiny propagation (one motion override at f46, min confidence 0.96), HR
matting in the cloud workspace. Edges are clean (cap brim, face, glove lacing; a few
lacing tips outside the SAM mask are clipped). Flicker over the whole frame was 0.0625
(Farneback, 94% reliable flow), dominated by alpha leaking into the burned-in bottom
letterbox bar (up to 254, ~9k px); with the bars cropped the shot measures 0.018.
Fix: `letterbox_bars` detects dark bars from the frame edges (median <= 20 and >= 60%
of pixels <= 40, tolerating slate text; skipped above 25% of the frame or when the mask
enters them) and the matting engine labels them definite background and zeroes alpha
there (provider 1.6.0). GIFT 32/46: bar alpha 254 → 0; inside the picture the smaller
BiRefNet crop shifts soft-pixel alpha by ~5/255 on average. Detected bars: GIFT 57/60
rows, LIE_103 103/103, LIE_101 plate none.

## Decision

No temporal stabilisation is needed for BiRefNet on this shot. Next checks:
a high-resolution hair shot, a multi-person shot, and Mac CoreML timing before
considering BiRefNet as the recommended default matting mode.
