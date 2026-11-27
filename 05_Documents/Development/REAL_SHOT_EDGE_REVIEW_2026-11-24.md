# Real shot alpha edge review — 2026-11-24

The two user-supplied MOVs in `04_Assets` were tested in order. Each run used one decoded frame, a prompted local SAM2.1 tiny mask, then identical masks through the previous color affinity and new statistical color matting backends. The output is a review artifact, not an approved production matte.

| Shot | Frame | Selected SAM2 score | Previous soft-pixel fraction | Statistical soft-pixel fraction | Visual observation |
| --- | ---: | ---: | ---: | ---: | --- |
| `LIE_103_031_0020_comp_comp_02_v001.mov` | 67 | 0.9526 | 0.025798 | 0.024444 | Central woman isolated. New alpha has a smoother hair silhouette and less noisy shoulder halo. Thin necklace/jacket details and lower crop still need manual review. |
| `GIFT_106_051_0040_comp_comp_comp_v002.mov` | 53 | 0.9447 | 0.024213 | 0.014685 | Baseball player isolated, cyan graphic excluded. New alpha reduces broad gray fringe, but the arm, glove, clothing and lower silhouette retain jagged/fragmented pixels. |

Review outputs are in `real_shot_LIE_103_031_0020_frame67/` and `real_shot_GIFT_106_051_0040_frame53/`. Each folder contains the source frame, SAM2 candidates, both RGBA and grayscale alpha images, two contrasting background composites, `comparison.jpg`, and machine-readable `report.json`.

These are already composited shots with overlays/burn-ins rather than clean original plates. No approved ground-truth alpha or depth map was supplied, so the SAM2 confidence and soft-pixel fraction are diagnostics, **not accuracy scores**. This test covers one frame per shot; temporal consistency, motion blur, difficult occlusion and final shot readiness remain unverified. The GIFT lower and side edges need targeted correction before production use.

## LIE depth guidance follow-up

The same frame 67 and the same saved SAM2 mask were run through statistical matting twice: RGB alone and RGB plus a locally inferred Depth Anything V2 Small map (`03_AI/models/depth/depth_anything_v2_vits_dynamic.onnx`). See `real_shot_LIE_103_031_0020_frame67/depth_preview.png`, `depth_comparison.jpg`, the two `*_alpha.png` files and `depth_comparison_report.json`.

The depth preview visibly separates the main person from the distant background. The guided alpha still looks nearly identical to RGB-only: soft-pixel fraction 0.024444 vs 0.024441, mean absolute alpha difference 0.0219 on an 8-bit 0–255 scale over the whole frame, and 2,940 pixels differ by at least 5. This is expected from the current implementation: depth only adjusts neighbor smoothing weights inside the trimap. It does not change the SAM2 silhouette or the trimap's certain foreground/background regions. Therefore this run does **not** show a material improvement in the noisy shoulder edge. A depth-assisted mask proposal or trimap refinement would be a separate implementation and needs a verified reference matte to assess quality.

## 2026-11-25 depth prior experiment

After the trimap geometry changed in commit `566742f`, the current RGB-only baseline was rerun. Its soft-pixel fraction is 0.021003, so it must not be directly compared with the previous day's 0.024444 baseline. On this same current revision, RGB + depth guidance has 0.021009 soft-pixel fraction, again essentially unchanged.

An **offline experiment**, not a production feature, additionally projects the predicted depth between local definite foreground and background depth samples within the 8-pixel unknown band and blends that estimate with the current alpha at at most 50% strength. It changed 41,133 pixels from the current RGB baseline, with whole-frame mean absolute 8-bit alpha change 0.407. See `depth_prior_experiment_alpha.png` and `depth_prior_experiment_green.png` in the LIE trial folder. The green composite visually smooths some shoulder fragments, but possible loss of fine hair/fabric structure and edge color contamination remain. There is no reference matte; this is insufficient to declare a quality improvement or enable it by default. The original SAM2 mask and certain trimap regions are still fixed, so depth cannot repair a grossly misplaced outline in this experiment.
