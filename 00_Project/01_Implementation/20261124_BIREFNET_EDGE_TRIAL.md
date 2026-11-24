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

## Decision

No temporal stabilisation is needed for BiRefNet on this shot. Next checks:
a high-resolution hair shot, a multi-person shot, and Mac CoreML timing before
considering BiRefNet as the recommended default matting mode.
