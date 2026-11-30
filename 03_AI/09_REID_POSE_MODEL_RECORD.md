# Person re-identification and pose models (research, 2026-12-01)

For the crowd per-person tracking study (archive `2026-11-30_exr_linear_truth` §16–17): re-detect people
every frame and keep identities by colour, appearance features, body structure and position.
Downloaded on the Mac with `Claude outputs/get_reid_pose_models.command`; SHA256 in
`03_AI/models/reid_pose_manifest.sha256`. Weights are git-ignored.

| Model | Source | Use | Licence | Status |
|---|---|---|---|---|
| DINOv2 ViT-S/14 (22.1 M, 384-d) | `facebook/dinov2-small` (Hugging Face) | appearance embedding | Apache-2.0 (code and weights) | research; product-eligible |
| DINOv2 ViT-B/14 (86.6 M, 768-d) | `facebook/dinov2-base` | appearance embedding | Apache-2.0 | research; product-eligible |
| RTMPose-m body7 256×192 ONNX | OpenMMLab `rtmposev1/onnx_sdk` | 17-joint skeleton (top-down, SimCC) | code Apache-2.0; trained on body7 (COCO, AIC, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18) | **research only** until the dataset terms are checked |
| RTMPose-x body7 384×288 ONNX | same | same, higher accuracy | same | **research only** |

Loaded and run once on the Mac (transformers 4.57.6 / onnxruntime 1.28.0): DINOv2 outputs
(1, 257, 384/768); RTMPose inputs (batch, 3, 256, 192 / 384, 288), outputs `simcc_x`, `simcc_y`.
Person boxes come from SAM 3.1 detection, so no separate person detector (YOLOX) was downloaded.
