# Live-tree RC1 engineering status — 2026-09-14

Status: **Unsealed local engineering snapshot**. Package version: **1.0.0rc1**.
The existing release checklist describes the historical sealed 0.1.4 candidate.
Its approval does not cover this working tree or establish GA approval.

## Verified evidence

| Check | Result | Evidence relative to repository root |
|---|---|---|
| Default suite, including UI | 1196 passed, 27 skipped, 4 deselected; 11 Qt deprecation warnings | `07_Build/live_tree_rc1_20260914_full_suite.xml` |
| Ruff / diff whitespace | PASS | Verification command results in stabilization record |
| Phase 1 acceptance | 9/9 passed | `07_Build/live_tree_rc1_20260914/acceptance/phase1_acceptance_latest.json` |
| Wheel structure / commands | VALID | `07_Build/live_tree_rc1_20260914/wheel_verification.json` |
| Temporary installed wheel | PASS; 22 modules and GUI startup | `07_Build/live_tree_rc1_20260914/install_smoke.json` |
| SAM2 checkpoint / MPS runtime | Tiny detected; runtime and weights ready; quality pending | `07_Build/neural_verification_20260914/model_preflight/model_evaluation_preflight_latest.json` |

Wheel and sdist are in `07_Build/live_tree_rc1_20260914/dist/`.
Wheel SHA256: `2fec522f187e51f8ed4f95e3d2d0654d62906105433b812a1f41ff15e28fbcf6`.
Build used existing dependencies with `python -m build --no-isolation --sdist --wheel`.
The wheel requires desktop dependencies and separately installed model weights;
it is not a signed standalone macOS installer. Installed GUI smoke uses mock mode.

## Workflow changes covered

Range-only changes preserve the accepted master, evidence and versioned renders,
clear active propagation/pose corrections/previews, and require new propagation and
review before rendering. Render entries display their stored range and Historical
when it differs from the selected range. Master changes require a new hypothesis.
Hard-cut detection blocks detected cross-shot propagation before the provider runs.

Earlier real-model evidence includes SAM2 on MPS, ViTMatte ONNX alpha and MediaPipe
Pose Lite. Separate shots produced 121 and 100 verified PNGs. The refined second-shot
test excluded a fixed other-person ROI in all 100 frames. Evidence is under
`07_Build/neural_firstshot_verification_20260914/` and
`07_Build/neural_secondshot_refined_verification_20260914/`.
The earlier full-clip run crossed a camera cut and failed visual identity review;
its diagnostic artifacts must not be treated as successful quality evidence.

## Remaining acceptance and release work

Human production quality approval remains false. ViTMatte uses fixed 512 input;
these samples do not establish fine-hair, severe-motion-blur, long-occlusion or
general identity quality. Hard-cut detection is heuristic and initial depth
proposals require visual review and manual refinement where needed.

A current-tree release seal and exact release commit/CI evidence are still needed.
Closed-beta/product acceptance, applicable host verification, security approval
and human GA sign-off remain pending. Existing historical release records retain
their original scope. No GA completion is asserted by these local checks.
