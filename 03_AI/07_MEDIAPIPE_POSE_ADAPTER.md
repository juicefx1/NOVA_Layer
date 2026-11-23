# MediaPipe Pose Landmarker adapter

Local human pose detection for Artist-Guided Skeleton Fusion. Implementation:
`02_Source/src/nova_layer/adapters/capabilities/mediapipe_pose.py`.

## Runtime

- Official MediaPipe Tasks Python API, **CPU** (`IMAGE` running mode).
- Pinned extra: `mediapipe==0.10.35` plus `opencv-contrib-python>=4.8,<5`.
- Model file is **not** downloaded at import, startup, or inference.
- Discovery order: `NOVA_POSE_MODEL_PATH` (file or directory) →
  `~/.nova_layer/models/pose/pose_landmarker_lite.task`.
- Official lite bundle: Pose Landmarker **lite** `float16/1`
  `pose_landmarker_lite.task` (provisioned out of band, not stored in git).

## OpenCV package unification

`mediapipe==0.10.35` requires `opencv-contrib-python`. Depth previously declared
`opencv-python-headless` (for example 4.14.0.94). Installing both extras put two
OpenCV distributions on the same `cv2` import path.

`[project.optional-dependencies] depth` and `pose` therefore share
`opencv-contrib-python>=4.8,<5`. Torch and numpy pins are unchanged. Do not add
`opencv-python` or `opencv-python-headless` alongside contrib.

If an environment still has `opencv-python-headless`, uninstall it before
installing `[depth]` / `[pose]`.

## Selection

Precedence for `select_skeleton_detection()`:

1. `NOVA_AI_MODE=mock` → mock
2. `NOVA_SKELETON_DETECTOR` (external factory, including
   `nova_layer.adapters.capabilities.mediapipe_pose:create`)
3. `NOVA_DEPTH_POSE_BRIDGE_URL`
4. Auto MediaPipe when the `mediapipe` package **and** the local `.task` file exist
5. Otherwise mock in `auto`; **fail** in `NOVA_AI_MODE=skeleton`

## Mapping policy

- Map MediaPipe 33 landmarks onto existing NOVA BODY_25 names where semantics match.
- Derive `neck` from both shoulders and `mid_hip` from both hips; omit if either parent is missing.
- Do **not** emit `*_big_toe` / `*_small_toe` from foot-index tips.
- Joint confidence is `min(presence, visibility)`. Off-image or low-confidence landmarks are dropped, not clamped to the frame edge.
- No depth confidence and no world/metric depth. Multiple people require artist-label proximity; ambiguous or unmatched people fail instead of a silent pick.

Offline tests use a fake landmarker session (`tests/test_mediapipe_pose_adapter.py`).
A live model run is opt-in `@pytest.mark.real_model` and is not claimed unless that test is executed with a provisioned bundle.
