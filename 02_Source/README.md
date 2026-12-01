# NOVA Layer Phase 1 Source

This directory contains the executable Phase 1 vertical slice.

## Current Status

Implemented:

- Versioned Project, Sequence, Shot, Smart Layer, and Object Identity models
- Artist Intent and normalized guidance models
- Evidence, reasoning, frame-result, validation, lifecycle, and maturity models
- Model-independent segmentation and temporal propagation ports
- Deterministic mock capability adapters
- Atomic JSON `.nova` project save and restore
- Domain validation and identity-persistence tests
- PySide6 Welcome screen
- Create Project and Open Project flows
- Initial Workspace shell and project status
- PyAV media inspection and RGB frame decoding
- Timeline frame navigation
- Shot Range and Master Frame editing with project persistence
- Positive and negative point Artist Guidance
- Bounding Region Artist Guidance
- Artist-drawn Skeleton Joint and Bone Guidance
- Joint snapping, normalized persistence, and skeleton-only hypothesis generation
- Model-independent temporal Skeleton Tracking capability and per-frame pose observations
- Cyan tracked-pose overlays during timeline navigation
- Mask and skeleton confidence fusion for temporal Object Identity decisions
- Timeline hover details for fused identity and skeleton confidence
- Optional external skeleton-tracking adapter loading with validated safe fallback
- Persistent artist skeleton-correction keyframes with tracking override protection
- Timeline-frame Correct Pose mode with draggable joints and explicit Save Pose commit
- Magenta correction-keyframe timeline markers, navigation, tooltip, and count summary
- Confirmed correction removal with exact restoration of the replaced model observation
- Multi-anchor skeleton propagation from Master and nearest artist-correction keyframes
- Cancellable skeleton-only retracking without rerunning SAM mask propagation
- Validated semantic joint labels with in-viewer editing and adapter mapping
- NOVA-authored neutral BODY_25 interoperability preset with 25 labels and 24 bones
- Artist-guided skeleton fusion candidates with confidence/depth weighting and review
- Background Auto Fuse Pose workflow through a model-independent detection capability
- Environment-selected external Depth/pose detector with semantic result validation
- Versioned browser Depth/Pose JSON bridge contract and strict conversion adapter
- Resolution-independent normalized guidance persistence
- Automatic first Smart Layer creation in Hypothesis maturity
- Deterministic Object Hypothesis mask generation
- Candidate mask overlay with confidence
- Accept, Reject, and Refine review flow
- Evidence and Reasoning history for artist confirmation
- Start / Master / End comparison dialog
- Per-frame Accept and Correction Required decisions
- Validated maturity only after all three positions are accepted
- Per-frame correction guidance dialog
- Direction-local correction recomputation and Smart Layer version update
- High-priority artist correction Evidence
- Background frame decoding through Qt workers
- Latest-request-wins timeline behavior
- 45 ms scrub debounce and bounded LRU frame cache
- Generic cancellable background processing jobs
- Propagation progress, cancellation, completion, and failure states
- Commit-on-completion policy that discards partial automatic results
- Missing and changed source-media detection on project open
- Explicit media relink with fingerprint, source metadata and Shot Range validation
- Pre-save recovery journal for every authoritative state update
- Explicit Restore or Discard workflow after interrupted saves
- Ordered project schema migration registry
- Non-destructive legacy loading and safe future-schema rejection
- Startup diagnostics for runtime, UI, media, persistence, and AI capabilities
- Explicit Mock Mode warnings without treating missing model weights as app failure
- Phase 1 acceptance runner with independent P1-AT-001 through P1-AT-009 evidence
- Machine-readable JSON and reviewable Markdown acceptance reports
- Protected Smart Layer render versions with persisted protection state
- Checksum-based comparison between consecutive render versions
- Transactional render-version deletion with protected-version blocking
- Monotonic render numbering that never reuses a deleted version
- Render audit details with source Smart Layer version, storage, and live integrity status
- Manifest-driven real-footage segmentation benchmark with IoU, boundary F1, precision, and recall
- Sequence quality evaluation (`nova-sequence-quality`): per-frame IoU/boundary F1, soft-alpha SAD/MSE/gradient error and temporal dtSSD against a reference alpha sequence, with authorship-gated quality claims
- Validated Master Frame export into an appendable benchmark dataset
- Workspace benchmark-case export for fully validated Smart Layers
- Real interactive-segmentation model evaluation on Apple Silicon MPS
- SAM 2.1 Hiera Small baseline with Hiera Tiny fallback and Mock Mode safety
- Non-blocking SAM hypothesis generation with commit-on-completion protection
- Content-aware SAM image-embedding reuse for repeated guidance on the same frame
- SAM 2.1 Video Predictor adapter with forward and reverse Master Mask propagation
- Reproducible procedural video benchmarks and NOVA temporal confidence
- Persistent Object Identity lifecycle observations with timeline markers
- Draggable Shot Range and Master Frame timeline handles
- Transparent RGBA extraction previews and versioned full-Shot Smart Layer renders
- Atomic RGBA PNG sequence export with per-frame SHA-256 integrity verification
- Protected render-version controls and checksum comparison in the Workspace
- Authenticated local Depth/Pose browser bridge, worker, and diagnostics
- Human-reviewed Depth/Pose benchmark, temporal gates, and regression comparison
- Project and Workspace Pose QA export into Depth/Pose datasets
- Deterministic Depth/Pose smoke suite without real footage
- Production Smart Layer export as PNG sequence, OpenEXR half-float RGBA, and RGBA QuickTime
- Headless host-session foundation (`nova-host-session`) for future DCC adapters
- Nuke import plug-in and `nova-nuke-script`: Read → Premult → Merge-over-plate node trees from verified Smart Layer exports, with provenance knobs
- `nova-roto-shapes` + Nuke menu **Import NOVA Roto Shapes...**: mask sequence → animated, editable Bezier Roto shape with few points (corners + where the curve needs one, fitted handles)
- `nova-shot-learn` (extra `[learn]`): correct a matte sequence's edges from one or a few artist-corrected frames (per-shot learning)
- Production-ready maturity promotion after validated frames and Smart Layer renders

Not yet implemented:

- Full host DCC plug-ins (After Effects / Resolve panels; Nuke has import only, no round-trip)

In progress:

- Headless host-session API for DCC and automation adapters
- Licensed real-footage Depth/Pose accuracy and latency measurement
- Real-footage segmentation quality dataset acquisition and promotion
- Browser provider redistribution license gate for commercial release

## Development Environment

The project requires Python 3.12 or newer. Do not use the macOS system Python.

After creating and activating a Python 3.12 virtual environment:

```bash
python -m pip install -e '.[dev]'
python -m pytest
```

Editable installation provides these official commands:

- `nova-layer`
- `nova-acceptance`
- `nova-model-preflight`
- `nova-video-benchmark`
- `nova-real-benchmark`
- `nova-sequence-quality`
- `nova-temporal-stability`
- `nova-temporal-smooth`
- `nova-render-parity`
- `nova-dataset-export`
- `nova-dataset-review`
- `nova-review-assets`
- `nova-benchmark-compare`
- `nova-baseline-promote`
- `nova-baseline-activate`
- `nova-release-verify`
- `nova-release-candidate`
- `nova-release-audit`
- `nova-install-smoke`
- `nova-skeleton-check`
- `nova-depth-pose-bridge`
- `nova-depth-pose-benchmark`
- `nova-depth-pose-review`
- `nova-depth-pose-review-assets`
- `nova-depth-pose-export`
- `nova-depth-pose-compare`
- `nova-depth-pose-smoke`
- `nova-export-render`
- `nova-nuke-script`
- `nova-roto-shapes`
- `nova-shot-learn`
- `nova-host-session`

The Hatch metadata explicitly permits the pinned SAM-2 Git reference in the optional AI group,
so both editable and wheel metadata generation remain valid.

Build and verify a release Wheel:

```bash
python -m pip wheel . --no-deps --wheel-dir ../07_Build/wheels
nova-release-verify ../07_Build/wheels/nova_layer-0.1.0-py3-none-any.whl \
  --report ../07_Build/reports/nova_layer-0.1.0-wheel.json
```

Verification checks package metadata, RECORD, all declared console commands, artifact SHA-256,
and confirms that `.pt`, `.pth`, or `.ckpt` model weights are not embedded.

Seal a release candidate only after Wheel and Phase 1 acceptance verification:

```bash
nova-release-candidate \
  ../07_Build/wheels/nova_layer-1.0.0rc1-py3-none-any.whl \
  ../07_Build/reports/nova_layer-1.0.0rc1-wheel.json \
  ../07_Build/reports/nova_layer-1.0.0rc1-install-smoke.json \
  ../06_Test/reports/phase1_acceptance_latest.json \
  --release-root ../08_Release
```


The release directory is content-addressed and immutable. A format-v2 candidate requires a valid
Wheel report, a passing installation-smoke report bound to the same Wheel SHA-256, and fully
passing acceptance evidence. Its manifest records every included file's name, role, size, and
SHA-256; partial or failed assembly is discarded.

Re-audit a sealed candidate at any later time:

```bash
nova-release-audit ../08_Release/nova-layer-0.1.1-2a60a698fdc3
```

The audit detects missing, unexpected, resized, or checksum-mismatched files; reopens and verifies
the embedded Wheel; and confirms that acceptance remains fully passing. Historical candidates use
the command inventory stored in their own Wheel report, so newer CLI additions do not invalidate
an older immutable release.

Smoke-test the installed Wheel in an isolated temporary target:

```bash
nova-install-smoke ../07_Build/wheels/nova_layer-1.0.0rc1-py3-none-any.whl \
  --report ../07_Build/reports/nova_layer-1.0.0rc1-install-smoke.json
```


The smoke test installs only the target Wheel, confirms imports resolve from that installation,
runs `--help` for every non-GUI command declared inside that exact Wheel, and imports the GUI entry
module. Historical Wheels are tested against their own entry-point inventory.

Desktop dependencies can be installed separately:

```bash
python -m pip install -e '.[desktop,dev]'
```

The desktop extra includes OpenEXR, Pillow, PySide6, PyAV, and NumPy for the Workspace
GUI and production Smart Layer export (PNG sequence, OpenEXR Current Render Look,
OpenEXR Scene Linear, and lossless RGBA QuickTime).

Scene Linear (`scene_openexr_sequence`) additionally requires OpenImageIO for EXR
scene-float decode. Where PyPI wheels exist:

```bash
python -m pip install -e '.[desktop,oiio]'
```

On hosts without OpenImageIO wheels (common on macOS), install OpenImageIO via conda
or the system package manager so `import OpenImageIO` succeeds, then use
`nova-layer[desktop]`. OCIO Display/View tooling is optional via `.[color]`.

```bash
nova-export-render MyProject.nova --output ~/Exports --format openexr_sequence --version 1
nova-export-render MyProject.nova --output ~/Exports --format scene_openexr_sequence --version 1
nova-export-render MyProject.nova --output ~/Exports --format rgba_mov --version 1
nova-export-render MyProject.nova --output ~/Exports --format png_sequence --version 1
```

Workspace **Export Render…** offers the same formats after integrity verification succeeds. Each
export writes an atomic package directory containing the media and a standalone `manifest.json`.

Headless host automation uses the Qt-free session API:

```bash
nova-host-session MyProject.nova status
nova-host-session MyProject.nova list-render-targets
nova-host-session MyProject.nova render-preflight --shot-id SHOT_UUID --layer-id LAYER_UUID --verify-masks
nova-host-session MyProject.nova preview-frame --shot-id SHOT_UUID --layer-id LAYER_UUID --frame 3 --output /path/to/new-preview.png
nova-host-session MyProject.nova render-clip --shot-id SHOT_UUID --layer-id LAYER_UUID
nova-host-session MyProject.nova render-clip --shot-id SHOT_UUID --layer-id LAYER_UUID --operation-id REQUEST_UUID --expected-revision PROJECT_REVISION
nova-host-session MyProject.nova list-renders --shot-id SHOT_UUID --layer-id LAYER_UUID
nova-host-session MyProject.nova export-snapshot --shot-id SHOT_UUID --layer-id LAYER_UUID --output /path/to/new-handoff.nova-layer-snapshot
nova-host-session /path/to/new-handoff.nova-layer-snapshot inspect-snapshot
nova-host-session /path/to/new-handoff.nova-layer-snapshot inspect-vfx-delivery --render-version 1
nova-host-session MyProject.nova snapshot-import-preflight --input /path/to/returned.nova-layer-snapshot
nova-host-session MyProject.nova import-snapshot --input /path/to/returned.nova-layer-snapshot
nova-host-session MyProject.nova export-render --shot-id SHOT_UUID --layer-id LAYER_UUID --output ~/Exports --format png_sequence --version 1
nova-host-session MyProject.nova export-render --output ~/Exports --format openexr_sequence --version 1
```

`status` prints a JSON snapshot (`host_api_version` 1.2) for DCC adapters, including media link
state and production-ready eligibility blockers.

`preview-frame` computes one validated frame and saves an RGBA PNG outside the active
project package. The parent directory must exist and the output must be a new file;
existing files and final symlinks are rejected. Publication requires filesystem
hard-link support and never falls back to overwriting. JSON metadata is printed on
success. Output is source RGB8 with straight alpha, not a display/OCIO/HDR render.
It does not register a project render or save the manifest; normal session-opening
lock/recovery behavior still applies. If durability fails after publication, the
PNG is preserved and the command reports an error; inspect it before retrying.

`render-clip` checks every referenced 8-bit grayscale PNG mask, renders the complete shot range and
registers one versioned Smart Layer render in the project. It accepts explicit
shot and layer UUIDs, including layers outside the desktop UI's first target.
PNG frames contain source decoded RGB8 and straight alpha; the render sidecar
records `source_rgb8`, not scene-linear or a viewer look. The CLI prints the
new version and extraction provenance. `export-render` accepts the same IDs to
export that target; omit both IDs for its legacy first-layer behavior.
`list-renders` shows versions and typed extraction provenance for that target.
`list-render-targets` returns the current `project_revision`; passing it as
`--expected-revision` prevents a new render from using a changed project.
Reuse the same `--operation-id` on retries: matching inputs return the existing
verified render, while changed masks, recipe or target are rejected. The ID and
input fingerprint are saved on the render. Omitting the ID creates a new version
on each successful call. Existing renders from older projects have no operation
ID; those remain readable.

`export-snapshot` creates a separate version 1 `.nova-layer-snapshot` directory
with the selected layer's editable typed model, shot/media metadata, referenced
assets and SHA-256 hashes. Source footage stays external; the receiving Layer
project must already have the matching shot and source metadata. `inspect-snapshot`
checks format, model references, sizes and hashes without opening or changing a
project. `snapshot-import-preflight` checks the base revision, identities,
history, artist-review guardrails and asset collisions without writing. The
returned layer must advance its version; `import-snapshot` copies only new
verified assets and saves the layer revision, rolling back uncommitted copies
if save fails before a recovery journal. A committed recovery journal is left
for explicit recovery. Imports never approve changed frame results or promote
maturity. A returned frame correction must also update its temporal mask source
and remove that frame's stale extraction preview; the frame remains pending
artist validation before rerender. NOVA VFX does not yet consume these bundles; its single-file `.nova`
JSON is not a Layer project directory.
`inspect-vfx-delivery` is a read-only integration descriptor for a verified
snapshot render. It returns stable IDs, source fingerprint/timing, ordered
bundle-relative RGBA and mask paths with SHA-256, effective extraction
provenance, a manifest SHA-256 binding the snapshot metadata, and explicit
`source_rgb8`/straight-alpha conventions. Unknown pixel
aspect and orientation remain `null`; no scene-linear claim is made. NOVA VFX
must verify the manifest and asset hashes when reading those paths and relink source footage
explicitly. This command does not modify or import a NOVA VFX project.
For long video clips, PyAV streams frames through one decoder. If a save stops
after publishing a recovery journal, the CLI reports an error and preserves the
render for the existing recovery workflow. This does not approve a layer or
promote its maturity automatically. Python hosts can provide cancellation and
per-frame progress callbacks to `HeadlessHostSession.render_clip()`.

```bash
nova-host-session MyProject.nova validate-media
nova-host-session MyProject.nova relink /path/to/footage.mov --accept-changed
nova-host-session MyProject.nova promote-production-ready
nova-host-session MyProject.nova menu-nuke
```

Declarative Nuke / After Effects menu maps ship as adapter skeletons. Full in-host UI panels are
not packaged yet; adapters should wrap `nova_layer.host.HeadlessHostSession`.

AI dependencies remain optional:

```bash
python -m pip install -e '.[ai]'
```

Depth (Depth Anything V2) and local MediaPipe pose share one OpenCV wheel:

```bash
python -m pip install -e '.[depth,pose]'
```

`mediapipe==0.10.35` depends on `opencv-contrib-python`. Both extras pin
`opencv-contrib-python>=4.8,<5` so they do not also install `opencv-python-headless`
(two `cv2` distributions). Torch and numpy pins are unchanged. Uninstall
`opencv-python-headless` if it is already in the environment. Pose weights are the
official lite `float16/1` `pose_landmarker_lite.task` file; put it at
`~/.nova_layer/models/pose/pose_landmarker_lite.task` or set `NOVA_POSE_MODEL_PATH`.
See `03_AI/07_MEDIAPIPE_POSE_ADAPTER.md`.

Model weights are not part of the repository and must not be committed.

The desktop app automatically selects the local SAM 2.1 checkpoint when MPS is available.
Set `NOVA_AI_MODE=mock` to force deterministic development mode, or
`NOVA_SAM2_CHECKPOINT=/absolute/path/sam2.1_hiera_large.pt` to use a different
SAM 2.1 checkpoint. The image and video adapters choose the matching tiny,
small, base-plus, or large model config from the official checkpoint filename.
For a custom filename, also set `NOVA_SAM2_MODEL_CONFIG` to its matching installed
SAM-2 config (for example `configs/sam2.1/sam2.1_hiera_l.yaml`). An unrecognized
filename without this setting will not silently load as tiny. The checkpoint
weights themselves are not downloaded or bundled by NOVA Layer.

Generate the current machine's model-evaluation preflight report with:

```bash
python -m nova_layer.model_evaluation
```

Run the labeled real-footage segmentation benchmark with:

```bash
python -m nova_layer.real_footage_benchmark \
  ../06_Test/datasets/real_footage_manifest.json \
  --output ../06_Test/reports
```

Copy `06_Test/datasets/real_footage_manifest.example.json`, then replace its media and
ground-truth paths with licensed local assets. Paths are resolved relative to the manifest.
Mock Mode is rejected unless `--allow-mock` is explicitly supplied, preventing accidental
quality reports from being generated with the deterministic development adapter.

Export an artist-validated Master Frame from a `.nova` project into the dataset:

```bash
python -m nova_layer.benchmark_dataset \
  /path/to/project.nova \
  --output ../06_Test/datasets/representative_shots \
  --case-id human-closeup-01
```

The builder copies only the accepted mask, references the original linked media, preserves
normalized Artist Guidance, and records the source project, Shot, Smart Layer, and layer version.
Exported masks remain artist-reviewed candidates; production ground-truth QA is still required.
The same export is available from the Workspace through **Add Benchmark Case** after the Smart
Layer reaches Validated maturity. The artist chooses a dataset directory and case ID; successful
export is reported in the Workspace status bar.

After a human edge and identity review, record the QA decision:

```bash
python -m nova_layer.benchmark_review \
  ../06_Test/datasets/representative_shots/real_footage_manifest.json \
  human-closeup-01 \
  --status approved \
  --reviewer "Artist Name" \
  --reference-authorship model_seeded_human_corrected \
  --notes "Hair and motion-blur edges checked at 200%."
```

Every approval requires an explicit reference-authorship classification.
`independent_human_authored` and `model_seeded_human_corrected` qualify for official quality
measurement; `model_seeded_review_only` remains available in visual QA packages but cannot produce
an official quality result. The quality benchmark also accepts only `approved` annotations; only
the visual QA package loader may open candidate, legacy, or review-only references.

Generate a visual QA package before recording review decisions:

```bash
python -m nova_layer.benchmark_review_assets \
  ../06_Test/datasets/representative_shots/real_footage_manifest.json \
  --output ../06_Test/datasets/representative_shots/review-v1
```

Open the generated `index.html` to compare the decoded source frame, red reference-candidate
overlay, and binary candidate mask for every case. Approved cases are explicitly labeled as
approved benchmark references. Output directories are immutable; use a new review directory for
revised annotations.

Approval records the reference PNG's SHA-256 digest and declared authorship. A second canonical
contract checksum binds the case ID, media locator and fingerprint, frame, mask locator and digest,
normalized guidance, IoU threshold, annotation source, and authorship. Changing any bound input
after review invalidates the approval. If the mask changes afterward, the benchmark refuses to load
the case until a reviewer inspects and approves the revised annotation.
The source-media fingerprint from the `.nova` project is locked into the same review record and
checked again after media inspection, preventing replaced or re-encoded footage from silently
using an annotation created for different pixels.
Every approved or rejected decision is appended to `review_history` with its reviewer, timestamp,
notes, mask checksum, and media fingerprint. The active `review` must exactly match the latest
history entry, preventing silent replacement or deletion of earlier QA decisions.
Review entries form a SHA-256 chain: each decision includes its own canonical record hash and the
previous decision's hash. Any edit to an earlier status, reviewer, note, checksum, or linkage makes
the complete annotation audit invalid before benchmark execution.

Compare every SAM 2 candidate against qualified references without changing project state:

```bash
python -m nova_layer.sam2_reference_comparison \
  ../06_Test/datasets/representative_shots/real_footage_manifest.json \
  --checkpoint /absolute/path/sam2.1_hiera_tiny.pt \
  --output-dir ../07_Build/sam2_reference_comparison \
  --variant manifest \
  --variant positive-only \
  --variant points-only \
  --variant box-only \
  --device mps
```

This is a read-only diagnostic, not a benchmark gate or product-selection path. It preserves all
candidates, compares the model-score selection with the reference-best post-hoc diagnostic oracle,
records IoU regret and all-pairs mask agreement, and never commits the oracle or any mask to a
`.nova` project. Before creating a run it validates the complete strict manifest, quality-qualified
authorship and canonical contract, media fingerprint/frame/dimensions, binary `0/255` reference,
prompt variants, checkpoint, and output location. Output is rejected anywhere inside a lexical or
resolved `.nova` package. Each unique run snapshots the decoded source/reference artifacts and
records their hashes together with manifest, checkpoint, mask, contract, and review hashes. A run
starts with `INCOMPLETE.json`; only an atomically replaced `comparison.json` followed by marker
removal denotes completion.

The visual-review loader is deliberately more permissive so legacy candidates can be inspected,
but its result cannot be passed into `run_benchmark()` as official quality evidence. This repository
currently contains no approved, quality-qualified segmentation reference, so the diagnostic has no
accuracy result and supports no accuracy claim yet.

TODO: define an explicit append-only migration and re-approval workflow before reusing legacy
approved segmentation histories. The current implementation does not upgrade those histories in
place or imply that they satisfy the new contract.

The benchmark reports boundary F1 using a configurable 0–10 pixel tolerance
(default 2). An optional per-case `minimum_boundary_f1` can fail a case, and
`minimum_mean_boundary_f1` adds a suite gate only when all cases measured a
boundary score. Explicit per-case boundary settings are bound into new human
review contracts; old approved IoU-only contracts keep their original hash.
The manifest-level `gates` object defines promotion criteria across the full suite:
`minimum_mean_iou`, `minimum_pass_rate`, optional `minimum_mean_boundary_f1`,
and optional `maximum_mean_duration_seconds`.
The command exits successfully only when all configured gates pass, and records actual versus
required values in both report formats.
Every result also records adapter, adapter version, model identifier, and device. Real-model runs
hash the selected checkpoint file with SHA-256, and baseline promotion preserves that provenance
so model decisions refer to exact weights rather than a filename alone.

Compare an approved baseline report with a candidate model report before promotion:

```bash
python -m nova_layer.benchmark_comparison \
  /path/to/baseline.json \
  /path/to/candidate.json \
  --output ../06_Test/reports
```

The default regression budget allows at most a 0.01 IoU drop, a 0.02 boundary-F1
drop where the approved baseline measured it, and a 20% mean-latency increase.
The comparison rejects missing baseline boundary measurements in a candidate.
When the baseline records a reviewed reference contract, that contract must
match for every shared case, including IoU-only cases; boundary comparisons
also require the same pixel tolerance and metric version. This prevents changed
references or looser metric settings from masquerading as model improvement.
Older baselines without a reference contract remain usable as legacy IoU-only
comparisons, but do not establish reference equivalence.
Promotion is also blocked when a shared case regresses beyond budget, a baseline case disappears,
or the candidate fails its own suite gates. Both budgets are configurable from the CLI.

Promote an unchanged candidate report after a passing comparison:

```bash
python -m nova_layer.benchmark_baseline \
  /path/to/candidate.json \
  ../06_Test/reports/real_footage_regression_latest.json \
  --registry ../06_Test/model_registry \
  --label sam2-tiny-mps-v1
```

The comparison binds both input reports by SHA-256. Promotion copies the approved candidate into
an immutable, content-addressed snapshot and atomically updates the active-baseline registry and
history. A modified candidate, failed comparison, failed suite gates, or duplicate snapshot is
rejected.

Audit all immutable snapshots or reactivate a previous baseline:

```bash
python -m nova_layer.benchmark_baseline_activate ../06_Test/model_registry
python -m nova_layer.benchmark_baseline_activate \
  ../06_Test/model_registry --activate sam2-tiny-mps-v1
```

Promotion and activation are refused unless every registered snapshot exists,
matches its recorded SHA-256, stays under the baseline directory without a
symlink, and the active entry belongs to registry history.
Promotion publishes each immutable baseline without replacing an existing file,
rechecks the copied report hash, and serializes registry writes through an
exclusive lease. Failed pre-registry promotion removes only its own unchanged
snapshot; uncertain post-publication durability preserves the registry and
snapshot for audit. Baseline activation uses the same registry lease.
Successful switches are appended to `activation_history`, preserving baseline rollback evidence.

## Architecture Rule

Domain modules must not import PySide6, PyAV, PyTorch, or any named AI model package.

Infrastructure packages implement the stable ports defined under `nova_layer.ports`.

Artist-drawn skeletons are stored as model-independent `SkeletonGuidance` rather than OpenPose
objects. Each joint becomes high-priority positive segmentation guidance while bone topology is
preserved for future pose/depth adapters and temporal identity reasoning. External pose extractors
must remain optional adapters behind this domain representation.
Temporal skeleton adapters receive the artist's reference topology plus decoded Shot frames and
return normalized per-frame skeletons with confidence and provenance. The deterministic adapter
keeps the workflow testable now; a licensed depth/OpenPose implementation can replace it without
changing Project files, Artist Intent, or the Workspace.
Temporal identity confidence uses a 70% mask and 30% skeleton weighted score when a tracked
skeleton is available, while mask-only shots retain their original confidence. Both the fused
identity score and the independent skeleton score/provenance are persisted for auditability.

An external pose implementation can be selected without importing it into the NOVA domain:

```bash
NOVA_SKELETON_ADAPTER="your_package.adapter:create" nova-layer
```

The factory must return an object implementing `SkeletonTrackingCapability`, including `track()`
and `skeleton_tracking` provenance. In normal `auto` mode an unavailable adapter falls back to the
deterministic tracker with a diagnostic message. Set `NOVA_AI_MODE=skeleton` to require the external
adapter and fail startup clearly instead of falling back.

All externally loaded trackers are wrapped by NOVA's contract validator before use. Results are
rejected before project commit when they contain duplicate or unrequested frames, change the
artist's joint identities or bone topology, or report non-skeleton provenance. This keeps external
model failures isolated from authoritative Smart Layer state.

Validate an adapter independently before enabling it in the application:

```bash
nova-skeleton-check "your_package.adapter:create"
```

Validate an automatic Depth/pose detector with the same command:

```bash
nova-skeleton-check "your_depth_package.adapter:create" --role detection
```

The command emits a machine-readable JSON result and exits non-zero when loading or any contract
check fails, making it suitable for adapter CI and future third-party repository evaluation.
Detection-role reports include semantic labels, model confidence, depth confidence, provenance,
and all six detector contract checks.

Per-frame artist skeleton corrections are stored independently from model observations. A
correction preserves the Master Frame joint identities and bone topology, records confidence 1.0
with artist provenance and Evidence, recomputes the fused identity score from the retained raw mask
confidence, and remains authoritative when propagation is run again.

To correct a tracked pose, navigate to a frame with a cyan skeleton and choose `Correct Pose`.
NOVA displays a magenta editable copy: drag its joints, then choose `Save Pose`. Leaving the frame
or switching tools discards uncommitted edits, while saving records the authoritative correction.
Saved correction frames appear as magenta timeline markers. They are clickable, identify the
artist correction in their tooltip, contribute to the `Corrected` summary count, and are restored
from the Smart Layer when the project is reopened.
`Remove Correction` requires confirmation and restores the exact model-tracked pose that the first
artist edit replaced, including skeleton provenance and confidence. The fused identity score is
recomputed from the retained raw mask score, and the removal is recorded as new artist Evidence
rather than erasing history.

When tracking runs again, NOVA treats the Master Frame and every saved pose correction as temporal
anchors. Each Shot frame is assigned to its nearest anchor and tracked from that pose, so a local
artist correction improves the surrounding motion instead of changing only one frame. Result
provenance records `skeleton_anchor_frame` and whether the source was `master` or
`artist_correction`.

After saving corrections, `Update Pose Track` runs the pose adapter alone in the background. It
keeps all existing mask assets, updates temporal skeletons and fused confidence, refreshes
validation confidence and lifecycle states, and commits only when the Smart Layer has not changed
during processing. Cancellation and stale results leave authoritative state untouched.

In Bone mode, double-click a joint to assign a semantic label such as `left_shoulder` or
`right_knee`. Labels must be unique `snake_case` identifiers, are rendered beside the joint, and
are persisted with Artist Guidance. Adapters can use `SkeletonGuidance.semantic_joint_map()` to
map named model keypoints without depending on joint list order.

`BODY_25` adds a neutral, fully labeled 25-joint skeleton that follows OpenPose's documented body
keypoint naming and output order. The preset geometry is authored by NOVA and includes no OpenPose
runtime code or weights. It can be posed by the artist like any other guidance skeleton; use of an
actual OpenPose engine remains an optional adapter subject to its separate license.

Artist-Guided Skeleton Fusion matches rough artist joints to automatic detections by semantic
label. Model confidence is multiplied by optional depth confidence before blending with the artist
position. Large positional disagreements are flagged and kept at the artist position rather than
silently averaged. The viewer compares artist guidance in yellow, automatic detection in orange,
and the fused proposal in green. Proposals remain `pending` until explicitly accepted or rejected;
only accepted results become Master Guidance or temporal correction keyframes.

`Auto Fuse Pose` decodes the current frame in the background and invokes the independent
`SkeletonDetectionCapability` with the labeled artist skeleton as a structural prompt. A detector
returns a semantic skeleton plus per-joint model and depth confidence; NOVA converts that result
into the normal fusion review candidate. The deterministic detector keeps the complete workflow
executable until a licensed real Depth/pose adapter is configured.

Configure an installed automatic detector independently from temporal tracking:

```bash
NOVA_SKELETON_DETECTOR="your_depth_package.adapter:create" nova-layer
```

The factory must implement `SkeletonDetectionCapability`. NOVA validates skeleton-detection
provenance, semantic overlap with the artist prompt, confidence label references, and every model
and depth confidence range before fusion. In `auto` mode loading failures safely use the Mock
detector; `NOVA_AI_MODE=skeleton` makes a configured invalid detector fail startup clearly.

When `mediapipe==0.10.35` and the official lite `pose_landmarker_lite.task` file are both present,
`auto` selects the CPU MediaPipe adapter. `NOVA_SKELETON_DETECTOR` and
`NOVA_DEPTH_POSE_BRIDGE_URL` still take precedence. `NOVA_AI_MODE=mock` stays mock.
`NOVA_AI_MODE=skeleton` with no real provider fails instead of mock. See
`03_AI/07_MEDIAPIPE_POSE_ADAPTER.md`.

The NOVA-owned browser bridge contract lives at
`03_AI/contracts/depth_pose_request_v1.schema.json` and
`03_AI/contracts/depth_pose_frame_v1.schema.json`. Start a compatible licensed local endpoint and
select it without installing a Python detector:

```bash
nova-depth-pose-bridge
# Copy the printed value into a second terminal:
NOVA_DEPTH_POSE_BRIDGE_URL="http://127.0.0.1:3456/api/nova/depth-pose?token=..." nova-layer
```

NOVA sends the current RGB frame as base64 plus its dimensions, frame number, and requested
semantic labels. The endpoint must return the
requested frame number and dimensions plus normalized semantic joints, pose confidence, depth
confidence, optional sampled depth, model identifiers, and runtime. The
`BrowserDepthPoseDetectionCapability` rejects mismatched frames or dimensions, recreates only
artist-defined bone connections, and converts the response into normal fusion Evidence without
copying the browser extractor implementation. For security and predictable latency, bridge URLs
are restricted to plain HTTP on `127.0.0.1`, `localhost`, or `::1`, with a 30-second timeout and a
4 MiB response limit. `NOVA_SKELETON_DETECTOR` takes precedence if both integrations are set.

Sampled per-joint depth is preserved separately from depth confidence throughout detection,
contract validation, Fusion review, project persistence, and adapter conformance reports. Fusion
continues to use confidence as a weight; it does not treat relative monocular depth as metric
distance. The review dialog shows the number and range of available depth samples, while rejecting
unknown-label, NaN, or infinite depth values before project commit.

During Fusion review, orange detected joints show compact `z` relative-depth and `dc`
depth-confidence annotations beside their semantic labels. These annotations belong only to the
temporary review preview and are cleared after acceptance or rejection.

The bundled broker does not contain a pose or depth model. It holds each NOVA request while an
independent licensed browser worker polls `GET /api/worker/jobs/next`, performs inference, and
posts the contract response to `POST /api/worker/jobs/{job_id}/result`. Both worker endpoints
require the random token printed by the broker as either `X-NOVA-Bridge-Token` or the `token` query
parameter. `/health` is an unauthenticated readiness check and contains no source imagery.

Startup Diagnostics includes a **Skeleton Detection** row. It distinguishes an unconfigured Mock,
an unreachable configured bridge, a reachable broker with no browser worker, and a broker with a
recent worker poll. The health request has a 0.75-second timeout and never sends a frame. Keep the
worker page open; after 30 seconds without polling, diagnostics treats it as disconnected.

Open the printed `Browser worker` URL, enter the loopback URL of an approved ES provider module,
and press **Load provider and start**. The provider contract is documented in
`03_AI/contracts/depth_pose_browser_provider_v1.md`. The worker refuses remote provider URLs and
does not bundle or silently download any third-party inference framework or model.

The default local provider uses MoveNet SinglePose Lightning for 17 COCO joints and
`onnx-community/depth-anything-v2-small` for relative depth. It pins TensorFlow.js 4.22.0,
pose-detection 2.1.3, and Transformers.js 3.7.2. Pressing the start button explicitly downloads
those runtimes and model weights from their upstream hosts. Depth uses WebGPU when available and
falls back to WASM; pose uses WebGL with a CPU fallback. Model selection and the remaining release
licensing gate are recorded in `03_AI/06_BROWSER_MODEL_LICENSE_RECORD.md`.

Benchmark approved person footage with semantic artist and ground-truth joints:

```bash
NOVA_DEPTH_POSE_BRIDGE_URL="http://127.0.0.1:3456/api/nova/depth-pose?token=..." \
  nova-depth-pose-benchmark \
  06_Test/datasets/depth_pose_manifest.json \
  --output 06_Test/reports/depth_pose_benchmark_latest.json
```

Start from `06_Test/datasets/depth_pose_manifest.example.json`. Each case records a rough artist
skeleton, independently reviewed ground-truth joints, PCK radius, minimum PCK, joint coverage,
depth-confidence coverage, sampled-depth coverage, and maximum duration. Depth-confidence coverage
measures whether confidence evidence exists; sampled-depth coverage separately requires actual
per-joint depth values. Results include normalized mean joint error, PCK, both confidence coverage
values, sampled-depth coverage, sampled-depth mean/range, mean
bone-endpoint depth delta, confidence means, runtime provenance, and a deterministic pass/fail
decision. Report schema 1.1 also preserves the PCK radius and actual-versus-required evidence for
every configured PCK, joint-coverage, depth-coverage, and latency gate; execution errors retain
their requirements as not-evaluated evidence. Relative-depth summaries are observational and are
not treated as metric-distance
accuracy gates. Every run writes the requested machine-readable JSON and a same-named `.md`
report beside it. The Markdown report summarizes the suite decision, per-case Pose/Depth metrics,
runtime provenance, errors, and temporal transitions for human QA; JSON remains the authoritative
input for comparison and baseline promotion. No real footage is bundled with NOVA.

Assign the same `depth_sequence` to cases from the same subject and Shot. The report sorts those
cases by frame and compares overlapping semantic joints between consecutive samples. It records
raw absolute depth delta as a diagnostic, plus a per-frame min/max-normalized relative-depth delta
that removes monocular scale and offset ambiguity. Suite temporal summaries use the relative
metric; transitions with no usable within-frame depth range remain `null` rather than inventing a
stability score. Project exports automatically use the Smart Layer ID as their sequence key.

Set `gates.maximum_mean_temporal_relative_depth_delta` in the manifest to turn that summary into an
absolute suite gate. Newly exported datasets leave it `null` until reviewed baseline footage exists;
the representative example illustrates a provisional `0.15` budget. When the gate is configured,
the suite fails if its mean exceeds the limit or if no comparable transition exists. A temporal
suite therefore needs at least two usable cases sharing a `depth_sequence`.

Set `gates.minimum_temporal_transition_coverage` to require enough consecutive pairs to contain
overlapping semantic joints and usable within-frame depth ranges. The report retains every expected
pair, marks non-comparable transitions explicitly, and records comparable/expected coverage. The
example uses `0.8`; new exports leave both temporal gates `null` until the dataset has reviewed
multi-frame evidence.

Compare a new run against an approved Depth/Pose baseline:

```bash
nova-depth-pose-compare baseline.json candidate.json \
  --output 06_Test/reports/depth_pose_regression
```

The comparison blocks excessive mean or per-case joint-error increase, PCK drop, joint/depth/
sampled-depth coverage drop, latency increase, temporal relative-depth instability, removed
baseline cases, temporal-transition coverage loss, and candidate gate failures. Passing comparison
reports use the existing baseline integrity fields, so they can be promoted without a second
registry:

```bash
nova-baseline-promote candidate.json \
  06_Test/reports/depth_pose_regression/depth_pose_regression_latest.json \
  --registry 06_Test/depth_pose_registry --label depth-pose-webgpu
```

Prefer exporting a candidate directly from a saved NOVA project instead of authoring JSON:

```bash
nova-depth-pose-export MyProject.nova \
  --output 06_Test/datasets/my_pose_suite \
  --case-id standing-person-front
```

Verify the Depth/Pose pipeline without licensed footage using the deterministic smoke suite:

```bash
nova-depth-pose-smoke --output ../06_Test/reports/depth_pose_smoke
```

The smoke command writes a short synthetic clip, runs the Mock detector through the normal
benchmark and temporal gates, self-compares the report for regression-path coverage, and exits
non-zero when any gate fails. It proves transport, metrics, and promotion plumbing rather than
real-model accuracy.

The exporter uses the Master Frame artist skeleton as the rough prompt. The reference candidate
must come from an artist-authored correction on that frame, or—if no correction exists—the latest
accepted fusion proposal. Pending/rejected fusion and unreviewed automatic detections are never
exported as benchmark references. The candidate records project, Shot, Smart Layer, layer-version,
source-media, and selection provenance.

When an accepted Master Fusion is exported, its internally preserved pre-fusion artist skeleton is
used as the rough prompt—not the current guidance that was replaced by the fused pose. This keeps
rough input and reviewed target distinct for meaningful accuracy measurement.

The workspace exposes the same export as **Add Pose QA Case**. It appears only when the Master
Frame has semantic artist guidance plus an artist correction or accepted fusion result. The button
updates immediately after correction save/removal and fusion review, is disabled during background
processing, and reports the selected reference source in the status bar.

Candidate annotations can be explored with `--allow-unreviewed`, but official benchmark runs
require approval. After recording the imported media fingerprint and reviewing every semantic
joint, first generate a visual QA package:

```bash
nova-depth-pose-review-assets 06_Test/datasets/depth_pose_manifest.json \
  --output 06_Test/review/depth_pose_candidate
```

Open the generated `index.html` and compare the source, yellow artist rough pose, cyan reference
candidate, combined overlay, and label coordinate table. Approved cases are explicitly labeled as
approved benchmark references. Review output is staged and published atomically and refuses to
overwrite an existing review directory. After visual inspection, lock the case with:

```bash
nova-depth-pose-review 06_Test/datasets/depth_pose_manifest.json standing-person-front \
  --status approved --reviewer "QA Artist" --notes "joint labels and positions verified"
```

Approval atomically records the reference skeleton SHA-256 and enables official benchmark use,
along with the media fingerprint, reviewer, time, notes, and a chained review checksum. Approval
alone does not establish independent human authorship. A changed skeleton, changed source
fingerprint, broken review history, or non-approved latest review blocks an official run before
model inference.

### VFX pass import and diffuse relighting preview (2026-11-21)

In the Smart Layer workspace, open **Advanced → VFX Passes / Relight Preview…**.
Create a layer first, choose the source frame number, then select matching **Base
Color**, **Normal**, and **Alpha** PNG files exported from Beeble or another tool.
The importer currently accepts 8-bit PNG only, matching source-media dimensions,
sRGB Base Color and OpenGL-encoded RGB normals. Select grayscale alpha explicitly;
an RGBA file's transparency channel is not treated as the separate alpha pass.
All three passes must describe the same frame. They are copied into the project
package and retained across save/reopen; historical sets remain selectable.

Adjust azimuth, elevation, intensity and ambient fill for a local Lambert diffuse
preview. Normals are decoded as data; Base Color is shaded in linear light and
converted to sRGB for display. Export writes straight-alpha preview PNG, at up to
960 pixels on the longest edge. The checkerboard is display-only.

This initial feature has no Beeble API dependency, uploads or model inference.
It does not implement a full PBR renderer, HDRI, specular/roughness, cast shadows,
EXR pass import, sequence processing or production render promotion. Importing
passes does not change the layer's approved matte or maturity. Beeble model/API
integration and REA runtime analysis have not been performed in this increment.

### AI Background — MiniMax H3 representative-frame prototype (2026-11-21)

Open **Advanced → AI Background…** after creating a Background Removal preview.
The source selector also lists saved render frames explicitly marked as preview
color, non-scene-linear and unpremultiplied. Unknown/source/scene color renders
are excluded. This is an sRGB display-preview workflow, not a scene-linear finish.

1. Select the RGBA frame. Its full RGB, including the foreground subject, is the
   reference sent to MiniMax; transparency is not a server-side edit mask.
2. Enter a MiniMax API key in the password field (dialog lifetime only), or launch
   NOVA with `MINIMAX_API_KEY` in its environment. Keys are not saved in projects.
3. Describe the empty background and explicitly check the paid-upload consent.
   Press **Generate background candidate**. No call occurs on opening the dialog.
4. Compare **Original RGB**, **Generated background** and **Composite**. Original
   foreground RGB/alpha are held separately and composited locally in linear light.
5. **Save candidate to this layer** copies source RGBA, background and composite
   into `ai_backgrounds/` in the project. Candidates reopen through the history
   selector. They do not approve the matte, change maturity, or replace renders.

The engine uses `POST https://api.minimax.io/v1/images/edits`, model
`MiniMax-H3-Image`, one PNG result, `b64_json`, and a 1K-area generation canvas.
The generated background is resampled to the source dimensions; this is not
native-resolution detail. Source sides must be 128–8192 pixels, aspect ratio at
most 3:1, and the encoded JSON request at most 64 MiB. H3 does not receive a mask;
empty-plate generation is prompt-guided and must be inspected for remaining people.
Partially transparent edges can retain old background contamination.

Network work runs off the UI thread. The adapter refuses redirects, does not fetch
server-returned URLs, and never automatically retries. MiniMax may complete and
charge a request after a timeout/disconnection. **Discard pending result** drops
the local result; it does not cancel remote generation or billing. A pending
worker must finish before its dialog/app can close. Project state changes make
the pending candidate ineligible for attachment.

`BackgroundEngine` defines a replaceable backend interface. Only the MiniMax
adapter is shipped in this prototype; ComfyUI, local H3 hosting, sequence processing
and temporal consistency are not implemented. Tests inject an offline engine;
their results are not evidence of real MiniMax output quality. No paid generation
was made during implementation.

Official request contract: <https://platform.minimax.io/docs/api-reference/image-generation-h3-edits>.

#### Additional API adapters evaluated (2026-11-21)

These are documentation-level integration candidates, not installed providers or
quality-tested models. API credentials, region availability and paid inference
are still required. Current `BackgroundEngine` takes one RGB reference plus text
and returns one RGB image; masks, multiple references, layered output and video
need explicit additional contracts rather than being silently flattened.

| Provider | Useful NOVA workflow | Required extension |
|---|---|---|
| BFL FLUX Fill / Erase | Mask-directed background edits and clean-plate removal | Explicit edit mask with provider-specific polarity; persistent async task ID, polling and result download |
| Qwen image editing via DashScope | Reference-guided background variations | Regional workspace endpoint, multi-image mapping and result download; inspected edit schema has no mask field |
| Seedream via BytePlus / Volcengine | Background editing and experimental layer decomposition | Separate regional model IDs, RGBA/layer-stack import and placement metadata; generated decomposition is not approved original-pixel roto |
| OpenAI GPT Image | Mask-guided image edits and generated transparent assets | Mask/reference inputs and output-alpha handling; masks are guidance, not a protected-pixel guarantee |
| Runway Aleph | Short-shot video editing | Async video jobs, keyframes, durable outputs, frame/time alignment; ProRes alpha presence does not establish a matte |
| Luma Ray video editing | Video restyling and environment modification | Video inputs, guide frames, strength controls, async jobs and temporal review |

The original NOVA foreground/alpha should remain an independent source layer for
all providers. A clean plate removes the subject using its foreground mask; a
background-only edit uses the inverse region. Those are different operations.
Do not substitute a provider's generated subject for the retained foreground.

Official references:
- BFL: <https://docs.bfl.ai/flux_tools/flux_erase> and <https://docs.bfl.ai/flux_2/flux2_image_editing>
- Qwen: <https://www.alibabacloud.com/help/en/model-studio/qwen-image-edit-api>
- Seedream: <https://ai.byteplus.com/ark/region:ap-southeast-1/docs/image-generation-api>
- OpenAI: <https://platform.openai.com/docs/guides/image-generation>
- Runway: <https://docs.dev.runwayml.com/guides/models/>
- Luma: <https://docs.agents.lumalabs.ai/guides/videos/editing/>

Verification for this increment: full suite **2105 passed, 27 skipped, 4 deselected**
in 108.87 seconds (`07_Build/ai_background_20261121_tests.xml` relative to the repo
root); the final AI Background subset also passed **13 tests**. Ruff and diff
whitespace checks passed. The first full run exposed a lease-finalizer deadlock:
GC could re-enter the package registry guard while it was held on the same thread.
A subprocess regression reproduced the timeout, and changing that registry guard
to a reentrant lock (including the post-fork reset) resolved it. The cited final
suite completed without the earlier interrupt-related warning.
