# NOVA Layer — Standalone Delivery and NOVA VFX Integration

Date: 2026-09-28
Status: Accepted product direction (ADR-008); suite contracts below are proposed,
not a shipped API. Current development-tree video schema is 1.3; Slice A first
shipped in Schema 1.2.

## Product boundary

NOVA Layer is independently releasable. An artist can open footage, define and
confirm a subject, track it, refine alpha, correct errors, save/reopen the editable
Smart Layer, and export production assets without NOVA VFX or a cloud agent.
NOVA VFX later orchestrates this same capability alongside other VFX modules.

| Component | Responsibility |
| --- | --- |
| Shared Layer Core (target) | Identity, intent, evidence, confirmation, recipes, validation, revisions, persistence and output rules |
| Standalone composition root | UI, local jobs, provider configuration, hardware selection, review and export |
| Provider adapters | Segmentation, matting, geometry, motion and optional generation; return proposals |
| NOVA VFX integration (future) | Translate suite jobs and assets into Layer application calls and return versioned results |
| NOVA VFX orchestrator (outside this repository's current implementation) | Cross-module planning, scheduling, remote resources and external service coordination |

Core must not import an orchestrator SDK or require a particular LLM. Both clients
invoke the same application operations. Provider availability is reported to the
artist; an unavailable optional provider must not prevent reopening existing work.

## Current baseline and remaining gaps

Inspected implementation sources:

- [Video SmartLayer domain](../../02_Source/src/nova_layer/domain/models.py):
  Schema 1.3, identity, intent, evidence/decision history, temporal results and renders.
- [ProjectController](../../02_Source/src/nova_layer/app/project_controller.py):
  video authoring orchestration; many paths select `smart_layers[0]`; alpha mode
  and supported matting settings are now stored on the layer.
- [Alpha extraction](../../02_Source/src/nova_layer/app/alpha_extraction.py):
  existing mask refinement, color affinity and neural ONNX modes.
- [HeadlessHostSession](../../02_Source/src/nova_layer/host/session.py): Qt-free
  project access with package lease handling; useful integration groundwork,
  not a complete headless authoring API.
- [Automation reference](../../05_Documents/API/02_AUTOMATION_COMMAND_REFERENCE.md):
  in-process Schema 2.0 Object Workflow commands, not a video suite API.

The two schema contexts are intentional compatibility boundaries. Their existence
does not require an immediate merge. The missing piece is a planned common
application surface and explicit asset mapping. Existing SAM2 video and matting
paths should be reused, not listed as wholly new features.

Recent SAM candidate comparison and reference-contract work remains supporting
evaluation infrastructure. Automated tests do not establish production matte
quality. Approved footage/reference evaluation remains necessary.

## Proposed shared asset contract

Define these semantics before selecting a serialization format or schema number.

| Group | Required meaning |
| --- | --- |
| Identity | Stable project, shot, layer and object IDs; identity survives rerendering |
| Revision | Immutable published revision, parent/base revision, source and constraint revisions |
| Source | Media fingerprint with named algorithm, frame range, rational time base/frame rate, presentation timestamps where needed |
| Image conventions | Resolution, pixel aspect, orientation, coordinate convention and transforms from processing resolution |
| Color | Source/working color space, transfer function, channel precision and straight/premultiplied alpha convention |
| Artist decisions | Intent, anchors, corrections, locks and actual confirmation provenance |
| Recipe | Requested and effective provider/settings, model/checkpoint identity, input references and relevant seeds |
| Artifacts | Typed channel, format, hash, dependency revisions and known/unknown/stale status |
| Provenance | Provider/version/backend, license reference and observed/inferred/generated origin |

Initial channels are occupancy mask, continuous alpha and foreground RGB/RGBA.
Depth, point tracks/flow, pose, visibility and temporal layer relations follow.
Clean plates, associated shadows/reflections and intrinsic material channels are
optional later extensions. Missing data means unavailable, not zero or verified.
Generated hidden pixels must remain distinguishable from observed source pixels.

Interchange version, package schema version, host API version and model version
are separate concepts. Asset references should be portable; local absolute paths
and temporary service URLs are not sufficient durable asset identities.

## Proposed command and result boundary

Every modifying request identifies its project/shot/layer, expected base revision,
input and constraint revisions, and operation ID. Application validates these
before dispatch and again before commit. Providers return artifacts and provenance
without owning Project state. Cancellation or a changed base revision prevents
automatic publication of the result.

An operation ID supports deduplication: a retry of an identical request must not
create a second accepted revision or blindly submit another paid generation.
The same ID with different inputs is rejected. Ambiguous external completion is
reconciled using the provider's job ID before resubmission.

Start interchange with immutable snapshots and explicit import/relink. A return
edit includes its base revision. Divergent edits produce a conflict for review;
they do not overwrite the newer asset. Use one application owner for a writable
package and reuse package leases. Live shared-file editing is not the first target.

## Delivery sequence

| Priority / slice | Deliverable | Acceptance evidence |
| --- | --- | --- |
| P0 / A — reproducible extraction | Persist a typed per-layer extraction recipe and record effective recipe on new renders | Save/reopen restores settings; older projects load with explicit legacy semantics; historical renders retain their original provenance |
| P1 / B — application boundary | Extract one existing extraction operation from controller orchestration into a Qt-free service used by the current UI | UI and headless calls share validation; cancellation/stale results cannot mutate the wrong layer; no duplicate workflow |
| P1 / C — artist workflow | Explicit active-layer addressing, correction/recompute and meaningful evidence/conflict reporting | Two layers keep independent identity/results; correction invalidates only dependent results; save/reopen preserves edits |
| P1 / D — quality release gate | Approved shot corpus and comparative provider evaluation | Matte boundary/temporal errors, identity loss, correction effort, memory and runtime reported on target hardware |
| P2 / E — suite exchange | Versioned snapshot export/import and NOVA VFX adapter | Round trip preserves IDs, timing, color, recipes and artist edits; stale base creates a conflict; standalone runs without suite |
| P2 / F — optional orchestration | External agents, remote GPU and generation providers | Same application checks, bounded jobs and traceable derivatives; unavailable service leaves local authoring usable |

Quality evaluation can proceed alongside slices A–C. Do not postpone actual
footage checks until an extensive architecture rewrite is complete. Standalone
release requires a documented supported scope and measured quality for that scope;
advanced channels and NOVA VFX transport are not prerequisites.

## Slice A implementation — 2026-09-28

Implemented the initial typed recipe and per-render record in video Schema 1.2.
Recipes preserve mode, unknown-region radius, refinement strength and known-region
preservation; recipe version 1 defines the remaining fixed extraction defaults.
Save/reopen restores these settings and the Alpha selector. New render records
distinguish direct mask RGBA composition from background-removal/matting providers.
Provider version/backend and an available model fingerprint are recorded without
putting a machine-specific model path in the typed record.

Schema 0.9/1.0/1.1 load through migration. Historical renders retain a null record
(unknown), rather than invented provenance. Saving writes 1.2, which older app
versions cannot read. Object Workflow Schema 2.0 is unchanged.

Recipe edits are blocked while jobs run, roll back on failed saves unless recovery
has committed state, and are checked again before render publication. Historical
render records are immutable snapshots, independent of subsequent recipe edits.

Remaining limits: no parameter sliders were added; the controller API supports the
three matting parameters. Model weights are not packaged or pinned by the recipe,
and a missing fingerprint remains unknown. This is not yet complete cross-machine
reproducibility or the proposed suite interchange contract.

### Slice A acceptance scope

Audit the effective inputs of all three existing alpha modes and define a typed
recipe containing reproducibility-relevant settings. Store requested settings on
the layer and an immutable effective snapshot on each newly created render.
Domain types must not import runtime adapters. Resolve model paths outside Domain;
store durable identity/hash rather than credentials or a machine-specific path.

Keep legacy projects readable. An old render whose recipe was never recorded
must be labelled unknown/legacy, not assigned invented settings. Specify whether
the new fields require a schema migration after examining current serialization
and old-reader behavior. Preserve historical renders when a recipe changes.

Required focused checks:

1. Save/reopen restores the selected extraction mode and supported parameters.
2. Legacy fixtures load and legacy render provenance stays explicitly unknown.
3. A recipe edit during an in-flight job prevents stale publication.
4. A new render records the effective recipe used, even after later setting edits.
5. A missing model preserves the recipe and gives an actionable unavailable state.

This slice does not require merging the video schema and 2.0 or shipping a remote server.

## Slice B initial computation boundary — 2026-09-28

`app/alpha_clip_service.py` now owns the existing background-removal clip loop:
ordered full-range mask coverage, per-frame recipe application, provider consistency,
output shape checks, cancellation checkpoints and typed render provenance. The
current desktop controller calls this same service. It does not copy or replace
the underlying matting algorithms.

`AlphaClipRequest` snapshots the recipe and ordered frame/mask references.
`extract_alpha_clip` accepts an extraction service plus frame reader, mask reader,
staging writer, cancellation and progress callbacks. It returns an `AlphaClipResult`
proposal; it receives neither a Project nor a Qt object and cannot commit a project.
Callbacks must write only to unpublished staging. On any failure, the caller must
discard the whole staging transaction, including earlier successful frames.

The desktop controller still owns readiness/artist confirmation, decoding and color
policy, package leases, staging cleanup, revision/state checks and atomic publication.
Its existing stale-result guards are unchanged. The service alone is **not** a safe
headless project-writing API; a future host entry point must implement those same
application-owner checks before accepting and publishing a proposal.

Package-level Object Workflow/adapter exports now resolve lazily, preserving public
names while avoiding unrelated Qt image-codec initialization on matting imports.
A subprocess test blocks all PySide/PyQt imports and executes real color-affinity
matting through the new service. Additional tests cover cancellation before/after
provider execution and staging, missing/reordered masks, provider changes, malformed
output and sink failures; desktop render and stale-result regressions cover reuse.

Remaining B scope: move the validated project-operation envelope behind a shared
UI/headless entry point; direct mask composition and single-frame preview are still
separate existing paths. Multi-layer addressing, NOVA VFX transport and a public
command protocol are not implemented by this change.

### Shared pre-publication validation

`app/render_commit_validation.py` now provides a read-only, Qt-free validation
function with stable problem codes. Both desktop render producers (direct-mask
and background-removal/matting) carry their requested frame range to the existing
commit owner. Before moving staging into a version directory, that owner calls
the common validator to check shot/layer identity, source layer version, recipe,
range, ordered/complete frame coverage and unique relative image references.
Invalid results are discarded using the existing staging lease cleanup.

The validator accepts an explicitly selected live layer belonging to the shot;
it does not hard-code the first layer. The desktop selection still does. Older
internal job outputs with no recorded range retain ordered partial-range support;
both current production job constructors always supply the range. This legacy
compatibility must not become the default for a future public host command.

The outer full-project/session stale check, cancellation handling, package lock,
file/hash checks, rollback and atomic save remain with the controller. Validation
alone neither acquires those locks nor grants publication authority. A public
headless project-writing entry point and shared dispatch/readiness checks remain
unfinished; this change is the next bounded step, not completion of slice B.

### Shared render-start readiness

`app/render_readiness.py` extracts the background-removal readiness policy into
a Qt-free, read-only gate. Both direct-mask and matting clip starts now use it:
confirmed identity, artist validation, source linkage, in-bounds frame range,
complete ordered mask references and existing mask files are required. The
selected live layer must belong to the shot. Storage existence checks and provider
availability are injected by the application owner; this gate does not create
staging or modify the project. The existing controller readiness method and
`BackgroundRemovalClipReadiness` import remain compatible.

Direct-mask rendering skips the optional matting-provider probe, but no longer
relies on maturity plus a frame count alone: rejected/pending validation or missing
mask files block it too. The existing three validation-record policy is preserved.
No new artist approval is inferred or automatically granted.

Readiness, computation and pre-publication validation now have reusable boundaries.
The project-owning command entry point, scheduling, session snapshot, lease and
transaction orchestration still remain in the controller. A remote API/CLI or NOVA
VFX host must not bypass these remaining ownership checks.

### Project-scoped render preparation

`app/render_operation.py` now exposes `prepare_render_operation`: the application
owner supplies a Project, explicit shot/layer IDs, an in-process session key and
storage/provider probes. It rejects missing/ambiguous targets, derives the selected
layer's mask sources, runs shared readiness, and returns a frozen prepared request.
Both desktop render paths use its fixed source list; matting uses its fixed recipe
and clip request. The public controller source-list method reuses the same resolver.

The request records a conservative hash of the entire Project state plus editing
session/package identity. Mutation during preparation, subsequent artist edits,
project changes or a different session invalidate it. Current render outputs carry
this request to the commit owner, which rechecks it and rejects mismatched result
target/version/range/recipe or frame-to-mask references before moving files. The outer job stale-result guard
and the existing pre-publication frame/path validation remain additional checks.

This hash is an in-memory state guard, **not** a portable revision or media-content
hash. The session key is supplied by the trusted owner, not a remote caller; desktop
uses its live project instance and package path. Even an unrelated project metadata
edit conservatively invalidates a prepared request. Source files changed externally
without domain updates are not detected by this Project-state hash.

The preparation entry point is usable without Qt, but it does not schedule, acquire
locks, decode color-managed footage or publish a package. Current desktop code still
selects the first layer; the shared preparation API can explicitly address others.
No remote transport, paid provider execution, multi-process revision protocol or
standalone headless project-writing command has been added.

### Prepared alpha execution — 2026-09-30

`execute_prepared_alpha` now connects a prepared project-scoped request to the
Qt-free alpha computation service. It checks cancellation and fresh owner-provided
project/session context before and after computation, returning a
`PreparedAlphaResult` that retains the original request alongside the extraction
proposal. Desktop background-removal/matting clip rendering uses this entry point.
Direct mask composition remains a separate execution path.

The owner must serialize project mutations and return live context, not a stale
copy. State checks happen at the execution boundaries, not by hashing the entire
project for every frame; cancellation continues to be checked within frame work.
An edit during execution can therefore leave unpublished staged frames before the
final check rejects the proposal. Engine lifetime, cleanup of the entire staging
transaction, and a final state/lease check at publication remain owner duties.
The service neither commits nor promises atomicity across computation and commit.

Tests cover rejection before provider calls, edits/session changes during work,
cancellation, staging-writer failures and no Project mutation on success. A desktop
integration test changes project state after actual color-matting extraction and
verifies failure without a render entry or retained staging directory. This is a
shared in-process execution seam, not a remote job scheduler or a headless writer.

### Direct-mask execution parity — 2026-09-30

Direct-mask clip rendering now uses `execute_prepared_alpha` too, through the
`FrameExtractor` protocol and `DirectMaskExtractionService`. Its frame loop is no
longer duplicated in ProjectController. Decode/color policy and staging/commit
ownership remain unchanged. Both render paths now check project/session state at
execution boundaries as well as before publication.

Direct composition copies RGB unchanged and preserves every grayscale alpha value;
it must not use the background-removal engine's binary-mask conversion. Its effective
record remains `direct_mask_rgba_v1` with the default direct-composition recipe,
regardless of unused matting parameters retained in the requested recipe. A direct
service rejects matting options instead of silently substituting mask composition.
Frame outputs can carry an explicit effective recipe; regular provider outputs keep
the existing requested-recipe behavior when no override is provided.

Tests cover fractional alpha, straight RGB, source-array immutability, invalid pixel
inputs, mode mismatch, cancellation and staging cleanup after stale project edits
for both direct-mask and color-matting desktop execution. This does not add a new
segmentation model, improve matte quality, or complete external job scheduling.

### Headless render preflight — 2026-09-30

Host API 1.2 adds `HeadlessHostSession.render_preflight(shot_id=..., layer_id=...)`
and a CLI inspection command:

```sh
nova-host-session /path/to/Project.nova render-preflight --shot-id SHOT_UUID --layer-id LAYER_UUID
```

Replace the UUID placeholders with actual project IDs (the existing `status`
command reports the active shot/layer). The JSON response contains `ready`, a
blocking `reason`, target IDs and, on success, a `request` summary with range,
frame count, layer version, recipe and direct-mask/matting execution mode. Exit
codes are 0 for ready, 2 for blocked readiness, and 1 for session/open failures.
Argument syntax errors also use argparse's exit code 2.

The method uses shared render preparation, checks the selected shot's source
fingerprint, mask file existence, provider availability and pending recovery.
It does not infer, decode masks, create staging, save, auto-approve or return an
execution token. A ready result is not a matte-quality or decodability guarantee.
Optional dependencies and original files may still fail during later execution.

Session opening retains existing exclusive lease and interrupted-save recovery
semantics, so the entire command is not guaranteed filesystem-read-only. Close
the desktop project before using this command. Pending user recovery is reported
as blocked, not discarded. Preflight itself does not change project state or its
manifest. Actual headless rendering/scheduling/publication remains unimplemented.

### Optional deep mask preflight — 2026-09-30

Add `--verify-masks` to `render-preflight` (or `verify_masks=True` to the host
method) to check each distinct referenced mask's PNG structure/checksums, source
dimensions and pixel decodability. The Qt-free checker uses Pillow, reads one file
at a time and does not rewrite/normalize pixels. Missing Pillow blocks deep checks
instead of silently degrading them. Existing mask formats accepted by the desktop
decoder are not automatically converted; deep checks specifically require PNG.

JSON now includes `validation.mask_check` (`existence` or `decode`),
`verified_mask_files` (completed unique-file checks, including partial counts on
failure), and `source_metadata_checked`. Both quick and deep preflight also compare
source dimensions, frame count and frame rate with saved metadata, not only the
fingerprint. A corrupt PNG can pass quick existence checks but is rejected by deep
checking; neither result is a semantic mask-quality approval or a durable file lock.
Files modified after checking must still be validated by actual execution.

### Current validation anchors — 2026-09-30

Shared readiness no longer treats a count of three accepted records as sufficient.
The master record must match the current Master frame, and each distinct endpoint
must have exactly one matching backward/forward record. Duplicate roles, stale
endpoint/master positions and artist guidance tied to another Master block render
preparation and host preflight. Existing rejected/pending checks still apply.

When Start or End equals Master, the single accepted master record may satisfy that
endpoint too; duplicate synthetic records are not required. Explicit endpoint records
at that same frame remain supported when unique and valid. This gate does not promote
maturity, approve frames, or repair records automatically. Short-range promotion/UI
flows remain subject to their existing checks; this change only fixes render readiness.

### Render target discovery — 2026-09-30

`HeadlessHostSession.list_render_targets()` and `nova-host-session Project.nova
list-render-targets` expose every layer across all sequences and shots, in saved
order. Each entry includes sequence/shot/layer IDs and names, layer version, range,
Master, stored maturity, recipe and render count. Empty projects return an empty
target list. Duplicate names remain separate entries identified by UUIDs.

Use the selected shot/layer UUIDs with `render-preflight`; discovery does not run
provider probes, read media/masks, save, or assert readiness. The response explicitly
sets `readiness_checked=false`; stored maturity is not evidence of current readiness.
Normal session-opening lock/recovery/media-check behavior still applies before the
listing method runs. This does not enable multiple active layers in the desktop UI
or automatic batch rendering. Tests cover cross-sequence discovery, detached return
metadata, non-first target preflight, CLI handoff and execution without Qt imports.

### In-memory host frame preview — 2026-09-30

`HeadlessHostSession.render_frame_preview(shot_id=..., layer_id=..., frame_number=...)`
now computes an actual single-frame preview for a validated full-range target.
It returns a frozen `HostFramePreview` containing immutable RGBA8 bytes, dimensions,
target/frame IDs and effective extraction provenance. This is a Python host API;
no CLI preview/export command is added yet.

The method runs preflight, validates/decodes the selected grayscale8 PNG mask,
prepares the project-scoped request, and executes a single-frame scoped computation
through the shared execution service. The in-memory sink does not create a file or
SmartLayerRender entry. Project/session changes and cancellation discard the result;
the source fingerprint is inspected again after computation. Engine instances are
closed on success/failure. Session ownership is retained for the synchronous call;
callers should use the supplied cancellation callback to interrupt long inference.

Output policy is explicitly `source_rgb8` and straight alpha: no display look, OCIO
working-space conversion, scene-linear/HDR claim or premultiplication. Non-grayscale8
PNG masks are rejected rather than silently converted. Direct-mask composition and
real local color matting are covered by subprocess tests that block Qt imports.
Missing neural models block rather than trigger a fallback; real neural inference
quality/hardware evaluation is not established by these tests.

This preview requires existing artist validation and cannot serve as an automatic
approval. Normal open-session recovery semantics still apply; the preview method
itself does not save the manifest, publish assets or change render history. Full-clip
headless publication, remote scheduling and NOVA VFX transport remain future work.

### External single-frame preview export — 2026-09-30

`HeadlessHostSession.export_frame_preview(...)` and CLI `preview-frame` publish a
single computed preview to a new external PNG. Target UUIDs and frame are explicit;
the existing validated preview computation and source-RGB8/straight-alpha policy
are reused. JSON metadata includes extraction provenance and
`published_to_project=false`. No SmartLayerRender is registered or manifest saved
by this operation; normal session-opening recovery/locking remains applicable.

Output validation rejects active-package paths, final symlinks, existing files,
non-PNG suffixes and missing parent directories before inference. An external write
lease coordinates cooperating writers. A same-directory temporary PNG is synced
and published using exclusive hard-link creation, then the directory is synced.
Unsupported hard links fail without an overwrite fallback. Post-publication
durability/cleanup failures preserve the output and report an error, not success.
This is not a guarantee against hostile concurrent filesystem namespace changes.

Tests exercise actual pixels, unchanged manifests, CLI export, output rejection,
cancellation, encode failure, publication collisions and post-publication sync
failure. Full-clip headless publication and NOVA VFX transport remain future work.

### Full-range headless Smart Layer render — 2026-10-01

`HeadlessHostSession.render_clip(shot_id=..., layer_id=...)` and CLI `render-clip`
now render every frame in an explicitly selected shot/layer and register a
versioned `SmartLayerRender`. Deep preflight checks source metadata and PNG masks;
the execution path uses the shared prepared alpha operation. Direct mask and
local color matting produce RGBA8 PNGs with typed effective extraction provenance.
PyAV can stream the range through one decoder; custom readers without streaming
fall back to individual frame reads. The output color sidecar identifies decoded
`source_rgb8` with straight alpha, without claiming scene-linear or OCIO output.

Frames are written to an owned staging directory. Before registering a render,
the host checks cancellation, project revision, source fingerprint, frame coverage
and staging ownership, then publishes the directory without replacing an existing
version. It stores frame checksums and saves the project through the existing
recovery-journal transaction. Failures before a journal owns the mutation roll
back the model and remove owned staged/published assets. If the journal owns a
failed save, assets remain for explicit recovery; the operation reports failure.
Neither rendering nor exporting changes artist approval/maturity automatically.

`export-render` and the standalone export API also accept explicit shot/layer
UUIDs, so a nonfirst layer's registered render can be exported. PNG export no
longer loads Qt-only scene dependencies. `list-renders` exposes each selected
target's version and extraction provenance. Tests cover actual pixels and matting,
save/reopen, version allocation, targeted export, CLI, Qt-free subprocess,
streaming decode, stale/cancel/source-change rejection, version collision and
both pre-journal and post-journal save failures. Full remote job orchestration,
suite snapshot exchange, artist correction UX and
measured quality gates remain to be implemented.

The host `render-clip` call now also accepts an optional operation UUID and
expected project revision. Discovery reports the current revision. A published
render stores its operation UUID and a hash of target IDs, layer version, shot
range, recorded source fingerprint, recipe and mask file contents. A retry with
the same UUID and inputs verifies existing frame checksums and returns that
version; changed inputs or an unmatched expected revision block a new render.
Input hashes are checked again just before registration. Historical renders
without these optional fields still load. This is local render retry protection;
remote paid-job reconciliation and universal command idempotency remain future
work. Python hosts can receive per-frame progress and cancel the synchronous
render through supplied callbacks.

The existing frame-correction transition now updates the corrected frame's
temporal mask reference and mask confidence, records its artist evidence ID,
and invalidates only that frame's active extraction preview. Versioned renders
remain historical. A correction still requires explicit revalidation before a
new render; an end-to-end regression checks the corrected alpha in the next
version while the previous version and unaffected frame retain their pixels.
Deep host preflight also requires grayscale8 PNG masks, matching execution.

### Local NOVA VFX compatibility inspection — 2026-10-01

Read-only inspection of `/Users/juwon.lee/Desktop/nova-ai-vfx` found a distinct
project format: that app saves one JSON **file** with a `.nova` suffix and
`version: 1`, while NOVA Layer saves a `.nova` **directory** with `manifest.json`
and video Schema 1.2. The VFX app's `project_snapshot()` stores `vfx_layers` as
click coordinates and selection settings; its `apply_project()` restores those
settings. These entries are not NOVA Layer SmartLayer identities, alpha frames,
typed evidence or render revisions. No file in the VFX project was modified.

The Layer host now rejects a single-file `.nova` with a specific format message
before taking a project lock. Versioned PNG export is an available media handoff,
but the apps do not yet share editable Smart Layer data. A suite adapter should
carry explicit project/shot/layer IDs, source timing, color policy, revisions,
artist decisions and asset hashes through a separate versioned interchange
contract; it should not overwrite either application's existing `.nova` schema.

The first outbound interchange slice is implemented as a separate version 1
`.nova-layer-snapshot` directory. `export-snapshot` selects a shot/layer by UUID,
copies its typed editable layer and every referenced package asset into a new
external bundle, and records source fingerprint, timing, project revision and
per-asset SHA-256. It does not copy external source footage and marks relink as
required. Publication uses an owned staging directory and no-replace rename;
an existing destination remains untouched. `inspect-snapshot` validates the
version, typed layer references and asset hashes without importing or mutating
a project. Incoming `snapshot-import-preflight` checks project/sequence/shot/layer
identity, source metadata, base revision, immutable history, review status and
asset collisions. `import-snapshot` then copies verified new assets to managed
paths without replacement and saves the incoming layer version; pre-journal
failure rolls back copied assets and the in-memory edit, while a committed
recovery journal is preserved. Tests cover round-trip inspection and import,
tampering, collision, stale state, durability and save failures, and CLI use.
Corrected masks require matching temporal sources and invalidated old previews;
changed validation results cannot arrive pre-approved.
The NOVA VFX-side adapter and shared cross-product UI remain unimplemented.
The Layer-side `inspect-vfx-delivery` command now exposes a read-only, verified
render descriptor with stable identity, source timing/fingerprint, ordered RGBA
and mask references/hashes, a snapshot-manifest hash, effective extraction
provenance and explicit
source-RGB8/straight-alpha semantics. It does not reinterpret VFX's legacy
click layers or claim that the VFX app consumes the descriptor yet.

For the quality gate, the approved-footage benchmark now measures boundary F1
alongside IoU and can enforce per-case or suite boundary thresholds. Optional
boundary settings are review-contract-bound without invalidating older IoU-only
approvals. Comparative reports now block missing or regressed baseline boundary
measurements and require the same reviewed reference contract and pixel
tolerance and metric version, while IoU-only baselines remain valid. Baseline
comparisons also reject a changed recorded reference contract for IoU-only
cases; older baselines without that field remain legacy comparisons without
verified reference equivalence. Baseline promotion and activation now hold an
exclusive registry lease, synchronize publication, avoid replacing foreign
snapshots, and reject broken history or symlinked snapshots. No approved,
quality-qualified shot corpus is present, so this is measurement infrastructure,
not a claim of production matte quality; temporal identity, correction effort
and target-hardware memory remain unmeasured.

## Changed-source relink invalidation — 2026-10-06

Video Schema 1.3 adds a typed `media_changed_requires_new_hypothesis` decision.
When an artist explicitly accepts a relink whose source fingerprint differs,
the application revokes active object confirmation and validation for every
Smart Layer in that Shot. Active propagation, pose corrections and previews are
cleared, and the layer revision advances. Historical evidence and versioned
renders remain available but cannot be promoted as if they belonged to the new
source. Artist guidance remains editable and a new hypothesis must be reviewed.
Relinking content with the same fingerprint preserves approval. The 1.2→1.3
migration preserves layer data; old packages remain readable, while files saved
by the new app are not backward-readable by a 1.2-only app. Snapshot inspection
accepts both 1.2 and 1.3 source project metadata. This is state safety, not
automatic subject matching or matte-quality approval.
Host API 1.3 additionally reports `requires_new_hypothesis` from a relink;
host API and package schema versions remain separate contracts.

The relink check also compares frame geometry, count, rate, and known decode
metadata even when the fingerprint is unchanged. A metadata-only mismatch now
requires the same explicit acceptance and layer re-review; the host result
distinguishes it with `accepted_changed_metadata`. Legacy unknown time-base
and pixel-format defaults do not by themselves trigger a mismatch.
Host preview/render operations recheck this identity after computation and before
render registration; an idempotent render retry also verifies the current source
before returning an existing result.

## Technology evaluation and agents

Use the existing SAM2, depth and matting implementations as baselines. Investigate
preview, temporal, alpha and geometry alternatives behind replaceable providers.
For each candidate record source/commit, code and weight licenses, dependencies,
target hardware, integration effort, measured results and adoption decision.
The prior research list is a candidate list, not an approval to redistribute models
or a claim of Mac compatibility. Recheck upstream facts before implementation.

Codex/Claude can assist development, evaluation reports and proposed job plans.
Higgsfield or other generation APIs can provide optional derivative assets.
Neither an agent's prose nor a generated image is ground truth for a matte.
Optional service execution may be configured by the standalone app as well as
NOVA VFX; the common application boundary enforces the same data semantics.
