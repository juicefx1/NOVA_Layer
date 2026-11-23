# Nova Studio reuse audit

Date: 2026-09-21

## Result

`/Users/juwon.lee/Desktop/Nova_studio` contains design material, not a reusable
implementation. The audited tree contains 109 Markdown documents and four UI
images, but no source files, model checkpoints, executable sample, dependency
manifest, test suite, `LICENSE`, or `NOTICE`. No SAM, depth, keying, or matting
code was copied into NOVA Layer.

This distinction is intentional: a design requirement can be traced into the
current product, while source or model artefacts without an identified licence
must not be bundled or represented as an imported implementation.

## Reused product requirements

| Nova Studio requirement | NOVA Layer implementation | Acceptance evidence |
|---|---|---|
| Depth is a supporting spatial cue, not object identity or a final matte. | `02_Source/src/nova_layer/app/depth_region.py` creates a seed-connected coarse prior. `02_Source/src/nova_layer/app/depth_guidance.py` converts it to ordinary positive/negative points and a box; it never supplies the depth mask as a SAM result. | `02_Source/tests/test_project_controller_one_click_proposal.py` verifies that depth assistance becomes prompts and is not directly accepted as a mask. |
| A single evidence source must not silently decide the production object. | The controller combines artist guidance, optional depth guidance, and SAM into a reviewable hypothesis. The depth tolerance guards warn instead of silently expanding a candidate. | `02_Source/tests/test_project_controller_depth_guidance.py` and `02_Source/tests/test_depth_guidance_extension.py` cover prompt ownership, extension, and preservation of manual exclusions. |
| An inferred object remains a candidate until an artist confirms it. | Hypothesis and confirmed-object state remain separate; one-click generation stops at review. | `02_Source/tests/test_project_controller_one_click_proposal.py` covers the no-auto-accept contract. |
| Production extraction needs a refinement stage beyond the coarse object mask. | The Object Workflow performs confirmed-mask extraction with trimap/morphology and optional neural matting rather than treating the first SAM mask as final VFX alpha. | `02_Source/tests/test_object_workflow_matting.py` and `02_Source/tests/test_object_workflow_neural_matting.py` cover the refinement boundary. |

The source requirements are primarily documented in:

- `Nova_studio/00_Project/Products/Product_001_NOVA_Layer/04_Scene_Representation/03_Geometry_Representation/02_Depth_Representation.md`
- `Nova_studio/00_Project/Products/Product_001_NOVA_Layer/05_Observation/02_Depth_Observation.md`
- `Nova_studio/00_Project/Products/Product_001_NOVA_Layer/06_Evidence/02_Depth_Evidence.md`
- `Nova_studio/00_Project/Products/Product_001_NOVA_Layer/06_Evidence/11_Background_Difference_Evidence.md`
- `Nova_studio/00_Project/Products/Product_001_NOVA_Layer/09_Production_Operations/01_Object_Extraction.md`
- `Nova_studio/00_Project/Products/Product_001_NOVA_Layer/09_Production_Operations/05_Roto.md`

## Selection-quality change applied in this pass

The three production SAM 2 entry points now enable the upstream SAM 2 model's
postprocessing by default while retaining an explicit opt-out:

- image hypothesis adapter;
- video propagation adapter;
- Object Workflow core-inference adapter.

The setting is recorded in capability/provider provenance as
`model_postprocessing`. For the pinned SAM 2 implementation this enables its
stability-based dynamic multimask fallback; the video builder also enables its
small-hole cleanup. This is a reversible quality setting, not a claim that the
missing Nova Studio algorithm was imported. Human-reviewed reference masks and
an accuracy-based A/B validation are still needed before the setting can be
described as production-proven.

## Deliberately not imported

- Background-difference fusion remains a future evidence source. It requires an
  explicit clean-plate input, alignment validation, and lighting/shadow handling;
  silently treating RGB difference as foreground would violate the source design.
- A depth mask is not intersected with the SAM mask. One object may span multiple
  depths, and several objects may share a depth band.
- No external checkpoint is bundled. Any future SAM, depth, or matting weight must
  have a recorded licence, identity/hash, source, and compatible redistribution
  terms before packaging.

## 2026-09-22: same-frame SAM 2 postprocessing comparison

The reproducible diagnostic runner is
`02_Source/src/nova_layer/sam2_postprocessing_ab.py`. It fixes one source video,
checkpoint, frame list, point set, and box while running the current SAM 2 image
adapter once with model postprocessing disabled and once with it enabled. Each
run creates a unique result directory; it does not change a `.nova` project or
overwrite an earlier comparison.

The first local run used the existing 720p `yukjo_composite` clip, its local
SAM 2.1 Tiny checkpoint, MPS, frames 0/60/208, and the five positive points and
broad box from the historical car-silhouette experiment. The exact paths,
SHA-256 hashes, settings, timings, masks, and contact sheet are in
`07_Build/sam2_postprocessing_ab_20260922/sam2_ab_20260922T092936Z_47ee98e7/`.

All three frames had OFF/ON mask agreement IoU **1.0000** and **zero changed
pixels**. Selected coverage was 802,488 pixels (87.1%) at frame 0, 826,561
pixels (89.7%) at frame 60, and 866,970 pixels (94.1%) at frame 208.

This IoU is **agreement between two outputs**, not accuracy against an approved
foreground mask. The project has no human-approved real-footage ground-truth
manifest; the existing 209-frame alpha sequence was generated by a difference
procedure and is not independent truth. The first inference timings include
lazy model loading and cannot be used as a fair performance comparison.

The result narrows the present sample's issue: enabling official model
postprocessing did not change these three masks. The broad five-point/near-full
frame box yields very large foreground regions, so the next quality experiment
should compare artist-reviewed prompt/depth-guidance variants and all SAM
candidates against human-reviewed reference masks. Do not add an automatic
area cutoff or claim an accuracy gain from this diagnostic alone: close-ups can
legitimately fill most of a frame.

## 2026-09-23: candidate preservation and exclusion-prompt diagnostic

The legacy image adapter now exposes a typed `SegmentationCandidateSet` that
preserves every SAM runtime candidate, its original index and score, while its
existing `predict()` API still returns the same highest-score mask and legacy
asset reference. The diagnostic report schema is now version 2 and saves every
OFF/ON candidate, per-candidate coverage and a candidate contact sheet. This is
diagnostic plumbing only; it does not rank by area, auto-confirm, or mutate a
`.nova` project. Object Workflow already had a separate all-candidate review
path, so this closes the visibility gap without a large controller/UI refactor.

Two MPS runs used frame 0, the same source/checkpoint/full bounding box, and
different point guidance:

- The historical five-positive-point prompt selected runtime candidate 0 at
  score **0.9346** and **87.08%** coverage. Its other candidates covered
  17.66% and 33.85%.
- The historical foreground/background prompt added five background exclusion
  points and moved score selection to runtime candidate 2 at score **0.8511**
  and **66.47%** coverage. Its other candidates covered 88.04% and 19.72%.

Every corresponding OFF/ON candidate remained identical, not only the selected
candidate. The exclusion points therefore affected candidate generation and
score ordering; model postprocessing still did not affect this sample. Visual
inspection shows less sky/exterior background in the selected exclusion-prompt
mask, but there is no independently authored approved reference, so the 20.61
percentage-point coverage reduction is not an accuracy claim.

The reports and masks are in:

- `07_Build/sam2_prompt_candidates_20260923/sam2_ab_20260923T082825Z_c1361ed8/`
  (historical positive-only prompt);
- `07_Build/sam2_prompt_candidates_20260923/sam2_ab_20260923T082747Z_995712f3/`
  (positive plus background-exclusion prompt).

The depth-guidance generator also no longer places automatic negative points
inside its own final padded bounding box. It derives both outputs from the same
pixel box, uses a remaining one-pixel outside gap when necessary, and omits a
geometrically impossible side at a frame edge. Manual exclusions and the
artist-confirmation boundary are unchanged.

Benchmark review pages call unapproved inputs `Reference candidate` and
qualified approved inputs `Approved benchmark reference`. Approval alone no
longer enables official quality measurement or proves independent human
authorship; the stricter contract below makes that distinction executable.

## 2026-09-27: qualified references and reference-backed diagnostics

Segmentation reference authorship now uses three typed values:
`independent_human_authored`, `model_seeded_human_corrected`, and
`model_seeded_review_only`. Only the first two qualify for official quality
measurement. The review-only value and legacy records remain available for
visual inspection, but the permissive visual-review path cannot be supplied to
`run_benchmark()` as quality evidence.

Approved quality references now carry three distinct integrity bindings: the
reference-mask SHA-256, a canonical reference-contract SHA-256, and the chained
review-record SHA-256. The contract binds the case and media locator, media
fingerprint, frame, mask locator/digest, normalized point and box guidance,
minimum IoU, annotation source, and declared authorship. A later edit to any
bound field invalidates quality use instead of silently changing the experiment.

The next experiment is implemented as the read-only module below:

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

It saves all candidates and reports the model-score-selected candidate against
the reference-best post-hoc diagnostic oracle, selection regret, and all-pairs
mask agreement. It does not turn that oracle into a product selection, enforce a
quality gate, or read/write project state. Full preflight occurs before output
creation and covers the strict manifest/contract, source fingerprint and frame,
dimensions, binary `0/255` reference, prompt validity, checkpoint, and exclusion
of both lexical and resolved paths inside `.nova`. A unique run snapshots the
source/reference artifacts and hashes; `INCOMPLETE.json` remains on failure and
the final report is atomically replaced before the marker is removed.

There is no approved, quality-qualified segmentation reference in this
repository yet. Therefore the runner has no accuracy result, and none of the
earlier coverage/agreement observations are upgraded into an accuracy claim.

TODO: define an explicit append-only migration and re-approval path for legacy
approved segmentation histories before reuse. The current implementation does
not upgrade them or imply that they already satisfy this contract.
