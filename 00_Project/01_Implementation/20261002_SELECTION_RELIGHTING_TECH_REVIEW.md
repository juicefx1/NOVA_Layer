# Selection and Relighting Technology Review

Date: 2026-10-02
Status: Candidate assessment, not a production-quality claim

## Product fit

NOVA Layer remains a standalone Smart Layer authoring tool. Alpha and foreground
are current outputs; relighting data is a future Smart Layer channel. NOVA VFX
may later orchestrate relighting using Layer's reviewed identity, masks, alpha,
depth and provenance. Generated lighting must remain a derivative, never replace
observed source pixels or silently become an artist-approved matte.

## Selection and edge refinement

Adobe's current [After Effects Object Matte documentation](https://helpx.adobe.com/after-effects/desktop/roto-brush-and-refine-matte/roto-brush/object-matte.html)
describes click/marquee selection, quick selection, additive/subtractive brush,
refine edge, temporal propagation, review and freeze. This is a workflow reference,
not a reusable Adobe model or API. NOVA Layer already has click selection, a
region tool, include/exclude guidance, SAM2 propagation, artist validation, and
color/neural matting. It does not yet have equivalent live brush feedback or a
hair-specific edge model; do not call those features implemented.

Adopted now: expose the existing per-layer matte-edge recipe controls in the
Advanced > Alpha UI. Edge region, refinement strength and known-region
preservation are saved through the existing application owner. They affect new
color/neural matting previews and renders, not historical renders or mask-refine
mode. This is artist control over an existing algorithm, not an Object Matte
quality equivalence claim.

The existing Include/Exclude tool now also accepts a drag gesture, sampled into
at most 64 spaced artist-guidance points per gesture. The starting point is
saved on press and the completed point list is saved on release; a failed
initial save cancels the gesture. It reuses the existing Generate/review path. This is not
Adobe-style live mask painting: no mask pixels change until a new proposal is
generated and reviewed.
Switching tools mid-drag saves the sampled points; if that save fails, the viewer
returns to the last committed guidance.
Short deliberate drags also keep their endpoint when regular prompt spacing
would otherwise leave only the starting point; one-pixel UI jitter stays a click.

Temporal review guard: SAM2 propagation confidence now records adjacent-mask
IoU. If two nonempty consecutive masks overlap by less than 5%, confidence is
capped at 0.40, below the current artist-review threshold. Equal mask area and
confident logits alone no longer hide a complete spatial jump. This is a review
signal, not proof of an identity switch or an automatic rejection: very fast
legitimate motion can also have little overlap. The generated mask is retained
for correction, and approved-footage evaluation is still required.

Read-only sanity check on the existing unapproved engineering outputs (2026-10-02):
the 48-frame and separate 120-/99-frame shot runs had no adjacent-mask IoU
below 0.05 (minimums 0.992, 0.991, 0.963 and 0.958 respectively). The older
220-frame run that crosses a known camera cut had a low of 0.083 at frame 121,
which this deliberately narrow jump rule does **not** flag; the separate shot-cut
guard is responsible for stopping that range before propagation. These masks
have no human-approved reference and cannot establish sensitivity, false-positive
rate or production quality.

Next selection experiment: compare current SAM2 prompts and correction effort
against the [SAM 3.1](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
candidate on approved footage. The [official SAM 3 repository](https://github.com/facebookresearch/sam3)
documents CUDA 12.6 as a prerequisite and gated checkpoints; it is not a
drop-in local Mac provider. Its SAM License and checkpoint terms require
separate product review. No bundled SAM 3 integration is approved by this note.

## Relighting candidates

| Candidate | Opportunity | Constraint / decision |
| --- | --- | --- |
| [Light-A-Video](https://github.com/bcmi/Light-A-Video) | Temporally consistent video relighting; accepts foreground sequences; Apache-2.0 code | Depends on separately licensed pretrained weights and a heavy diffusion stack. Evaluate off-product first; no Mac or redistribution claim. |
| [LiveLight](https://github.com/mayuelala/LiveLight) | Interactive 3D light position/intensity/color and temporal streaming; MIT code | Released requirements target CUDA PyTorch and additional third-party weights. Candidate for an optional remote provider, not the default Mac path. |
| [RelightVid](https://github.com/Aleafy/RelightVid) | Background-conditioned video relighting using a foreground mask sequence | Repository states CC BY-NC-SA 4.0 and CUDA setup. Research comparison only until licensing is resolved. |

Do not apply an image relighter independently to every frame and assume a stable
clip. The [Light-A-Video paper](https://openaccess.thecvf.com/content/ICCV2025/papers/Zhou_Light-A-Video_Training-free_Video_Relighting_via_Progressive_Light_Fusion_ICCV_2025_paper.pdf)
identifies flicker and lighting inconsistency as central video-specific failures.

## Adoption gate

Before a relighting provider is connected: define a typed derivative artifact
(source revision, alpha/depth references, lighting controls, model/weight identity,
color space, generated/observed distinction), verify all code and weight terms,
measure Mac or remote runtime and memory, and test temporal flicker plus source
identity preservation on approved shots. The existing reference-footage quality
gate is still missing; synthetic tests alone cannot establish production quality.

MCP may expose approved application operations later, but it does not improve
selection or relighting quality by itself and is not the priority of this review.
