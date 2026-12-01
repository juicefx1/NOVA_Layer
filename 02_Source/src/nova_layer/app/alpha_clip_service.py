"""Qt-free alpha clip computation; callers own staging, leases and publication.

The sink must write unpublished artifacts. A returned result is a proposal, not
authorization to commit: the caller must recheck its project/revision snapshot.
On failure/cancellation the caller must discard its entire staging transaction.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray

from nova_layer.app.alpha_extraction import extraction_record, recipe_options
from nova_layer.app.video_extraction_service import (
    CancelChecker,
    FrameExtractionInput,
    FrameExtractionOutput,
    FrameExtractor,
    ProgressReporter,
    VideoExtractionError,
)
from nova_layer.burnin import (
    BURNIN_VERSION,
    BurninBox,
    active_boxes,
    clean_mask,
    detect_burnin_boxes,
    sample_frames,
)
from nova_layer.domain.models import (
    AlphaExtractionRecipe,
    AlphaExtractionRecord,
    ExtractionPreview,
)


@dataclass(frozen=True, slots=True)
class AlphaClipRequest:
    frame_start: int
    frame_end: int
    sources: tuple[tuple[int, str], ...]
    recipe: AlphaExtractionRecipe

    def __post_init__(self) -> None:
        # Snapshot even when a caller supplies a mutable sequence at runtime.
        object.__setattr__(self, "sources", tuple((n, ref) for n, ref in self.sources))
        object.__setattr__(self, "recipe", AlphaExtractionRecipe.model_validate(
            self.recipe.model_dump(),
        ))
        if (
            self.frame_start < 0
            or self.frame_end < self.frame_start
            or len(self.sources) != self.frame_end - self.frame_start + 1
            or any(n != self.frame_start + i or not ref
                   for i, (n, ref) in enumerate(self.sources))
        ):
            raise VideoExtractionError(
                "INVALID_FRAME_COVERAGE",
                "Alpha extraction requires one ordered mask per frame in the selected range.",
            )


def create_alpha_smoother(setting: str) -> Any | None:
    """Streaming temporal smoother for a recipe ``temporal_smoothing`` value, or None."""
    if setting == "off":
        return None
    from nova_layer.temporal_smoothing import SMOOTHING_PRESETS, StreamingAlphaSmoother
    from nova_layer.temporal_stability import TemporalStabilityError

    if setting not in SMOOTHING_PRESETS:
        raise VideoExtractionError(
            "INVALID_RECIPE", f"Unknown temporal smoothing setting: {setting!r}.",
        )
    strength, tau = SMOOTHING_PRESETS[setting]
    try:
        return StreamingAlphaSmoother(strength=strength, tau=tau)
    except TemporalStabilityError as exc:
        raise VideoExtractionError("TEMPORAL_SMOOTHING_UNAVAILABLE", str(exc)) from exc


def _temporal_diagnostics(setting: str, smoother: Any) -> dict[str, Any]:
    from nova_layer.temporal_smoothing import (
        ALGORITHM_ID,
        SMOOTHING_PRESETS,
        summarize_stats,
    )

    strength, tau = SMOOTHING_PRESETS[setting]
    return {
        "algorithm": ALGORITHM_ID, "preset": setting, "strength": strength, "tau": tau,
        "flow": "opencv_dis_medium",
        **summarize_stats(smoother.stats),
    }


@dataclass(frozen=True, slots=True)
class AlphaClipResult:
    frames: tuple[ExtractionPreview, ...]
    alpha_extraction: AlphaExtractionRecord
    diagnostics: dict[str, Any]


def _mask_bool(mask: NDArray[np.uint8]) -> NDArray[np.bool_]:
    grey = mask if mask.ndim == 2 else mask[..., 0]
    return np.asarray(grey) > 127


def _create_prior(
    request: AlphaClipRequest,
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_mask: Callable[[str], NDArray[np.uint8]],
    check_cancelled: Callable[[], None],
) -> Any:
    """Research prior for the clip (non-commercial models; opt-in via environment)."""
    from nova_layer.research.clip_prior import create_research_prior
    from nova_layer.research.licensing import ResearchModelDisabled
    from nova_layer.research.video_prior import PriorUnavailable

    references = dict(request.sources)
    check_cancelled()
    try:
        return create_research_prior(
            request.recipe.research_prior,
            frame_numbers=[number for number, _ in request.sources],
            read_frame=read_frame,
            read_mask=lambda number: _mask_bool(read_mask(references[number])),
        )
    except ResearchModelDisabled as exc:
        raise VideoExtractionError("RESEARCH_MODEL_DISABLED", str(exc)) from exc
    except PriorUnavailable as exc:
        raise VideoExtractionError("RESEARCH_MODEL_UNAVAILABLE", str(exc)) from exc


def _fuse_prior(
    prior: Any, item: FrameExtractionInput, output: FrameExtractionOutput,
) -> FrameExtractionOutput:
    from nova_layer.research.clip_prior import fuse_frame_alpha
    from nova_layer.research.video_prior import PriorUnavailable

    try:
        prior_alpha = prior.push(item.frame_number, item.rgb, _mask_bool(item.mask))
    except PriorUnavailable as exc:
        raise VideoExtractionError("RESEARCH_MODEL_UNAVAILABLE", str(exc)) from exc
    rgba = fuse_frame_alpha(prior_alpha, output.rgba, dict(output.diagnostics))
    return replace(output, rgba=rgba)


def _create_person_parts(
    request: AlphaClipRequest,
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_mask: Callable[[str], NDArray[np.uint8]],
    check_cancelled: Callable[[], None],
    factory: Callable[..., Any] | None,
) -> Any:
    """Split the confirmed selection into people and track each (recipe per_person)."""
    from nova_layer.app.per_person_matting import (
        PerPersonUnavailable,
        create_default_person_parts,
    )

    references = dict(request.sources)
    build = factory or create_default_person_parts
    try:
        return build(
            [number for number, _ in request.sources],
            read_frame=read_frame,
            read_group_mask=lambda number: _mask_bool(read_mask(references[number])),
            check_cancelled=check_cancelled,
        )
    except PerPersonUnavailable as exc:
        raise VideoExtractionError("PER_PERSON_UNAVAILABLE", str(exc)) from exc


def _extract_per_person(
    service: FrameExtractor,
    item: FrameExtractionInput,
    parts: Any,
    *,
    should_cancel: CancelChecker,
    provider_options: dict[str, Any],
) -> FrameExtractionOutput:
    """Matte the selection and each person's part on its own, then merge them.

    Merge = max alpha over the selection's matte and every part's matte, RGB of the strongest
    (per_person_v2). The parts give each person a full-resolution crop (sharper edges); the
    selection's matte keeps whatever no part covers (a person the part tracker lost). Crowd
    benchmark (archive 2026-11-30_exr_linear_truth §17): edge MAE -32 %, full-frame MAE -32 %,
    missed subject pixels -67 % against the selection alone; parts alone lose 25 % full-frame.
    """
    from nova_layer.app.per_person_matting import merge_part_rgba

    group = service.extract_frame(
        item, should_cancel=should_cancel, provider_options=provider_options,
    )
    masks = parts.parts_for(item.frame_number)
    if not masks:  # every part lost on this frame: the selection's matte alone
        return replace(group, diagnostics={**group.diagnostics, "per_person_parts": 0})
    outputs = [group]
    for mask in masks:
        part_mask = mask if item.mask.ndim == 2 else np.repeat(
            mask[..., None], item.mask.shape[2], axis=2,
        )
        outputs.append(service.extract_frame(
            FrameExtractionInput(item.frame_number, item.rgb, part_mask),
            should_cancel=should_cancel, provider_options=provider_options,
        ))
    merged = merge_part_rgba([output.rgba for output in outputs])
    return replace(
        group, rgba=merged, diagnostics={**group.diagnostics, "per_person_parts": len(masks)},
    )


def _detect_burnin(
    request: AlphaClipRequest,
    read_frame: Callable[[int], NDArray[np.uint8]],
    check_cancelled: Callable[[], None],
) -> list[BurninBox]:
    """Burned-in shot info boxes (publish movies), found on frames spread over the clip."""
    numbers = sample_frames([number for number, _ in request.sources])
    frames = []
    for number in numbers:
        check_cancelled()
        frames.append(read_frame(number))
    return detect_burnin_boxes(frames)


def extract_alpha_clip(
    request: AlphaClipRequest,
    service: FrameExtractor,
    *,
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_mask: Callable[[str], NDArray[np.uint8]],
    stage_frame: Callable[[FrameExtractionOutput], str],
    should_cancel: CancelChecker,
    report_progress: ProgressReporter,
    person_parts_factory: Callable[..., Any] | None = None,
) -> AlphaClipResult:
    """Stream outputs to a staging sink without accessing Project or UI state."""
    def check_cancelled() -> None:
        if should_cancel():
            raise VideoExtractionError("CANCELLED", "extraction cancelled")

    frames: list[ExtractionPreview] = []
    record: AlphaExtractionRecord | None = None
    diagnostics: dict[str, Any] = {}
    total = len(request.sources)
    setting = request.recipe.temporal_smoothing
    # With smoothing, each frame is staged one frame late: its next neighbour is needed.
    smoother = create_alpha_smoother(setting)
    pending: dict[int, tuple[FrameExtractionOutput, str]] = {}
    research = request.recipe.research_prior
    prior = None
    if research != "off":
        prior = _create_prior(request, read_frame, read_mask, check_cancelled)
    parts = None
    if request.recipe.matting_subjects == "per_person":
        report_progress(0, total, "Splitting the selection into people and tracking each")
        parts = _create_person_parts(
            request, read_frame, read_mask, check_cancelled, person_parts_factory,
        )

    burnin = _detect_burnin(request, read_frame, check_cancelled)
    burnin_frames: list[int] = []

    def stage(output: FrameExtractionOutput, mask_reference: str) -> None:
        reference = stage_frame(output)
        check_cancelled()
        frames.append(ExtractionPreview(
            frame_number=output.frame_number, image_reference=reference,
            mask_reference=mask_reference,
        ))

    def stage_smoothed(released: list[tuple[int, NDArray[np.float32]]]) -> None:
        for number, alpha in released:
            output, mask_reference = pending.pop(number)
            rgba = output.rgba.copy()
            rgba[..., 3] = np.round(np.clip(alpha, 0.0, 1.0) * 255.0).astype(np.uint8)
            stage(replace(output, rgba=rgba), mask_reference)

    for index, (number, mask_reference) in enumerate(request.sources):
        check_cancelled()
        report_progress(index, total, f"Alpha extraction frame {number}")
        check_cancelled()
        item = FrameExtractionInput(number, read_frame(number), read_mask(mask_reference))
        active = active_boxes(item.rgb, burnin) if burnin else []
        if active:  # burned-in shot info is not the subject: continue the subject through it
            item = replace(item, mask=clean_mask(item.mask, active))
            burnin_frames.append(number)
        check_cancelled()
        if parts is None:
            output = service.extract_frame(
                item, should_cancel=should_cancel, provider_options=recipe_options(request.recipe),
            )
        else:
            output = _extract_per_person(
                service, item, parts, should_cancel=should_cancel,
                provider_options=recipe_options(request.recipe),
            )
        check_cancelled()
        if active and output.rgba.shape == (*item.rgb.shape[:2], 4):
            rgba = output.rgba.copy()
            rgba[..., 3] = clean_mask(rgba[..., 3], active)
            output = replace(output, rgba=rgba)
        if prior is not None and output.rgba.shape == (*item.rgb.shape[:2], 4):
            output = _fuse_prior(prior, item, output)
            check_cancelled()
        if (
            output.frame_number != number
            or output.rgba.dtype != np.uint8
            or output.rgba.shape != (*item.rgb.shape[:2], 4)
        ):
            raise VideoExtractionError("INVALID_OUTPUT", "Extraction output does not match input.")
        effective = (output.effective_recipe or request.recipe).model_copy(
            update={
                "temporal_smoothing": setting, "research_prior": research,
                "matting_subjects": request.recipe.matting_subjects,
            },
        )
        current_record = extraction_record(effective, output.diagnostics)
        if record is not None and record != current_record:
            raise VideoExtractionError(
                "PROVIDER_CHANGED", "Alpha extraction provider changed during rendering.",
            )
        record = current_record
        diagnostics = {k: v for k, v in output.diagnostics.items() if k != "per_person_parts"}
        if smoother is None:
            stage(output, mask_reference)
        else:
            pending[number] = (output, mask_reference)
            stage_smoothed(smoother.push(number, item.rgb, output.rgba[..., 3] / 255.0))
        report_progress(index + 1, total, f"Alpha extraction frame {number} done")
    check_cancelled()
    if smoother is not None:
        stage_smoothed(smoother.finish())
        diagnostics["temporal_smoothing"] = _temporal_diagnostics(setting, smoother)
    if parts is not None:
        diagnostics["per_person"] = dict(parts.diagnostics)
    if burnin:
        diagnostics["burnin"] = {
            "version": BURNIN_VERSION, "boxes": [box.as_dict() for box in burnin],
            "frames": len(burnin_frames),
        }
    if prior is not None:
        from nova_layer.research.clip_prior import prior_diagnostics

        diagnostics["research_prior"] = prior_diagnostics(prior)
        prior.close()
    check_cancelled()
    assert record is not None  # non-empty coverage is validated by the request
    return AlphaClipResult(tuple(frames), record, diagnostics)
