"""Qt-free alpha clip computation; callers own staging, leases and publication.

The sink must write unpublished artifacts. A returned result is a proposal, not
authorization to commit: the caller must recheck its project/revision snapshot.
On failure/cancellation the caller must discard its entire staging transaction.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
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


@dataclass(frozen=True, slots=True)
class AlphaClipResult:
    frames: tuple[ExtractionPreview, ...]
    alpha_extraction: AlphaExtractionRecord
    diagnostics: dict[str, Any]


def extract_alpha_clip(
    request: AlphaClipRequest,
    service: FrameExtractor,
    *,
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_mask: Callable[[str], NDArray[np.uint8]],
    stage_frame: Callable[[FrameExtractionOutput], str],
    should_cancel: CancelChecker,
    report_progress: ProgressReporter,
) -> AlphaClipResult:
    """Stream outputs to a staging sink without accessing Project or UI state."""
    def check_cancelled() -> None:
        if should_cancel():
            raise VideoExtractionError("CANCELLED", "extraction cancelled")

    frames: list[ExtractionPreview] = []
    record: AlphaExtractionRecord | None = None
    diagnostics: dict[str, Any] = {}
    total = len(request.sources)
    for index, (number, mask_reference) in enumerate(request.sources):
        check_cancelled()
        report_progress(index, total, f"Alpha extraction frame {number}")
        check_cancelled()
        item = FrameExtractionInput(number, read_frame(number), read_mask(mask_reference))
        check_cancelled()
        output = service.extract_frame(
            item, should_cancel=should_cancel, provider_options=recipe_options(request.recipe),
        )
        check_cancelled()
        if (
            output.frame_number != number
            or output.rgba.dtype != np.uint8
            or output.rgba.shape != (*item.rgb.shape[:2], 4)
        ):
            raise VideoExtractionError("INVALID_OUTPUT", "Extraction output does not match input.")
        current_record = extraction_record(
            output.effective_recipe or request.recipe, output.diagnostics,
        )
        if record is not None and record != current_record:
            raise VideoExtractionError(
                "PROVIDER_CHANGED", "Alpha extraction provider changed during rendering.",
            )
        record = current_record
        diagnostics = dict(output.diagnostics)
        reference = stage_frame(output)
        check_cancelled()
        frames.append(ExtractionPreview(
            frame_number=number, image_reference=reference, mask_reference=mask_reference,
        ))
        report_progress(index + 1, total, f"Alpha extraction frame {number} done")
    check_cancelled()
    assert record is not None  # non-empty coverage is validated by the request
    return AlphaClipResult(tuple(frames), record, diagnostics)
