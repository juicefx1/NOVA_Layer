"""Read-only render proposal validation shared by UI and future host owners.

This is not publication authority. The owner must also check the project/session
snapshot, cancellation, staging ownership, file integrity and package lease, then
publish atomically. No filesystem operation or Project mutation happens here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath
from uuid import UUID

from nova_layer.domain.models import AlphaExtractionRecipe, ExtractionPreview, Shot, SmartLayer


@dataclass(frozen=True, slots=True)
class RenderCommitProblem:
    code: str
    message: str


def validate_render_commit(
    *,
    shot: Shot,
    layer: SmartLayer,
    shot_id: UUID,
    layer_id: UUID,
    layer_version: int,
    requested_recipe: AlphaExtractionRecipe | None,
    frames: Sequence[ExtractionPreview],
    frame_range: tuple[int, int] | None,
) -> RenderCommitProblem | None:
    if (
        shot.id != shot_id or layer.id != layer_id or layer.version != layer_version
        or not any(item is layer for item in shot.smart_layers)
    ):
        return RenderCommitProblem(
            "TARGET_CHANGED", "Smart Layer changed during rendering; staged output discarded.",
        )
    if requested_recipe is not None and layer.alpha_extraction_recipe != requested_recipe:
        return RenderCommitProblem(
            "RECIPE_CHANGED", "Extraction recipe changed during rendering; output discarded.",
        )
    if frame_range is not None and frame_range != (shot.range_start, shot.range_end):
        return RenderCommitProblem("RANGE_CHANGED", "Shot range changed during rendering.")
    if not frames:
        return RenderCommitProblem("EMPTY_RENDER", "Render job produced no frame assets.")
    numbers = [item.frame_number for item in frames]
    if (
        numbers != sorted(set(numbers))
        or numbers[0] < shot.range_start or numbers[-1] > shot.range_end
        or (frame_range is not None and (
            len(numbers) != frame_range[1] - frame_range[0] + 1
            or any(n != frame_range[0] + i for i, n in enumerate(numbers))
        ))
    ):
        return RenderCommitProblem(
            "INVALID_FRAME_COVERAGE", "Render frames do not match the requested shot range.",
        )
    references: set[str] = set()
    for item in frames:
        reference = item.image_reference
        path = PurePosixPath(reference)
        if (
            not reference or path.is_absolute() or "\\" in reference or ":" in reference
            or any(part in ("", ".", "..") for part in reference.split("/"))
            or reference in references
        ):
            return RenderCommitProblem(
                "INVALID_ASSET_REFERENCE", "Render image references must be unique staging paths.",
            )
        references.add(reference)
    return None
