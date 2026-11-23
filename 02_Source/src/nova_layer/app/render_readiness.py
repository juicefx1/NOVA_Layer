"""Shared read-only render readiness gate; providers and storage are injected.

No project mutation, staging creation or Qt imports. The caller owns the session
and must recheck stale state and cancellation before publication.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

from nova_layer.domain.models import MaturityState, Shot, SmartLayer, ValidationState


@dataclass(frozen=True, slots=True)
class BackgroundRemovalClipReadiness:
    ready: bool
    reason: str = ""


def validation_anchor_problem(shot: Shot, layer: SmartLayer) -> str | None:
    """Explain why accepted-frame anchors do not match the current shot."""
    validation_frames = [
        item for item in layer.frame_results
        if item.direction in {"master", "backward", "forward"}
    ]
    if not validation_frames:
        return (
            "Propagation validation is incomplete. Propagate to Range Ends so Start, "
            "Master, and End frames are reviewed."
        )
    expected_anchors = {
        "backward": shot.range_start,
        "master": shot.master_frame,
        "forward": shot.range_end,
    }
    for direction, expected_frame in expected_anchors.items():
        anchors = [item for item in validation_frames if item.direction == direction]
        # A confirmed master can also be the Start/End of a short range. The
        # propagation producer need not invent another record for that frame.
        if not anchors and direction != "master" and expected_frame == shot.master_frame:
            continue
        if len(anchors) != 1 or anchors[0].frame_number != expected_frame:
            return (
                "Propagation validation does not match the current Start/Master/End: "
                f"expected one {direction} record for frame {expected_frame}. "
                "Propagate again and review the current range."
            )
    if layer.artist_intent.master_frame != shot.master_frame:
        return (
            "Artist guidance belongs to a different Master frame. "
            "Update guidance and confirm the object again."
        )
    return None


def check_render_readiness(
    *,
    project_available: bool,
    package_available: bool,
    shot: Shot | None,
    layer: SmartLayer | None,
    sources: Sequence[tuple[int, str]],
    mask_exists: Callable[[str], bool],
    provider_probe: Callable[[], tuple[bool, str]],
) -> BackgroundRemovalClipReadiness:
    if not project_available:
        return BackgroundRemovalClipReadiness(
            False,
            "No active project. Create or open a project before Background Removal.",
        )
    if not package_available:
        return BackgroundRemovalClipReadiness(
            False,
            "Project package path is missing. Re-open the project and try again.",
        )
    if shot is None:
        return BackgroundRemovalClipReadiness(
            False,
            "No active shot. Import media to create a shot before Background Removal.",
        )
    if layer is None:
        return BackgroundRemovalClipReadiness(
            False,
            "No active Smart Layer. Add guidance, generate a hypothesis, and confirm "
            "an object before Background Removal.",
        )
    if not any(item is layer for item in shot.smart_layers):
        return BackgroundRemovalClipReadiness(
            False, "Selected Smart Layer does not belong to shot.",
        )
    if layer.object_identity.confirmed_subject_reference is None:
        return BackgroundRemovalClipReadiness(
            False,
            "No confirmed object mask. Accept the Object Hypothesis before continuing.",
        )
    if layer.object_identity.maturity_state not in {
        MaturityState.CONFIRMED,
        MaturityState.VALIDATED,
        MaturityState.PRODUCTION_READY,
    }:
        return BackgroundRemovalClipReadiness(
            False,
            "Object is not confirmed. Accept the hypothesis, then propagate and validate.",
        )

    # Propagation validation must be complete — never continue after a failed validation.
    anchor_problem = validation_anchor_problem(shot, layer)
    if anchor_problem is not None:
        return BackgroundRemovalClipReadiness(False, anchor_problem)
    validation_frames = [
        item
        for item in layer.frame_results
        if item.direction in {"master", "backward", "forward"}
    ]
    rejected_or_correction = [
        item
        for item in validation_frames
        if item.validation_state
        in {ValidationState.REJECTED, ValidationState.CORRECTION_REQUIRED}
    ]
    if rejected_or_correction:
        frames = ", ".join(str(item.frame_number) for item in rejected_or_correction)
        return BackgroundRemovalClipReadiness(
            False,
            "Propagation validation failed or needs correction on frame(s) "
            f"{frames}. Resolve validation before Process Clip (Background Removal).",
        )
    if not all(item.validation_state == ValidationState.ACCEPTED for item in validation_frames):
        return BackgroundRemovalClipReadiness(
            False,
            "Propagation validation is not complete. Accept Start, Master, and End "
            "in the validation dialog before Process Clip (Background Removal).",
        )
    if layer.object_identity.maturity_state not in {
        MaturityState.VALIDATED,
        MaturityState.PRODUCTION_READY,
    }:
        return BackgroundRemovalClipReadiness(
            False,
            "Smart Layer is not validated. Accept Start, Master, and End before "
            "Process Clip (Background Removal).",
        )

    if shot.range_start > shot.range_end:
        return BackgroundRemovalClipReadiness(
            False,
            f"Invalid shot range {shot.range_start}–{shot.range_end}. "
            "Apply a valid Range Start/End before Background Removal.",
        )
    if shot.media.source_path is None:
        return BackgroundRemovalClipReadiness(
            False,
            "Source media is not linked. Relink the video, then retry.",
        )
    max_frame = shot.media.frame_count - 1
    if shot.range_start < 0 or shot.range_end > max_frame:
        return BackgroundRemovalClipReadiness(
            False,
            f"Shot range {shot.range_start}–{shot.range_end} is outside the media "
            f"(0–{max_frame}). Apply Shot Settings within the clip, then retry.",
        )

    if not sources:
        return BackgroundRemovalClipReadiness(
            False,
            "No mask source collection exists. Propagate the confirmed identity across "
            "the shot range, then validate Start/Master/End.",
        )
    expected_frames = list(range(shot.range_start, shot.range_end + 1))
    by_frame = dict(sources)
    missing = [frame for frame in expected_frames if frame not in by_frame]
    if missing:
        preview = ", ".join(str(frame) for frame in missing[:8])
        more = "" if len(missing) <= 8 else f" (+{len(missing) - 8} more)"
        return BackgroundRemovalClipReadiness(
            False,
            "Mask source collection does not cover the requested frame range "
            f"{shot.range_start}–{shot.range_end}. Missing frame(s): {preview}{more}. "
            "Propagate must produce one usable mask per frame before Process Clip.",
        )
    if [number for number, _ in sources] != expected_frames:
        return BackgroundRemovalClipReadiness(
            False, "Mask sources must contain exactly one ordered entry per requested frame.",
        )
    for result in validation_frames:
        if by_frame[result.frame_number] != result.mask_reference:
            return BackgroundRemovalClipReadiness(
                False,
                f"Frame {result.frame_number} mask source differs from the accepted "
                f"{result.direction} result. Propagate again and review the current range.",
            )
    for frame_number, mask_reference in sources:
        if not mask_exists(mask_reference):
            return BackgroundRemovalClipReadiness(
                False,
                f"Mask file missing for frame {frame_number} ({mask_reference}). "
                "Propagate again, then retry Process Clip.",
            )

    provider_ok, provider_message = provider_probe()
    if not provider_ok:
        return BackgroundRemovalClipReadiness(False, provider_message)

    return BackgroundRemovalClipReadiness(True, provider_message)
