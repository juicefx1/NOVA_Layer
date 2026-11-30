"""Matte a group selection person by person (recipe ``matting_subjects = "per_person"``).

Evidence (research archive 2026-11-30_exr_linear_truth §14-15): with one mask over a group of
people on a real crowd plate, the matting crop is large, every person is matted at low resolution
and the edge erodes; the tracker also drifts. Splitting the group into people, tracking and
matting each separately and merging the mattes lowered edge error against vendor roto by 13 % and
26 % (0.089 -> 0.077, 0.207 -> 0.153).

Steps (Qt-free; the detector and tracker are injected):

1. On the master frame, a person detector (SAM 3.1 text detection via ComfyUI) returns instance
   masks. Instances lying mostly inside the confirmed group mask are kept, clipped to it and made
   disjoint (a smaller instance stays on top: a child in front of an adult). Group parts no person
   covers (a carried bag, a missed person) become extra parts; with no person found the whole
   selection is one part (recorded as ``people: 0``).
2. Each part is tracked over the clip by the temporal-propagation capability (SAM 2.1 by default).
   Every tracked mask is clipped to the confirmed group mask of that frame, dilated a little, so the
   artist's confirmed selection stays the authority.
3. Per frame, each non-empty part is matted on its own; the alphas are merged by maximum and the
   RGB of each pixel comes from the part with the highest alpha there.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from nova_layer.ports.capabilities import VideoFrame

PER_PERSON_VERSION = "per_person_v2"  # v2: the selection's own matte joins the merge
MIN_PART_AREA = 3000  # px; smaller detections and leftovers are noise at 1080p
MIN_INSIDE_SHARE = 0.6  # share of a detected person that must lie inside the group mask
GROUP_MARGIN = 8  # px the tracked part may extend past the confirmed group mask


class PersonDetector(Protocol):
    def detect_people(self, rgb: NDArray[np.uint8]) -> list[NDArray[np.bool_]]: ...

    @property
    def provenance(self) -> dict[str, Any]: ...


class PartTracker(Protocol):
    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
    ) -> list[Any]: ...


class PerPersonUnavailable(RuntimeError):
    """The detector or tracker needed for per-person matting is not available."""


def split_group(
    group: NDArray[np.bool_],
    instances: Sequence[NDArray[np.bool_]],
    *,
    min_area: int = MIN_PART_AREA,
    min_inside: float = MIN_INSIDE_SHARE,
) -> tuple[list[NDArray[np.bool_]], dict[str, Any]]:
    """Disjoint parts covering the group: detected people first, then uncovered leftovers."""
    import cv2

    group = np.asarray(group, bool)
    people: list[NDArray[np.bool_]] = []
    for instance in instances:
        mask = np.asarray(instance, bool)
        area = int(mask.sum())
        if mask.shape != group.shape or area < min_area:
            continue
        if float((mask & group).sum()) / area >= min_inside:
            people.append(mask & group)
    owner = np.full(group.shape, -1, np.int32)
    for index in sorted(range(len(people)), key=lambda i: -int(people[i].sum())):
        owner[people[index]] = index  # smaller instances are written last, so they stay on top
    leftover = cv2.morphologyEx(
        (group & (owner < 0)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
    )
    count, labels, stats, _ = cv2.connectedComponentsWithStats(leftover, connectivity=8)
    extra = 0
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= min_area:
            owner[labels == label] = len(people) + extra
            extra += 1
    parts = [owner == index for index in range(len(people) + extra)]
    parts = [part for part in parts if part.any()]
    covered = owner >= 0
    total = max(int(group.sum()), 1)
    info = {
        "people": len(people),
        "leftover_parts": extra,
        "group_coverage": round(float((covered & group).sum()) / total, 4),
    }
    return parts, info


def merge_part_rgba(outputs: Sequence[NDArray[np.uint8]]) -> NDArray[np.uint8]:
    """Alpha = max over parts; each pixel's RGB comes from the part with the highest alpha."""
    if not outputs:
        raise ValueError("merge_part_rgba needs at least one part")
    stack = np.stack(outputs)  # parts x H x W x 4
    best = np.argmax(stack[..., 3], axis=0)
    merged = np.take_along_axis(stack, best[None, ..., None], axis=0)[0]
    return np.ascontiguousarray(merged)


@dataclass
class PersonParts:
    """Per-frame part masks (uint8 0/255) for each frame of the clip."""

    masks: dict[int, list[NDArray[np.uint8]]]
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def parts_for(self, frame_number: int) -> list[NDArray[np.uint8]]:
        return [mask for mask in self.masks.get(frame_number, []) if mask.any()]


def build_person_parts(
    frame_numbers: Sequence[int],
    *,
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_group_mask: Callable[[int], NDArray[np.bool_]],
    detector: PersonDetector,
    tracker: PartTracker,
    check_cancelled: Callable[[], None] = lambda: None,
) -> PersonParts:
    """Split the group on its largest frame, track every part over the clip, clip to the group."""
    import cv2

    numbers = list(frame_numbers)
    groups = {number: np.asarray(read_group_mask(number), bool) for number in numbers}
    master = max(numbers, key=lambda number: int(groups[number].sum()))
    check_cancelled()
    frames = [VideoFrame(number, read_frame(number)) for number in numbers]
    check_cancelled()
    rgb = next(frame.image for frame in frames if frame.frame_number == master)
    parts, info = split_group(groups[master], detector.detect_people(rgb))
    check_cancelled()
    if not parts:
        raise PerPersonUnavailable("The selection is empty on every frame.")
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * GROUP_MARGIN + 1, 2 * GROUP_MARGIN + 1)
    )
    allowed = {
        number: cv2.dilate(groups[number].astype(np.uint8), kernel) > 0 for number in numbers
    }
    masks: dict[int, list[NDArray[np.uint8]]] = {number: [] for number in numbers}
    empty_frames = 0
    targets = [number for number in numbers if number != master]
    for index, part in enumerate(parts):
        check_cancelled()
        seed = np.where(part, 255, 0).astype(np.uint8)
        tracked = {master: part}
        if targets:
            results = tracker.propagate(
                master_frame=master, target_frames=targets,
                reference_mask=f"per_person_part_{index:02d}",
                reference_mask_data=seed, frames=frames,
            )
            for result in results:
                tracked[int(result.frame_number)] = np.asarray(result.mask) > 127
        for number in numbers:
            mask = tracked.get(number)
            clipped = (
                np.zeros(groups[number].shape, bool) if mask is None
                else mask.astype(bool) & allowed[number]
            )
            if not clipped.any():
                empty_frames += 1
            masks[number].append(np.where(clipped, 255, 0).astype(np.uint8))
    info.update({
        "version": PER_PERSON_VERSION,
        "master_frame": master,
        "parts": len(parts),
        "empty_part_frames": empty_frames,
        "detector": dict(detector.provenance),
        "tracker": _tracker_label(tracker),
    })
    return PersonParts(masks, info)


def _tracker_label(tracker: Any) -> dict[str, Any]:
    provenance = getattr(tracker, "provenance", None)
    if provenance is None:
        return {}
    return {
        "adapter": getattr(provenance, "adapter", None),
        "model": getattr(provenance, "model_identifier", None),
        "device": getattr(provenance, "device", None),
    }


def create_default_person_parts(
    frame_numbers: Sequence[int],
    *,
    read_frame: Callable[[int], NDArray[np.uint8]],
    read_group_mask: Callable[[int], NDArray[np.bool_]],
    check_cancelled: Callable[[], None] = lambda: None,
) -> PersonParts:
    """Default detector (SAM 3.1 via ComfyUI) and tracker (the app's temporal propagation).

    No silent fallback: if either is missing the render stops with PerPersonUnavailable.
    """
    import os

    from nova_layer.adapters.capabilities.comfyui_sam3_detect import ComfyUISam3PersonDetector
    from nova_layer.adapters.capabilities.comfyui_sam3_video import ComfyUISam3UnavailableError
    from nova_layer.app.capability_selection import select_temporal_propagation

    detector = ComfyUISam3PersonDetector()
    try:
        detector.ensure_ready()
    except ComfyUISam3UnavailableError as exc:
        raise PerPersonUnavailable(
            f"Per-person matting needs SAM 3 person detection in ComfyUI: {exc}"
        ) from exc
    try:
        selection = select_temporal_propagation()
    except RuntimeError as exc:
        raise PerPersonUnavailable(f"Per-person matting needs a video tracker: {exc}") from exc
    if selection.mode == "mock" and os.environ.get("NOVA_AI_MODE", "auto").lower() != "mock":
        raise PerPersonUnavailable(
            f"Per-person matting needs a video tracker; only the mock is available "
            f"({selection.message})"
        )
    return build_person_parts(
        frame_numbers, read_frame=read_frame, read_group_mask=read_group_mask,
        detector=detector, tracker=selection.capability, check_cancelled=check_cancelled,
    )
