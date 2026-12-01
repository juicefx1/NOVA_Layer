"""Person snap: a click on a person selects the whole person (SAM 3.1 detection in ComfyUI).

SAM 2 answers a click with the part under it: a click on a jacket gives the jacket, without the head
or legs, and that first mask is then tracked through the shot. This wrapper keeps SAM 2 for the
click and, when the click lands on a person found by SAM 3.1 person detection, returns that person's
mask instead. Rules (all must hold, otherwise SAM 2's own mask is returned, and the provenance says
which and why):
- every guidance point is positive and there is no bounding region (negative points and regions are
  the artist refining, which stays SAM 2);
- one detected person contains every positive point (the smallest such person);
- SAM 2's mask lies mostly inside that person (>= MIN_INSIDE of its area): the click selected a part
  of this person, not an object in front of or next to them.
Measured (archive 2026-12-01_single_person_extraction): GIFT_101_045_0211 mask IoU vs the artist
cutout 0.82 -> 0.97, 8 px matte edge MAE 0.187 -> 0.045 (truth mask 0.042); GIFT_101_045_0140 the
tracked mask covers the whole man instead of half of him.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

from nova_layer.domain.models import BoundingRegion, CapabilityProvenance, GuidancePoint
from nova_layer.ports.capabilities import InteractiveSegmentationCapability, SegmentationResult

PERSON_SNAP_VERSION = "person_snap_v1"
ENV_PERSON_SELECT = "NOVA_PERSON_SELECT"  # auto (default) | on | off
MIN_INSIDE = 0.8


class PersonDetector(Protocol):
    def detect_people(self, rgb: NDArray[np.uint8]) -> list[NDArray[np.bool_]]: ...

    @property
    def provenance(self) -> dict[str, object]: ...


def _resize_nearest(mask: NDArray[np.bool_], height: int, width: int) -> NDArray[np.bool_]:
    if mask.shape == (height, width):
        return mask
    rows = (np.arange(height) * mask.shape[0] // height).clip(0, mask.shape[0] - 1)
    cols = (np.arange(width) * mask.shape[1] // width).clip(0, mask.shape[1] - 1)
    resized: NDArray[np.bool_] = mask[rows][:, cols]
    return resized


def snap_to_person(
    base_mask: NDArray[np.uint8],
    people: Sequence[NDArray[np.bool_]],
    points: Sequence[GuidancePoint],
    *,
    min_inside: float = MIN_INSIDE,
) -> tuple[NDArray[np.uint8] | None, str]:
    """The detected person under the click, or None and the reason it was not used."""
    height, width = base_mask.shape[:2]
    pixels = [
        (min(height - 1, int(point.y * height)), min(width - 1, int(point.x * width)))
        for point in points
    ]
    under = [
        person for person in (_resize_nearest(np.asarray(p, bool), height, width) for p in people)
        if all(person[y, x] for y, x in pixels)
    ]
    if not under:
        return None, "no_person_under_click"
    person = min(under, key=lambda item: int(item.sum()))
    clicked = base_mask > 127
    area = int(clicked.sum())
    if area and (clicked & person).sum() / area < min_inside:
        return None, "click_mask_outside_person"
    return np.where(person, 255, 0).astype(np.uint8), "person"


class PersonSnapSegmentation:
    """InteractiveSegmentationCapability: SAM 2 click masks, snapped to the whole clicked person."""

    def __init__(self, base: InteractiveSegmentationCapability, detector: PersonDetector) -> None:
        self.base = base
        self.detector = detector

    def predict(
        self,
        *,
        frame_number: int,
        image: NDArray[np.uint8],
        width: int,
        height: int,
        points: Sequence[GuidancePoint],
        bounding_region: BoundingRegion | None,
    ) -> SegmentationResult:
        result = self.base.predict(
            frame_number=frame_number, image=image, width=width, height=height,
            points=points, bounding_region=bounding_region,
        )
        if (
            not points or bounding_region is not None
            or any(point.polarity != "positive" for point in points)
        ):
            return self._tag(result, None, "refinement_uses_sam2")
        try:
            people = self.detector.detect_people(np.asarray(image)[..., :3])
        except RuntimeError as exc:
            # SAM 3 detection on a frame with no person fails inside ComfyUI (an empty batch has
            # no preview): that is "nobody here", not an outage.
            if "INFERENCE_FAILED" in str(exc):
                return self._tag(result, None, "no_person_detected", detected=0)
            raise RuntimeError(
                f"Person snap needs SAM 3.1 person detection in ComfyUI ({exc}). Start ComfyUI or "
                f"set {ENV_PERSON_SELECT}=off to select with SAM 2 alone."
            ) from exc
        snapped, reason = snap_to_person(np.asarray(result.mask), people, points)
        if snapped is None:
            return self._tag(result, None, reason, detected=len(people))
        return self._tag(result, snapped, reason, detected=len(people))

    def _tag(
        self,
        result: SegmentationResult,
        mask: NDArray[np.uint8] | None,
        reason: str,
        *,
        detected: int | None = None,
    ) -> SegmentationResult:
        settings: dict[str, str | int | float | bool] = {
            **result.provenance.settings,
            "person_snap": PERSON_SNAP_VERSION,
            "person_snap_result": reason,
        }
        if detected is not None:
            settings["person_snap_detected"] = detected
        if mask is not None:
            detector = self.detector.provenance
            settings["person_snap_detector"] = str(detector.get("model", ""))
        provenance: CapabilityProvenance = result.provenance.model_copy(
            update={"settings": settings}
        )
        return SegmentationResult(
            mask_reference=result.mask_reference,
            mask=result.mask if mask is None else mask,
            confidence=result.confidence,
            provenance=provenance,
        )
