from __future__ import annotations

import json
import re
from collections.abc import Mapping
from hashlib import sha256
from typing import Final, Literal

from nova_layer.domain.models import BoundingRegion, GuidancePoint

INDEPENDENT_HUMAN_AUTHORED: Final = "independent_human_authored"
MODEL_SEEDED_HUMAN_CORRECTED: Final = "model_seeded_human_corrected"
MODEL_SEEDED_REVIEW_ONLY: Final = "model_seeded_review_only"

type ReferenceAuthorship = Literal[
    "independent_human_authored",
    "model_seeded_human_corrected",
    "model_seeded_review_only",
]

REFERENCE_AUTHORSHIP_VALUES: Final[tuple[ReferenceAuthorship, ...]] = (
    INDEPENDENT_HUMAN_AUTHORED,
    MODEL_SEEDED_HUMAN_CORRECTED,
    MODEL_SEEDED_REVIEW_ONLY,
)
OFFICIAL_QUALITY_REFERENCE_AUTHORSHIPS: Final[frozenset[ReferenceAuthorship]] = frozenset(
    (INDEPENDENT_HUMAN_AUTHORED, MODEL_SEEDED_HUMAN_CORRECTED)
)

_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


def validate_reference_authorship(value: object) -> ReferenceAuthorship:
    if value not in REFERENCE_AUTHORSHIP_VALUES:
        allowed = ", ".join(REFERENCE_AUTHORSHIP_VALUES)
        raise ValueError(f"Reference authorship must be one of: {allowed}.")
    return value


def is_official_quality_authorship(value: object) -> bool:
    return value in OFFICIAL_QUALITY_REFERENCE_AUTHORSHIPS


def _required_nonempty_string(case: Mapping[str, object], field: str) -> str:
    value = case.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Reference contract requires a nonempty {field}.")
    return value


def _canonical_contract_payload(
    case: Mapping[str, object],
    *,
    ground_truth_sha256: str,
    reference_authorship: ReferenceAuthorship,
) -> dict[str, object]:
    case_id = _required_nonempty_string(case, "id")
    media = _required_nonempty_string(case, "media")
    source_media_fingerprint = _required_nonempty_string(case, "source_media_fingerprint")
    ground_truth_mask = _required_nonempty_string(case, "ground_truth_mask")
    annotation_source = _required_nonempty_string(case, "annotation_source")

    frame = case.get("frame")
    if isinstance(frame, bool) or not isinstance(frame, int) or frame < 0:
        raise ValueError("Reference contract requires a nonnegative integer frame.")

    minimum_iou = case.get("minimum_iou", 0.8)
    if isinstance(minimum_iou, bool) or not isinstance(minimum_iou, (int, float)):
        raise ValueError("Reference contract requires a numeric minimum_iou.")
    normalized_minimum_iou = float(minimum_iou)
    if not 0.0 <= normalized_minimum_iou <= 1.0:
        raise ValueError("Reference contract minimum_iou must be between 0 and 1.")

    raw_points = case.get("points", [])
    if not isinstance(raw_points, list):
        raise ValueError("Reference contract points must be an array.")
    points = [GuidancePoint.model_validate(item).model_dump(mode="json") for item in raw_points]

    raw_region = case.get("bounding_region")
    bounding_region = (
        BoundingRegion.model_validate(raw_region).model_dump(mode="json")
        if raw_region is not None
        else None
    )
    if not points and bounding_region is None:
        raise ValueError("Reference contract requires point or bounding-region guidance.")

    if not isinstance(ground_truth_sha256, str) or not _SHA256_PATTERN.fullmatch(
        ground_truth_sha256
    ):
        raise ValueError("Reference contract requires a lowercase SHA-256 mask digest.")

    authorship = validate_reference_authorship(reference_authorship)
    payload: dict[str, object] = {
        "case_id": case_id,
        "media": media,
        "source_media_fingerprint": source_media_fingerprint,
        "frame": frame,
        "ground_truth_mask": ground_truth_mask,
        "ground_truth_sha256": ground_truth_sha256,
        "points": points,
        "bounding_region": bounding_region,
        "minimum_iou": normalized_minimum_iou,
        "annotation_source": annotation_source,
        "reference_authorship": authorship,
    }
    # Optional boundary settings are included only when explicitly present so
    # previously approved IoU-only reference contracts keep their digest.
    if "boundary_tolerance_pixels" in case:
        radius = case["boundary_tolerance_pixels"]
        if isinstance(radius, bool) or not isinstance(radius, int) or not 0 <= radius <= 10:
            raise ValueError("Reference contract boundary tolerance must be 0–10 pixels.")
        payload["boundary_tolerance_pixels"] = radius
    if "minimum_boundary_f1" in case:
        minimum_boundary = case["minimum_boundary_f1"]
        if (
            isinstance(minimum_boundary, bool)
            or not isinstance(minimum_boundary, (int, float))
            or not 0.0 <= float(minimum_boundary) <= 1.0
        ):
            raise ValueError("Reference contract minimum_boundary_f1 must be 0–1.")
        payload["minimum_boundary_f1"] = float(minimum_boundary)
    return payload


def reference_contract_sha256(
    case: Mapping[str, object],
    *,
    ground_truth_sha256: str,
    reference_authorship: ReferenceAuthorship,
) -> str:
    payload = _canonical_contract_payload(
        case,
        ground_truth_sha256=ground_truth_sha256,
        reference_authorship=reference_authorship,
    )
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return sha256(encoded).hexdigest()
