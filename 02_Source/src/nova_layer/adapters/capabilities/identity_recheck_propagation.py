"""Identity re-check: person detection as SAM 2 correction keyframes during tracking (opt-in).

SAM 2 tracks the first mask through the shot. In a crowd the track can slowly take in the person
standing behind or beside the subject. This wrapper tracks once, then every ``every`` frames
(counted from the master, both directions) detects people with SAM 3.1 and takes the detection
that overlaps the track most. Where that detection still clearly is the tracked person
(IoU >= MIN_MATCH) but the track no longer matches it (IoU < REDO, or since v2 a connected piece
of the track lies outside it: LEAK_SHARE), the detection becomes a correction keyframe and the
shot is tracked once more with all corrections (the artist's own corrections win on the same
frame).

Measured (archive 2026-12-01_single_person_extraction §5, research runner with 90-frame chunks and a
DINOv2 appearance check): GIFT_101_045_0140 HERO, pixels outside the HERO matte f250-274 / 274-362
1127 / 858 (det) and 859 / 677 (det repeated: run-to-run noise 20-36 %) -> 68 / 133 with one
correction; GIFT_101_045_0211 no correction fired. Cost 6-9x the tracking time on an M1 Pro (each
SAM 3.1 check ~2 min through ComfyUI), so it is off by default.
Product path v1 (IoU trigger only): 0140 no correction fired (IoU 0.853-0.94, leak 622-805 px
stayed); 0211 three corrections, mask IoU vs the cutout 0.954 (det) -> 0.970. v2 adds the
leak-blob trigger.
This product version matches by overlap only (no appearance model): a detection is used only when it
overlaps the track by MIN_MATCH or more, so a lost track is never "corrected" onto someone else.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from nova_layer.adapters.capabilities.person_snap_segmentation import (
    PersonDetector,
    _resize_nearest,
)
from nova_layer.ports.capabilities import (
    CorrectionAwareTemporalPropagationCapability,
    PropagationResult,
    VideoFrame,
)

IDENTITY_RECHECK_VERSION = "identity_recheck_v2"  # v2: leak-blob trigger added to the IoU trigger
ENV_IDENTITY_RECHECK = "NOVA_IDENTITY_RECHECK"  # off (default) | on
ENV_IDENTITY_RECHECK_EVERY = "NOVA_IDENTITY_RECHECK_EVERY"  # frames between checks, default 24
ENV_IDENTITY_RECHECK_MAX = "NOVA_IDENTITY_RECHECK_MAX"  # most corrections kept, 0 = all
# GIFT 0140 (6 corrections found): all -> leak 23/0/6 px, 908 s; 2 kept -> 24/2/27 px, 589 s;
# 1 kept -> 25/3/162 px, 482 s (det alone 351/1127/858 px, 426 s). 2 keeps the gain at 0.65x
# the time.
DEFAULT_MAX_CORRECTIONS = 2
DEFAULT_EVERY = 24
REDO = 0.85
MIN_MATCH = 0.5
# v2: a leak onto a neighbour is < 1 % of the person and barely moves IoU (GIFT 0140: IoU stayed
# 0.85-0.94 while 600-900 px leaked). The leak blob = largest connected piece of the track outside
# the detection (dilated LEAK_TOLERANCE px, opened 2 px), as a share of the track. Offline on saved
# tracks + detections: share >= 0.012 where > 400 px leaked outside the HERO matte, <= 0.0115 where
# < 200 px leaked; on 0211 it fires only where the track degrades (f312).
LEAK_SHARE = 0.012
LEAK_TOLERANCE = 5


def recheck_every() -> int:
    raw = os.environ.get(ENV_IDENTITY_RECHECK_EVERY, str(DEFAULT_EVERY))
    try:
        every = int(raw)
    except ValueError as exc:
        message = f"{ENV_IDENTITY_RECHECK_EVERY} must be a whole number (got {raw!r})."
        raise RuntimeError(message) from exc
    if every < 2:
        raise RuntimeError(f"{ENV_IDENTITY_RECHECK_EVERY} must be 2 or more (got {every}).")
    return every


def recheck_max() -> int:
    raw = os.environ.get(ENV_IDENTITY_RECHECK_MAX, str(DEFAULT_MAX_CORRECTIONS))
    if not raw.isdigit():
        raise RuntimeError(f"{ENV_IDENTITY_RECHECK_MAX} must be 0 or a whole number (got {raw!r}).")
    return int(raw)


def check_frames(master_frame: int, frame_numbers: Sequence[int], every: int) -> list[int]:
    """Frames at multiples of ``every`` from the master, both directions, inside the range."""
    present = set(frame_numbers)
    return sorted(
        n for n in present if n != master_frame and (n - master_frame) % every == 0
    )


def _iou(a: NDArray[np.bool_], b: NDArray[np.bool_]) -> float:
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 0.0


def leak_share(track: NDArray[np.bool_], person: NDArray[np.bool_]) -> float:
    """Largest connected piece of the track outside the (dilated) detection, as a track share."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - opencv ships with the matting extras
        raise RuntimeError("Identity re-check needs OpenCV (pip install opencv-python).") from exc
    area = int(track.sum())
    if not area:
        return 0.0
    r = LEAK_TOLERANCE
    grown = cv2.dilate(person.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))) > 0
    outside = cv2.morphologyEx((track & ~grown).astype(np.uint8), cv2.MORPH_OPEN,
                               cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    count, _labels, stats, _ = cv2.connectedComponentsWithStats(outside, connectivity=8)
    return float(stats[1:, cv2.CC_STAT_AREA].max()) / area if count > 1 else 0.0


def choose_correction(
    track: NDArray[np.bool_],
    people: Sequence[NDArray[np.bool_]],
    *,
    redo: float = REDO,
    min_match: float = MIN_MATCH,
    leak: float = LEAK_SHARE,
) -> tuple[NDArray[np.bool_] | None, float, float]:
    """The detection to use as a correction (or None), its IoU with the track and the leak share."""
    if not people or not track.any():
        return None, 0.0, 0.0
    scored = [(_iou(track, person), index) for index, person in enumerate(people)]
    best_iou, best = max(scored)
    if best_iou < min_match:
        return None, best_iou, 0.0  # lost track: never jump to someone else
    share = leak_share(track, people[best])
    if best_iou >= redo and share < leak:
        return None, best_iou, share
    return people[best], best_iou, share


class IdentityRecheckPropagation:
    """CorrectionAwareTemporalPropagationCapability with periodic person re-detection."""

    def __init__(
        self,
        base: CorrectionAwareTemporalPropagationCapability,
        detector: PersonDetector,
        *,
        every: int = DEFAULT_EVERY,
        max_corrections: int = 0,
    ) -> None:
        self.base = base
        self.detector = detector
        self.every = every
        # 0 = no limit. Each conditioning frame slows SAM 2's second pass (0140: 6 corrections
        # made it 3.7x slower per frame); a limit keeps the most severe ones (largest leak, then
        # lowest IoU).
        self.max_corrections = max_corrections

    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
    ) -> list[PropagationResult]:
        return self.propagate_with_corrections(
            master_frame=master_frame, target_frames=target_frames,
            reference_mask=reference_mask, reference_mask_data=reference_mask_data,
            frames=frames, correction_masks={},
        )

    def propagate_with_corrections(
        self,
        *,
        master_frame: int,
        target_frames: Sequence[int],
        reference_mask: str,
        reference_mask_data: NDArray[np.uint8],
        frames: Sequence[VideoFrame],
        correction_masks: Mapping[int, NDArray[np.uint8]],
    ) -> list[PropagationResult]:
        def run(corrections: Mapping[int, NDArray[np.uint8]]) -> list[PropagationResult]:
            return self.base.propagate_with_corrections(
                master_frame=master_frame, target_frames=target_frames,
                reference_mask=reference_mask, reference_mask_data=reference_mask_data,
                frames=frames, correction_masks=corrections,
            )

        first = run(correction_masks)
        by_frame = {result.frame_number: result for result in first}
        images = {frame.frame_number: frame.image for frame in frames}
        added: dict[int, NDArray[np.uint8]] = {}
        severity: dict[int, tuple[float, float]] = {}
        log: list[str] = []
        for number in check_frames(master_frame, list(images), self.every):
            if number in correction_masks or number not in by_frame:
                continue  # the artist's correction already fixes this frame
            track = np.asarray(by_frame[number].mask) > 127
            try:
                people = self.detector.detect_people(np.asarray(images[number])[..., :3])
            except RuntimeError as exc:
                if "INFERENCE_FAILED" in str(exc):  # nobody detected on this frame
                    log.append(f"{number}:none")
                    continue
                raise RuntimeError(
                    f"Identity re-check needs SAM 3.1 person detection in ComfyUI ({exc}). Start "
                    f"ComfyUI or set {ENV_IDENTITY_RECHECK}=off."
                ) from exc
            height, width = track.shape
            people = [_resize_nearest(np.asarray(p, bool), height, width) for p in people]
            chosen, overlap, share = choose_correction(track, people)
            log.append(f"{number}:{overlap:.3f}/{share:.4f}{'*' if chosen is not None else ''}")
            if chosen is not None:
                added[number] = np.where(chosen, 255, 0).astype(np.uint8)
                severity[number] = (share, -overlap)
        if self.max_corrections and len(added) > self.max_corrections:
            keep = sorted(added, key=lambda n: severity[n], reverse=True)[: self.max_corrections]
            log.append("kept:" + ",".join(str(n) for n in sorted(keep)))
            added = {n: added[n] for n in keep}
        results = run({**added, **correction_masks}) if added else first
        settings_extra: dict[str, str | int | float | bool] = {
            "identity_recheck": IDENTITY_RECHECK_VERSION,
            "identity_recheck_every": self.every,
            "identity_recheck_max_corrections": self.max_corrections,
            "identity_recheck_corrections": len(added),
            "identity_recheck_log": " ".join(log),
        }
        return [
            replace(
                result,
                provenance=result.provenance.model_copy(
                    update={"settings": {**result.provenance.settings, **settings_extra}}
                ),
            )
            for result in results
        ]
