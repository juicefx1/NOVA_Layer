"""Motion-aware choice among SAM 2 multimask candidates during video tracking.

SAM 2 predicts three candidate masks per tracked frame and keeps the one with the
highest predicted IoU. When a similar-looking object is nearby, the best-scoring
candidate can jump to the distractor. Following the motion-aware selection idea of
SAMURAI (Yang et al., 2024; Apache-2.0), a constant-velocity Kalman filter on the
target's bounding box predicts where the object should be, and candidates are
ranked by a blend of SAM's score and overlap with that prediction.

Differences from the SAMURAI reference: state is reset per tracking direction so
NOVA's forward and reverse passes from the Master stay independent; conditioning
frames (Master and artist corrections) re-anchor the filter; empty or absent-object
frames never update the filter. This module is NumPy-only; it never imports torch.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

SELECTION_ID = "motion_aware_kalman_v1"
DEFAULT_KF_WEIGHT = 0.15
DEFAULT_STABLE_FRAMES = 15
DEFAULT_STABLE_IOU = 0.3

Box = tuple[float, float, float, float]  # normalized x0, y0, x1, y1


def mask_box(mask: NDArray[Any]) -> Box | None:
    """Normalized bounding box of a boolean mask, or None when empty."""
    ys, xs = np.nonzero(mask)
    if ys.size == 0:
        return None
    height, width = mask.shape
    return (
        float(xs.min()) / width,
        float(ys.min()) / height,
        float(xs.max() + 1) / width,
        float(ys.max() + 1) / height,
    )


def box_iou(left: Box | None, right: Box | None) -> float:
    if left is None or right is None:
        return 0.0
    x0, y0 = max(left[0], right[0]), max(left[1], right[1])
    x1, y1 = min(left[2], right[2]), min(left[3], right[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area = (left[2] - left[0]) * (left[3] - left[1]) + (right[2] - right[0]) * (
        right[3] - right[1]
    )
    union = area - inter
    return inter / union if union > 0 else 0.0


class BoxKalmanFilter:
    """Constant-velocity Kalman filter on (cx, cy, aspect, height) and their velocities."""

    _POSITION_STD = 1.0 / 20.0
    _VELOCITY_STD = 1.0 / 160.0

    def __init__(self, box: Box) -> None:
        measurement = self._to_xyah(box)
        self.mean = np.concatenate([measurement, np.zeros(4)])
        h = measurement[3]
        std = [
            2 * self._POSITION_STD * h, 2 * self._POSITION_STD * h, 1e-2,
            2 * self._POSITION_STD * h, 10 * self._VELOCITY_STD * h,
            10 * self._VELOCITY_STD * h, 1e-5, 10 * self._VELOCITY_STD * h,
        ]
        self.covariance = np.diag(np.square(std))
        self._motion = np.eye(8)
        for index in range(4):
            self._motion[index, 4 + index] = 1.0
        self._update = np.eye(4, 8)

    @staticmethod
    def _to_xyah(box: Box) -> NDArray[np.float64]:
        width = max(box[2] - box[0], 1e-6)
        height = max(box[3] - box[1], 1e-6)
        return np.array([box[0] + width / 2, box[1] + height / 2, width / height, height])

    def predict(self) -> None:
        h = max(self.mean[3], 1e-6)
        std = [
            self._POSITION_STD * h, self._POSITION_STD * h, 1e-2, self._POSITION_STD * h,
            self._VELOCITY_STD * h, self._VELOCITY_STD * h, 1e-5, self._VELOCITY_STD * h,
        ]
        self.mean = self._motion @ self.mean
        self.covariance = (
            self._motion @ self.covariance @ self._motion.T + np.diag(np.square(std))
        )

    def update(self, box: Box) -> None:
        h = max(self.mean[3], 1e-6)
        std = [self._POSITION_STD * h, self._POSITION_STD * h, 1e-1, self._POSITION_STD * h]
        projected_cov = self._update @ self.covariance @ self._update.T + np.diag(np.square(std))
        gain = np.linalg.solve(projected_cov, (self.covariance @ self._update.T).T).T
        innovation = self._to_xyah(box) - self._update @ self.mean
        self.mean = self.mean + gain @ innovation
        self.covariance = self.covariance - gain @ projected_cov @ gain.T

    def box(self) -> Box:
        cx, cy, aspect, height = self.mean[:4]
        height = max(float(height), 1e-6)
        width = max(float(aspect) * height, 1e-6)
        return (cx - width / 2, cy - height / 2, cx + width / 2, cy + height / 2)


@dataclass
class SelectionStats:
    decisions: int = 0
    motion_overrides: int = 0
    resets: int = 0
    last_override: bool = False
    last_motion_iou: float | None = None
    override_steps: list[int] = field(default_factory=list)


class MotionAwareSelector:
    """Choose a candidate index from SAM scores, candidate boxes and the motion prior."""

    def __init__(
        self,
        *,
        kf_weight: float = DEFAULT_KF_WEIGHT,
        stable_frames: int = DEFAULT_STABLE_FRAMES,
        stable_iou: float = DEFAULT_STABLE_IOU,
    ) -> None:
        if not 0.0 <= kf_weight <= 1.0:
            raise ValueError("kf_weight must be in 0..1")
        self.kf_weight = float(kf_weight)
        self.stable_frames_required = max(1, int(stable_frames))
        self.stable_iou = float(stable_iou)
        self.reset()

    def reset(self, anchor_mask: NDArray[Any] | None = None) -> None:
        """Start a tracking direction, optionally anchored on a confirmed mask."""
        self._filter: BoxKalmanFilter | None = None
        self._stable = 0
        self.stats = SelectionStats()
        if anchor_mask is not None:
            self.reanchor(anchor_mask)

    def reanchor(self, mask: NDArray[Any]) -> None:
        """Re-initialise from an artist-confirmed mask (Master or correction keyframe)."""
        box = mask_box(np.asarray(mask, dtype=bool))
        if box is None:
            self._filter, self._stable = None, 0
            return
        self._filter = BoxKalmanFilter(box)
        self._stable = 1
        self.stats.resets += 1

    def choose(
        self,
        scores: NDArray[Any],
        boxes: list[Box | None],
        *,
        object_present: bool = True,
    ) -> int:
        scores = np.asarray(scores, dtype=np.float64).reshape(-1)
        if scores.size != len(boxes) or scores.size == 0:
            raise ValueError("scores and boxes must describe the same candidates")
        best_sam = int(np.argmax(scores))
        self.stats.decisions += 1
        self.stats.last_override = False
        self.stats.last_motion_iou = None
        if self._filter is None or self._stable == 0:
            if object_present and boxes[best_sam] is not None:
                self._filter = BoxKalmanFilter(boxes[best_sam])  # type: ignore[arg-type]
                self._stable = 1
            return best_sam
        self._filter.predict()
        chosen = best_sam
        if self._stable >= self.stable_frames_required and object_present:
            predicted = self._filter.box()
            motion = np.array([box_iou(predicted, item) for item in boxes])
            blended = self.kf_weight * motion + (1.0 - self.kf_weight) * scores
            chosen = int(np.argmax(blended))
            self.stats.last_motion_iou = float(motion[chosen])
            if chosen != best_sam:
                self.stats.motion_overrides += 1
                self.stats.last_override = True
                self.stats.override_steps.append(self.stats.decisions)
        box = boxes[chosen]
        if not object_present or box is None or scores[chosen] < self.stable_iou:
            self._stable = 0
        else:
            self._filter.update(box)
            self._stable += 1
        return chosen


def _to_numpy(value: Any) -> NDArray[Any]:
    if hasattr(value, "detach"):
        return np.asarray(value.detach().float().cpu().numpy())
    return np.asarray(value)


SCORE_MARGIN = 1e-3


def select_in_decoder_outputs(
    selector: MotionAwareSelector, outputs: tuple[Any, Any, Any, Any]
) -> tuple[Any, Any, Any, Any]:
    """Make SAM 2 keep the motion-aware candidate from its mask-decoder outputs.

    ``outputs`` is ``(low_res_multimasks [B,M,h,w], ious [B,M], tokens, object_scores)``.
    SAM 2 keeps the candidate with the highest predicted IoU. When motion prefers a
    different candidate, only that candidate's predicted IoU is raised just above the
    best one; masks and tokens are untouched. In the pinned SAM 2 release the IoU
    vector is used only for this choice and is discarded afterwards.
    """
    masks, ious, tokens, object_scores = outputs
    if masks.shape[0] != 1 or masks.shape[1] < 2:
        return outputs
    scores = _to_numpy(ious)[0]
    candidates = _to_numpy(masks)[0] > 0
    present = bool(_to_numpy(object_scores).reshape(-1)[0] > 0)
    boxes = [mask_box(candidate) for candidate in candidates]
    chosen = selector.choose(scores, boxes, object_present=present)
    best = int(np.argmax(scores))
    if chosen == best:
        return outputs
    adjusted = ious.clone() if hasattr(ious, "clone") else np.array(ious, copy=True)
    adjusted[0, chosen] = adjusted[0, best] + SCORE_MARGIN
    return masks, adjusted, tokens, object_scores
