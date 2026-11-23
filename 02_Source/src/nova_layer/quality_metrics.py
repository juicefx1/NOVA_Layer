"""Qt-free mask quality metrics shared by single-frame and sequence benchmarks."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

BOUNDARY_METRIC_VERSION = "boundary_f1_square_tolerance_v1"


def segmentation_metrics(
    prediction: NDArray[np.uint8], ground_truth: NDArray[np.uint8]
) -> tuple[float, float, float]:
    if prediction.shape != ground_truth.shape:
        raise ValueError(
            f"Prediction shape {prediction.shape} does not match ground truth {ground_truth.shape}."
        )
    predicted = prediction > 0
    expected = ground_truth > 0
    intersection = int(np.count_nonzero(predicted & expected))
    union = int(np.count_nonzero(predicted | expected))
    predicted_count = int(np.count_nonzero(predicted))
    expected_count = int(np.count_nonzero(expected))
    iou = intersection / union if union else 1.0
    precision = intersection / predicted_count if predicted_count else float(expected_count == 0)
    recall = intersection / expected_count if expected_count else float(predicted_count == 0)
    return iou, precision, recall


def boundary_f1(
    prediction: NDArray[np.uint8], ground_truth: NDArray[np.uint8],
    *, tolerance_pixels: int = 2,
) -> float:
    """Symmetric boundary F1 with a square pixel tolerance, not region IoU."""
    if prediction.shape != ground_truth.shape or prediction.ndim != 2:
        raise ValueError("Boundary masks must be equally sized 2D images.")
    if not 0 <= tolerance_pixels <= 10:
        raise ValueError("Boundary tolerance must be 0–10 pixels.")

    def boundary(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        padded = np.pad(mask, 1, constant_values=False)
        eroded = np.ones_like(mask)
        height, width = mask.shape
        for dy in range(3):
            for dx in range(3):
                eroded &= padded[dy:dy + height, dx:dx + width]
        return mask & ~eroded

    def dilate(mask: NDArray[np.bool_]) -> NDArray[np.bool_]:
        radius = tolerance_pixels
        padded = np.pad(mask, radius, constant_values=False)
        result = np.zeros_like(mask)
        height, width = mask.shape
        for dy in range(2 * radius + 1):
            for dx in range(2 * radius + 1):
                result |= padded[dy:dy + height, dx:dx + width]
        return result

    predicted = boundary(prediction > 0)
    expected = boundary(ground_truth > 0)
    predicted_count = int(np.count_nonzero(predicted))
    expected_count = int(np.count_nonzero(expected))
    if not predicted_count or not expected_count:
        return float(predicted_count == expected_count)
    precision = np.count_nonzero(predicted & dilate(expected)) / predicted_count
    recall = np.count_nonzero(expected & dilate(predicted)) / expected_count
    return float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
