"""Conservative hard-cut guard for a single confirmed identity's shot range."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image

from nova_layer.ports.capabilities import VideoFrame


def suspected_shot_boundaries(
    frames: Sequence[VideoFrame], *, should_cancel: Callable[[], bool] = lambda: False,
) -> list[int]:
    """Return the first frame after a strong, persistent spatial discontinuity.

    This is a guard, not a complete shot detector: dissolves, similar compositions
    and subtle edits can be missed. Centering luminance avoids brightness-only
    flashes. Requiring the following frame to resemble the new view suppresses
    a one-frame disturbance. A terminal cut has no following frame to compare.
    """
    thumbnails = []
    for frame in frames:
        if should_cancel():
            return []
        gray = np.asarray(
            Image.fromarray(frame.image).convert("L").resize((64, 36)), dtype=np.float32
        ) / 255.0
        thumbnails.append(gray - gray.mean())
    boundaries = []
    for index in range(1, len(frames)):
        if should_cancel():
            return []
        previous, current = thumbnails[index - 1:index + 1]
        difference = np.abs(current - previous)
        if float(difference.mean()) < 0.20 or float(np.mean(difference > 0.12)) < 0.65:
            continue
        if _correlation(previous, current) > 0.30:
            continue
        if index > 1 and _correlation(thumbnails[index - 2], previous) < 0.85:
            continue
        if index + 1 < len(frames) and _correlation(current, thumbnails[index + 1]) < 0.85:
            continue
        boundaries.append(frames[index].frame_number)
    return boundaries


def validate_single_shot_range(
    frames: Sequence[VideoFrame], *, should_cancel: Callable[[], bool] = lambda: False,
) -> None:
    boundaries = suspected_shot_boundaries(frames, should_cancel=should_cancel)
    if boundaries:
        first = boundaries[0]
        raise ValueError(
            f"Possible shot change between frames {first - 1} and {first}. "
            "Set Range Start/End to a single shot and confirm its object again before "
            "propagating. A confirmed identity must not be carried across a camera cut."
        )


def _correlation(left: np.ndarray, right: np.ndarray) -> float:
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return float(np.sum(left * right) / denominator) if denominator > 1e-8 else 0.0
