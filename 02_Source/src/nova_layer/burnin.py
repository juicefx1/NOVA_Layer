"""Burned-in shot information (timecode / clip-name boxes) on review and publish movies.

Publish movies carry black boxes with white text at the frame edges (``SRC TC/Fm: ...`` bottom
left, the source clip name bottom right). They are not part of the picture: a mask, matte or roto
shape must follow the subject, not the box. Detection uses several frames of the shot: a box is a
dark (every channel <= ``level``), wide, nearly rectangular region near the top or bottom edge
that holds bright text, found at the same place in at least two frames. Some shots show the
burn-in only for part of their length, so each frame checks which boxes it actually shows
(``active_boxes``). numpy only (no OpenCV), so every install can run it.

``clean_mask`` removes the boxes from a mask and continues the subject through them: for a box on
the bottom (top) edge, each column inside it copies the mask value just above (below) the box, so a
person who walks behind the timecode keeps a natural silhouette down to the frame edge.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

BURNIN_VERSION = "burnin_boxes_v1"


@dataclass(frozen=True)
class BurninBox:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive
    edge: str  # "bottom" or "top"

    def as_dict(self) -> dict[str, int | str]:
        return {"x0": self.x0, "y0": self.y0, "x1": self.x1, "y1": self.y1, "edge": self.edge}


def _box_filter(mask: NDArray[np.bool_], size: int, outside: float) -> NDArray[np.float64]:
    """Share of True pixels in a size x size window (``outside`` beyond the edges), numpy only."""
    r = size // 2
    padded = np.pad(mask.astype(np.float64), r, mode="constant", constant_values=outside)
    c = np.cumsum(np.cumsum(padded, axis=0), axis=1)
    c = np.pad(c, ((1, 0), (1, 0)))
    h, w = mask.shape
    total = (c[size:size + h, size:size + w] - c[:h, size:size + w]
             - c[size:size + h, :w] + c[:h, :w])
    return total / (size * size)


def _runs(flags: NDArray[np.bool_]) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return list(zip(np.nonzero(edges == 1)[0].tolist(), np.nonzero(edges == -1)[0].tolist(),
                    strict=True))


def _frame_candidates(
    rgb: NDArray[np.uint8],
    *,
    level: int,
    edge_band: float,
    min_width: int,
    min_height: int,
    max_height_fraction: float,
    fill_ratio: float,
    text_level: int,
    min_text_share: float,
) -> list[tuple[int, int, int, int]]:
    brightness = np.asarray(rgb)[..., :3].max(axis=2)
    height, width = brightness.shape
    band = int(round(edge_band * height))
    zone = np.zeros((height, width), bool)
    zone[:band] = True
    zone[height - band:] = True
    dark_all = (brightness <= level) & zone
    # close the gaps the text leaves (dilate, then erode; beyond the frame counts as dark)
    closed_all = _box_filter(_box_filter(dark_all, 7, 0.0) > 0, 7, 1.0) >= 0.999
    found = []
    for y_start in (0, height - band):
        strip = brightness[y_start:y_start + band]
        closed = closed_all[y_start:y_start + band]
        tall = closed.sum(axis=0) >= min_height
        for x0, x1 in _runs(tall):
            if x1 - x0 < min_width:
                continue
            rows = closed[:, x0:x1].mean(axis=1) >= fill_ratio
            for y0, y1 in _runs(rows):
                h, w = y1 - y0, x1 - x0
                if h < min_height or h > max_height_fraction * height or w <= 2 * h:
                    continue
                box = strip[y0:y1, x0:x1]
                if (box >= text_level).mean() < min_text_share:
                    continue  # dark picture without text (a black floor) is not a burn-in
                found.append((x0, y_start + y0, x1, y_start + y1))
    return found


def _overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def detect_burnin_boxes(
    frames: Sequence[NDArray[np.uint8]],
    *,
    level: int = 30,
    edge_band: float = 0.12,
    min_width: int = 40,
    min_height: int = 10,
    max_height_fraction: float = 0.1,
    fill_ratio: float = 0.7,
    text_level: int = 150,
    min_text_share: float = 0.01,
    min_frames: int = 2,
    pad: int = 3,
) -> list[BurninBox]:
    """Burn-in boxes in ``frames`` (a few frames spread over the shot).

    In each frame: dark (<= level), wide, nearly rectangular regions near the top or bottom edge
    that hold bright text. A box is kept when the same place is found in at least ``min_frames``
    frames (all of them if fewer frames are given): burn-ins stay put while the picture moves.
    Burn-ins may appear for part of a shot only; ``active_boxes`` checks a single frame."""
    if not frames:
        return []
    height, width = np.asarray(frames[0]).shape[:2]
    clusters: list[list[tuple[int, int, int, int]]] = []
    for rgb in frames:
        for cand in _frame_candidates(
            rgb, level=level, edge_band=edge_band, min_width=min_width, min_height=min_height,
            max_height_fraction=max_height_fraction, fill_ratio=fill_ratio,
            text_level=text_level, min_text_share=min_text_share,
        ):
            for cluster in clusters:
                if _overlap(cluster[0], cand) > 0.6:
                    cluster.append(cand)
                    break
            else:
                clusters.append([cand])
    need = min(min_frames, len(frames))
    boxes = []
    for cluster in clusters:
        if len(cluster) < need:
            continue
        x0 = min(c[0] for c in cluster)
        y0 = min(c[1] for c in cluster)
        x1 = max(c[2] for c in cluster)
        y1 = max(c[3] for c in cluster)
        edge = "bottom" if (y0 + y1) / 2 > height / 2 else "top"
        boxes.append(BurninBox(max(0, x0 - pad), max(0, y0 - pad), min(width, x1 + pad),
                               min(height, y1 + pad), edge))
    return sorted(boxes, key=lambda b: (b.edge, b.x0))


def active_boxes(
    rgb: NDArray[np.uint8], boxes: Sequence[BurninBox], *, level: int = 30, share: float = 0.4
) -> list[BurninBox]:
    """The boxes visible in this frame (mostly dark): burn-ins can start or end inside a shot."""
    brightness = np.asarray(rgb)[..., :3].max(axis=2)
    return [b for b in boxes
            if (brightness[b.y0:b.y1, b.x0:b.x1] <= level).mean() >= share]


def clean_mask(mask: NDArray[Any], boxes: Sequence[BurninBox]) -> NDArray[Any]:
    """Mask with the burn-in boxes replaced by the subject continued straight through them."""
    out = np.array(mask, copy=True)
    height = out.shape[0]
    for box in boxes:
        cols = slice(box.x0, box.x1)
        if box.edge == "bottom":
            source = box.y0 - 1
            if source < 0:
                out[box.y0:box.y1, cols] = 0
                continue
            out[box.y0:box.y1, cols] = out[source, cols][None]
            if box.y1 < height:  # a box above the bottom edge: rows below it are picture again
                continue
        else:
            source = box.y1
            if source >= height:
                out[box.y0:box.y1, cols] = 0
                continue
            out[box.y0:box.y1, cols] = out[source, cols][None]
    return out


def sample_frames(numbers: Sequence[int], count: int = 24) -> list[int]:
    """Up to ``count`` frame numbers spread evenly over the shot (first and last included)."""
    ordered = sorted(numbers)
    if len(ordered) <= count:
        return ordered
    picks = np.linspace(0, len(ordered) - 1, count).round().astype(int)
    return [ordered[i] for i in sorted(set(picks.tolist()))]
