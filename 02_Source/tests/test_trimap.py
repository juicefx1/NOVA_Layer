"""Round-band trimap construction (Qt-free)."""

from __future__ import annotations

import numpy as np
import pytest

from nova_layer.object_workflow.adapters.trimap import (
    TRIMAP_ALGORITHM,
    TRIMAP_BACKGROUND,
    TRIMAP_FOREGROUND,
    TRIMAP_UNKNOWN,
    build_trimap_from_binary_mask,
    chamfer_distance,
    letterbox_bars,
    letterbox_mask,
    trimap_region_counts,
)


def _trimap(mask: np.ndarray, radius: int) -> np.ndarray:
    height, width = mask.shape
    return build_trimap_from_binary_mask(
        width=width, height=height, binary_foreground=mask, unknown_radius=radius
    ).as_array()


def test_band_is_round_around_a_corner():
    mask = np.zeros((120, 120), dtype=bool)
    mask[60:, 60:] = True  # foreground quadrant with a corner at (60, 60)
    labels = _trimap(mask, 20)
    # Straight edge: the band reaches 20 px out.
    assert labels[90, 40] == TRIMAP_UNKNOWN and labels[90, 39] == TRIMAP_BACKGROUND
    # Diagonal from the corner: a square kernel reaches (40, 40) (28 px away);
    # a round band stops near 20 px, so that point is background.
    assert labels[40, 40] == TRIMAP_BACKGROUND
    assert labels[47, 47] == TRIMAP_UNKNOWN  # ~18 px from the corner


def test_definite_foreground_is_round_inside():
    mask = np.zeros((101, 101), dtype=bool)
    yy, xx = np.indices(mask.shape)
    mask[(yy - 50) ** 2 + (xx - 50) ** 2 <= 40**2] = True
    labels = _trimap(mask, 10)
    assert labels[50, 50] == TRIMAP_FOREGROUND
    assert labels[50, 50 + 28] == TRIMAP_FOREGROUND  # 12 px from the rim
    assert labels[50, 50 + 33] == TRIMAP_UNKNOWN  # 7 px from the rim
    assert labels[50, 50 + 45] == TRIMAP_UNKNOWN  # 5 px outside


def test_properties_from_previous_trimap_contract():
    mask = np.zeros((24, 32), dtype=bool)
    mask[6:18, 8:24] = True
    trimap = build_trimap_from_binary_mask(
        width=32, height=24, binary_foreground=mask, unknown_radius=2
    )
    arr = trimap.as_array()
    assert trimap.algorithm == TRIMAP_ALGORITHM == "round_band_v3"
    assert arr[12, 16] == TRIMAP_FOREGROUND and arr[0, 0] == TRIMAP_BACKGROUND
    counts = trimap_region_counts(trimap)
    assert counts["foreground"] and counts["background"] and counts["unknown"]
    # Zero radius stays binary.
    binary = _trimap(mask, 0)
    assert not np.any(binary == TRIMAP_UNKNOWN)
    assert np.array_equal(binary == TRIMAP_FOREGROUND, mask)
    # Empty and full masks.
    assert np.all(_trimap(np.zeros((4, 4), dtype=bool), 2) == TRIMAP_BACKGROUND)
    assert np.all(_trimap(np.ones((4, 4), dtype=bool), 1) == TRIMAP_FOREGROUND)
    # No wrap-around at the image border.
    corner = np.zeros((10, 10), dtype=bool)
    corner[0, 0] = True
    arr = _trimap(corner, 3)
    assert arr[0, 1] == TRIMAP_UNKNOWN and arr[9, 9] == TRIMAP_BACKGROUND
    with pytest.raises(ValueError):
        _trimap(mask, -1)
    with pytest.raises(ValueError):
        _trimap(mask, 65)


def test_chamfer_distance_limits():
    region = np.zeros((9, 9), dtype=bool)
    region[4, 4] = True
    distance = chamfer_distance(region, 3)
    assert distance[4, 4] == 0 and distance[4, 7] == 3 and distance[4, 8] == 4
    assert np.all(chamfer_distance(np.zeros((3, 3), dtype=bool), 2) == 3)


def test_distance_is_exact_euclidean():
    rng = np.random.default_rng(1)
    region = rng.random((40, 50)) < 0.01
    region[20, 25] = True
    distance = chamfer_distance(region, 15)
    ys, xs = np.nonzero(region)
    yy, xx = np.mgrid[:40, :50]
    brute = np.sqrt(((yy[..., None] - ys) ** 2 + (xx[..., None] - xs) ** 2).min(-1))
    brute[brute > 15] = 16
    assert np.abs(distance - brute).max() < 1e-4
    single = np.zeros((61, 61), dtype=bool)
    single[30, 30] = True
    contour = chamfer_distance(single, 30)
    assert contour[30 + 21, 30 + 21] == pytest.approx(np.hypot(21, 21), abs=1e-4)  # no 45° bias


def _frame_with_bars() -> np.ndarray:
    rgb = np.full((100, 160, 3), 140, dtype=np.uint8)
    rgb[:12] = 10
    rgb[-15:] = 4
    rgb[-8:-6, 20:60] = 230  # burned-in slate text inside the bottom bar
    return rgb


def test_letterbox_bars_tolerate_slate_text():
    bars = letterbox_bars(_frame_with_bars())
    assert bars == {"top": 12, "bottom": 15, "left": 0, "right": 0}
    mask = letterbox_mask((100, 160), bars)
    assert mask[:12].all() and mask[-15:].all() and not mask[12:-15].any()


def test_letterbox_bars_skip_dark_scenes_and_the_subject():
    night = np.full((100, 160, 3), 5, dtype=np.uint8)
    assert letterbox_bars(night) == {"top": 0, "bottom": 0, "left": 0, "right": 0}
    subject = np.zeros((100, 160), dtype=bool)
    subject[80:, 60:100] = True  # foreground reaches into the bottom bar
    bars = letterbox_bars(_frame_with_bars(), subject)
    assert bars["bottom"] == 0 and bars["top"] == 12
