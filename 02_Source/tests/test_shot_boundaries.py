from __future__ import annotations

import numpy as np
import pytest

from nova_layer.app.shot_boundaries import (
    suspected_shot_boundaries,
    validate_single_shot_range,
)
from nova_layer.ports.capabilities import VideoFrame


def _view(reverse=False, exposure=0):
    gray = np.tile(np.linspace(32, 220, 64), (36, 1))
    if reverse:
        gray = gray[:, ::-1]
    return np.repeat(np.clip(gray + exposure, 0, 255).astype(np.uint8)[:, :, None], 3, 2)


def _frames(*images):
    return [VideoFrame(frame_number=100 + i, image=image) for i, image in enumerate(images)]


def test_strong_persistent_cut_reports_first_frame_of_new_shot():
    frames = _frames(_view(), _view(), _view(True), _view(True))
    assert suspected_shot_boundaries(frames) == [102]
    with pytest.raises(ValueError, match="101 and 102"):
        validate_single_shot_range(frames)


def test_exposure_flash_does_not_become_a_shot_cut():
    assert suspected_shot_boundaries(_frames(_view(), _view(exposure=25), _view())) == []


def test_single_frame_disturbance_does_not_become_two_cuts():
    assert suspected_shot_boundaries(
        _frames(_view(), _view(), _view(True), _view(), _view())
    ) == []


def test_small_motion_and_empty_range_are_valid():
    assert suspected_shot_boundaries([]) == []
    assert suspected_shot_boundaries(
        _frames(_view(), np.roll(_view(), 1, axis=1), np.roll(_view(), 2, axis=1))
    ) == []


def test_cancel_stops_before_inspecting_frame_data():
    from types import SimpleNamespace

    # Accessing image would fail: cancellation must short-circuit the scan.
    assert suspected_shot_boundaries([SimpleNamespace()], should_cancel=lambda: True) == []


def test_two_frame_range_has_no_persistence_context_but_reports_suspected_cut():
    assert suspected_shot_boundaries(_frames(_view(), _view(True))) == [101]
