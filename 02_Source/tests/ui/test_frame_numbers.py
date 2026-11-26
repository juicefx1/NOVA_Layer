"""Frames are shown by the media's own numbers; stored values stay 0-based indices."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from test_workspace_selection_tools import _workspace

from nova_layer.adapters.media.image_sequence_reader import sequence_first_frame_number
from nova_layer.ui.frame_numbers import FrameSpinBox


def _sequence(folder: Path, numbers: list[int], name: str = "plate_{:04d}.png") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for number in numbers:
        Image.fromarray(np.full((12, 16, 3), 80, np.uint8)).save(folder / name.format(number))
    return folder


def test_first_frame_number_for_contiguous_sequences(tmp_path) -> None:
    assert sequence_first_frame_number(_sequence(tmp_path / "a", [180, 181, 182])) == 180
    assert sequence_first_frame_number(_sequence(tmp_path / "b", [1001, 1002])) == 1001
    assert sequence_first_frame_number(_sequence(tmp_path / "gap", [10, 11, 13])) == 0
    assert sequence_first_frame_number(_sequence(tmp_path / "plain", [0], name="still.png")) == 0
    assert sequence_first_frame_number(tmp_path / "missing") == 0
    assert sequence_first_frame_number(tmp_path / "a" / "plate_0180.png") == 0  # not a folder


def test_frame_spinbox_shows_offset_but_keeps_index(qtbot) -> None:
    box = FrameSpinBox()
    qtbot.addWidget(box)
    box.setRange(0, 7)
    box.setValue(3)
    box.set_offset(180)
    assert box.value() == 3 and box.text() == "183"
    box.lineEdit().setText("185")
    box.interpretText()
    assert box.value() == 5
    assert box.validate("999", 0)[0].name == "Intermediate"


def test_workspace_shows_source_frame_numbers(tmp_path, qtbot) -> None:
    window = _workspace(tmp_path, qtbot)
    plate = _sequence(tmp_path / "plate", list(range(180, 186)))
    assert window.controller.import_media(plate) is not None
    shot = window.controller.active_shot
    assert shot is not None and shot.range_start == 0  # stored as indices
    assert window.range_start.text() == "180"
    assert window.range_end.text() == "185"
    assert window._frame_text(shot.master_frame) == str(180 + shot.master_frame)
    window._timeline_changed(2)
    assert window.frame_label.text() == "Frame 182"
