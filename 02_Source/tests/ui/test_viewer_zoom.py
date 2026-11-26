"""Viewer zoom and pan: clicks still map to the right image pixel at any zoom."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPoint, QPointF, Qt

from nova_layer.ui.guidance_viewer import GuidanceViewer


def _viewer(qtbot) -> GuidanceViewer:
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(800, 450)
    frame = np.zeros((90, 160, 3), np.uint8)
    frame[:, :, 0] = np.arange(160, dtype=np.uint8)[None, :]
    viewer.set_frame(frame)
    viewer.show()
    return viewer


def test_zoom_keeps_the_point_under_the_cursor(qtbot) -> None:
    viewer = _viewer(qtbot)
    anchor = QPointF(600, 300)
    before = viewer.widget_to_image_coordinates(anchor)
    viewer.zoom_at(4.0, anchor)
    assert viewer.zoom == 4.0
    after = viewer.widget_to_image_coordinates(anchor)
    assert before is not None and after is not None
    assert abs(after[0] - before[0]) <= 1 and abs(after[1] - before[1]) <= 1
    # Fit restores the whole frame.
    viewer.zoom_to_fit()
    assert viewer.zoom == 1.0
    assert viewer.widget_to_image_coordinates(QPointF(400, 225)) == (80, 45)


def test_zoom_is_clamped_and_pan_needs_zoom(qtbot) -> None:
    viewer = _viewer(qtbot)
    viewer.zoom_at(0.1)
    assert viewer.zoom == 1.0
    viewer.pan_by(50, 0)  # no pan while fitted
    assert viewer.widget_to_image_coordinates(QPointF(400, 225)) == (80, 45)
    viewer.zoom_at(1000.0)
    assert viewer.zoom == GuidanceViewer.MAX_ZOOM
    viewer.zoom_to_fit()
    viewer.zoom_at(2.0)
    centre_before = viewer.widget_to_image_coordinates(QPointF(400, 225))
    viewer.pan_by(-100, 0)  # move the image left: the centre now shows a pixel further right
    centre_after = viewer.widget_to_image_coordinates(QPointF(400, 225))
    assert centre_before is not None and centre_after is not None
    assert centre_after[0] > centre_before[0]


def test_actual_pixels_and_keys(qtbot) -> None:
    viewer = _viewer(qtbot)
    viewer.zoom_to_actual_pixels()
    # 160-px frame fitted into 800 px is already 5x; 1:1 would be smaller, so stay at fit.
    assert viewer.zoom == 1.0
    viewer.zoom_at(3.0)
    qtbot.keyClick(viewer, Qt.Key.Key_F)
    assert viewer.zoom == 1.0


def test_middle_drag_pans_without_adding_guidance(qtbot) -> None:
    viewer = _viewer(qtbot)
    viewer.zoom_at(3.0)
    before = viewer.widget_to_image_coordinates(QPointF(400, 225))
    qtbot.mousePress(viewer, Qt.MouseButton.MiddleButton, pos=QPoint(400, 225))
    qtbot.mouseMove(viewer, QPoint(300, 225))
    qtbot.mouseRelease(viewer, Qt.MouseButton.MiddleButton, pos=QPoint(300, 225))
    after = viewer.widget_to_image_coordinates(QPointF(400, 225))
    assert before is not None and after is not None and after[0] > before[0]
    assert viewer.points == []
    viewer.clear_frame()
    assert viewer.zoom == 1.0


def test_alt_drag_pans_even_in_point_mode(qtbot) -> None:
    from nova_layer.ui.guidance_viewer import GuidanceMode

    viewer = _viewer(qtbot)
    viewer.set_mode(GuidanceMode.POSITIVE)
    viewer.zoom_at(2.0)
    qtbot.mousePress(viewer, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier,
                     QPoint(400, 225))
    qtbot.mouseRelease(viewer, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.AltModifier,
                       QPoint(400, 225))
    assert viewer.points == []
    qtbot.mouseClick(viewer, Qt.MouseButton.LeftButton, pos=QPoint(400, 225))
    assert len(viewer.points) == 1
