"""Include/Exclude drag creates bounded artist guidance, not an accepted mask."""

import numpy as np
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent
from test_workspace_selection_tools import _loaded_window

from nova_layer.domain.models import GuidancePoint
from nova_layer.ui.guidance_viewer import ClickTool, GuidanceMode, GuidanceViewer


def _mouse(viewer: GuidanceViewer, kind: QMouseEvent.Type, point: QPoint) -> None:
    button = (
        Qt.MouseButton.NoButton
        if kind == QMouseEvent.Type.MouseMove
        else Qt.MouseButton.LeftButton
    )
    buttons = (
        Qt.MouseButton.NoButton
        if kind == QMouseEvent.Type.MouseButtonRelease
        else Qt.MouseButton.LeftButton
    )
    event = QMouseEvent(
        kind, point.toPointF(), point.toPointF(),
        viewer.mapToGlobal(point).toPointF(), button, buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    if kind == QMouseEvent.Type.MouseButtonPress:
        viewer.mousePressEvent(event)
    elif kind == QMouseEvent.Type.MouseMove:
        viewer.mouseMoveEvent(event)
    else:
        viewer.mouseReleaseEvent(event)


def test_include_drag_samples_points_once_on_release(qtbot):
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(400, 400)
    viewer.set_frame(np.zeros((100, 100, 3), np.uint8))
    viewer.set_mode(GuidanceMode.POSITIVE)
    viewer._update_display_rect()
    center = viewer._display_rect.center()
    start = QPoint(center.x() - 120, center.y())
    end = QPoint(center.x() + 120, center.y())
    signals: list[int] = []
    viewer.guidance_changed.connect(lambda points, *_: signals.append(len(points)))

    _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
    _mouse(viewer, QMouseEvent.Type.MouseMove, end)
    _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

    assert 2 < len(viewer.points) <= 64
    assert all(point.polarity == "positive" for point in viewer.points)
    assert signals == [1, len(viewer.points)]


def test_short_high_resolution_drag_keeps_endpoint(qtbot):
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(400, 400)
    viewer.set_frame(np.zeros((1000, 1000, 3), np.uint8))
    viewer.set_mode(GuidanceMode.POSITIVE)
    viewer._update_display_rect()
    center = viewer._display_rect.center()
    start = QPoint(center.x() - 30, center.y())
    end = QPoint(start.x() + 6, start.y())
    expected = viewer._to_normalized(end)
    assert expected is not None

    _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
    _mouse(viewer, QMouseEvent.Type.MouseMove, end)
    _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

    assert len(viewer.points) == 2
    assert abs(viewer.points[-1].x - expected[0]) < 1e-6


def test_tool_switch_keeps_short_drag_endpoint(qtbot):
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(400, 400)
    viewer.set_frame(np.zeros((1000, 1000, 3), np.uint8))
    viewer.set_mode(GuidanceMode.NEGATIVE)
    viewer._update_display_rect()
    start = viewer._display_rect.center()
    end = QPoint(start.x() + 6, start.y())

    _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
    _mouse(viewer, QMouseEvent.Type.MouseMove, end)
    viewer.set_mode(GuidanceMode.NAVIGATE)

    assert len(viewer.points) == 2
    assert all(point.polarity == "negative" for point in viewer.points)


def test_click_jitter_does_not_add_stroke_endpoint(qtbot):
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(400, 400)
    viewer.set_frame(np.zeros((1000, 4000, 3), np.uint8))
    viewer.set_mode(GuidanceMode.POSITIVE)
    viewer._update_display_rect()
    start = viewer._display_rect.center()
    end = QPoint(start.x() + 1, start.y())

    _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
    _mouse(viewer, QMouseEvent.Type.MouseMove, end)
    _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

    assert len(viewer.points) == 1


def test_existing_guidance_point_drag_still_moves_one_point(qtbot):
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(400, 400)
    viewer.set_frame(np.zeros((100, 100, 3), np.uint8))
    viewer.set_mode(GuidanceMode.NEGATIVE)
    viewer.set_guidance([GuidancePoint(x=0.5, y=0.5, polarity="negative")], None)
    viewer._update_display_rect()
    center = viewer._display_rect.center()
    end = QPoint(center.x() + 80, center.y())

    _mouse(viewer, QMouseEvent.Type.MouseButtonPress, center)
    _mouse(viewer, QMouseEvent.Type.MouseMove, end)
    _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

    assert len(viewer.points) == 1
    assert viewer.points[0].polarity == "negative"
    assert viewer.points[0].x > 0.5


def test_long_back_and_forth_stroke_has_point_budget(qtbot):
    viewer = GuidanceViewer()
    qtbot.addWidget(viewer)
    viewer.resize(400, 400)
    viewer.set_frame(np.zeros((100, 100, 3), np.uint8))
    viewer.set_mode(GuidanceMode.POSITIVE)
    viewer._update_display_rect()
    center = viewer._display_rect.center()
    left = QPoint(center.x() - 120, center.y())
    right = QPoint(center.x() + 120, center.y())

    _mouse(viewer, QMouseEvent.Type.MouseButtonPress, left)
    for index in range(20):
        _mouse(viewer, QMouseEvent.Type.MouseMove, right if index % 2 == 0 else left)
    _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, left)

    assert len(viewer.points) == 64


def test_exclude_stroke_is_persisted_as_artist_guidance(tmp_path, qtbot):
    window = _loaded_window(tmp_path, qtbot)
    try:
        window._set_click_tool(ClickTool.EXCLUDE)
        viewer = window.viewer
        viewer.resize(640, 360)
        viewer._update_display_rect()
        center = viewer._display_rect.center()
        start = QPoint(center.x() - 120, center.y())
        end = QPoint(center.x() + 120, center.y())

        _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
        _mouse(viewer, QMouseEvent.Type.MouseMove, end)
        _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

        assert len(viewer.points) > 1
        assert all(point.polarity == "negative" for point in viewer.points)
        shot = window.controller.active_shot
        assert shot is not None and shot.smart_layers
        assert shot.smart_layers[0].artist_intent.points == viewer.points
    finally:
        assert window.controller.shutdown()


def test_failed_initial_stroke_save_does_not_retry_on_release(tmp_path, qtbot, monkeypatch):
    window = _loaded_window(tmp_path, qtbot)
    try:
        window._set_click_tool(ClickTool.INCLUDE)
        viewer = window.viewer
        viewer.resize(640, 360)
        viewer._update_display_rect()
        center = viewer._display_rect.center()
        start = QPoint(center.x() - 120, center.y())
        end = QPoint(center.x() + 120, center.y())
        attempts: list[list[GuidancePoint]] = []

        def reject(points, *_args):
            attempts.append(list(points))
            return None

        monkeypatch.setattr(window.controller, "update_artist_guidance", reject)
        _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
        _mouse(viewer, QMouseEvent.Type.MouseMove, end)
        _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

        assert len(attempts) == 1
        assert len(attempts[0]) == 1
        assert viewer.points == []
        shot = window.controller.active_shot
        assert shot is not None and not shot.smart_layers
    finally:
        assert window.controller.shutdown()


def test_switching_tool_mid_stroke_saves_sampled_points(tmp_path, qtbot, monkeypatch):
    window = _loaded_window(tmp_path, qtbot)
    try:
        window._set_click_tool(ClickTool.INCLUDE)
        viewer = window.viewer
        viewer.resize(640, 360)
        viewer._update_display_rect()
        center = viewer._display_rect.center()
        start = QPoint(center.x() - 120, center.y())
        end = QPoint(center.x() + 120, center.y())
        saved_lengths: list[int] = []
        original_save = window.controller.update_artist_guidance

        def save(points, *args, **kwargs):
            saved_lengths.append(len(points))
            return original_save(points, *args, **kwargs)

        monkeypatch.setattr(window.controller, "update_artist_guidance", save)
        _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
        _mouse(viewer, QMouseEvent.Type.MouseMove, end)
        window._set_click_tool(ClickTool.REGION)
        _mouse(viewer, QMouseEvent.Type.MouseButtonRelease, end)

        assert len(saved_lengths) == 2
        assert saved_lengths[0] == 1
        assert saved_lengths[1] > 1
        shot = window.controller.active_shot
        assert shot is not None and shot.smart_layers
        assert shot.smart_layers[0].artist_intent.points == viewer.points
    finally:
        assert window.controller.shutdown()


def test_failed_tool_switch_save_restores_last_committed_point(tmp_path, qtbot, monkeypatch):
    window = _loaded_window(tmp_path, qtbot)
    try:
        window._set_click_tool(ClickTool.INCLUDE)
        viewer = window.viewer
        viewer.resize(640, 360)
        viewer._update_display_rect()
        center = viewer._display_rect.center()
        start = QPoint(center.x() - 120, center.y())
        end = QPoint(center.x() + 120, center.y())
        original_save = window.controller.update_artist_guidance
        attempts = 0

        def reject_second(points, *args, **kwargs):
            nonlocal attempts
            attempts += 1
            if attempts == 2:
                return None
            return original_save(points, *args, **kwargs)

        monkeypatch.setattr(window.controller, "update_artist_guidance", reject_second)
        _mouse(viewer, QMouseEvent.Type.MouseButtonPress, start)
        _mouse(viewer, QMouseEvent.Type.MouseMove, end)
        window._set_click_tool(ClickTool.REGION)

        assert attempts == 2
        assert len(viewer.points) == 1
        shot = window.controller.active_shot
        assert shot is not None and shot.smart_layers
        assert shot.smart_layers[0].artist_intent.points == viewer.points
    finally:
        assert window.controller.shutdown()
