"""Phase D3.11 Selection Toolbar / Object Select UX tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent
from pytestqt.qtbot import QtBot

from nova_layer.adapters.capabilities.fake_depth import FakeDepthAnalysisCapability
from nova_layer.adapters.media.image_sequence_reader import ImageSequenceReader
from nova_layer.app.project_controller import (
    ONE_CLICK_STATUS_CANCELLED,
    ONE_CLICK_STATUS_FAILED,
    ONE_CLICK_STATUS_READY_FOR_REVIEW,
    ProjectController,
)
from nova_layer.domain.models import GuidancePoint
from nova_layer.object_workflow.application.workspace_manager import WorkspaceManager
from nova_layer.ui.guidance_viewer import ClickTool, GuidanceMode, GuidanceViewer
from nova_layer.ui.workspace import OBJECT_SELECTED_STATUS, WorkspaceWindow


def _png_sequence(tmp_path: Path, frames: int = 4) -> Path:
    seq = tmp_path / "seq"
    seq.mkdir(parents=True, exist_ok=True)
    for index in range(frames):
        Image.fromarray(
            np.full((20, 30, 3), fill_value=50 + index * 10, dtype=np.uint8),
            mode="RGB",
        ).save(seq / f"frame_{index:04d}.png")
    return seq


def _workspace(tmp_path: Path, qtbot: QtBot) -> WorkspaceWindow:
    WorkspaceManager.reset_shared_for_tests()
    workspace = WorkspaceManager(tmp_path / "workspace.json")
    workspace.load()
    root = tmp_path / "proj"
    root.mkdir()
    controller = ProjectController(
        media_reader=ImageSequenceReader(),
        depth_analysis=FakeDepthAnalysisCapability(),
    )
    assert controller.create_project("SelectionUX", root) is not None
    window = WorkspaceWindow(controller, workspace=workspace)
    qtbot.addWidget(window)
    window.show()
    return window


def _click_viewer_at(viewer: GuidanceViewer, *, dx: int = 0, dy: int = 0) -> None:
    viewer._update_display_rect()
    rect = viewer._display_rect
    assert not rect.isEmpty()
    point = QPoint(rect.center().x() + dx, rect.center().y() + dy)
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        point.toPointF(),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    viewer.mousePressEvent(event)


def test_object_select_default_and_exclusive_tools(tmp_path: Path, qtbot: QtBot) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.click_tool == ClickTool.OBJECT_SELECT
    assert window.object_select_active
    checked = [tool for tool, button in window.click_tool_buttons.items() if button.isChecked()]
    assert checked == [ClickTool.OBJECT_SELECT]

    window._set_click_tool(ClickTool.INCLUDE)
    checked = [tool for tool, button in window.click_tool_buttons.items() if button.isChecked()]
    assert checked == [ClickTool.INCLUDE]
    assert not window.object_select_active
    assert window.viewer._mode == GuidanceMode.POSITIVE
    assert window.viewer.depth_pick_mode is False

    window._set_click_tool(ClickTool.EXCLUDE)
    assert window.click_tool == ClickTool.EXCLUDE
    assert window.viewer._mode == GuidanceMode.NEGATIVE
    assert not window.click_tool_buttons[ClickTool.INCLUDE].isChecked()

    window._set_click_tool(ClickTool.REGION)
    assert window.click_tool == ClickTool.REGION
    assert window.viewer._mode == GuidanceMode.BOUNDING_REGION
    assert sum(button.isChecked() for button in window.click_tool_buttons.values()) == 1

    window._set_click_tool(ClickTool.OBJECT_SELECT)
    assert window.object_select_active
    assert window.viewer.depth_pick_mode is True
    assert window.viewer.cursor().shape() == Qt.CursorShape.CrossCursor
    assert window.viewer.cursor().shape() != Qt.CursorShape.PointingHandCursor


def test_click_routing_follows_active_tool(tmp_path: Path, qtbot: QtBot) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.controller.import_media(_png_sequence(tmp_path)) is not None
    shot = window.controller.active_shot
    assert shot is not None
    assert window.controller.request_frame(int(shot.master_frame))
    qtbot.waitUntil(lambda: window.viewer.original_frame is not None, timeout=2000)
    window.viewer.resize(640, 360)
    window.viewer._update_display_rect()
    qtbot.waitUntil(lambda: not window.viewer._display_rect.isEmpty(), timeout=2000)

    proposals: list[tuple[int, int]] = []
    window.viewer.depth_seed_clicked.connect(lambda x, y: proposals.append((x, y)))

    assert window.object_select_active
    _click_viewer_at(window.viewer)
    assert proposals
    window.controller.cancel_one_click_proposal()
    qtbot.waitUntil(lambda: not window.controller.one_click_in_progress, timeout=3000)
    window.viewer.clear_guidance()

    window._set_click_tool(ClickTool.INCLUDE)
    proposals.clear()
    _click_viewer_at(window.viewer, dx=-20)
    assert proposals == []
    assert len(window.viewer.points) == 1
    assert isinstance(window.viewer.points[0], GuidancePoint)
    assert window.viewer.points[0].polarity == "positive"

    window._set_click_tool(ClickTool.EXCLUDE)
    _click_viewer_at(window.viewer, dx=20)
    polarities = {point.polarity for point in window.viewer.points}
    assert "negative" in polarities
    assert not window.controller.one_click_in_progress


def test_first_use_instruction_visibility(tmp_path: Path, qtbot: QtBot) -> None:
    window = _workspace(tmp_path, qtbot)
    assert not window.viewer.first_use_instruction_visible

    assert window.controller.import_media(_png_sequence(tmp_path)) is not None
    shot = window.controller.active_shot
    assert shot is not None
    assert window.controller.request_frame(int(shot.master_frame))
    qtbot.waitUntil(lambda: window.viewer.original_frame is not None, timeout=2000)
    window._refresh_first_use_instruction()
    assert window.object_select_active
    assert window.viewer.first_use_instruction_visible

    window._set_click_tool(ClickTool.INCLUDE)
    assert not window.viewer.first_use_instruction_visible

    window._set_click_tool(ClickTool.OBJECT_SELECT)
    assert window.viewer.first_use_instruction_visible

    window.viewer.set_guidance(
        [GuidancePoint(x=0.4, y=0.4, polarity="positive")],
        None,
    )
    window._refresh_first_use_instruction()
    assert not window.viewer.first_use_instruction_visible


def test_object_select_starts_d310_and_hides_instruction(
    tmp_path: Path, qtbot: QtBot
) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.controller.import_media(_png_sequence(tmp_path)) is not None
    shot = window.controller.active_shot
    assert shot is not None
    assert window.controller.request_frame(int(shot.master_frame))
    qtbot.waitUntil(lambda: window.viewer.original_frame is not None, timeout=2000)
    window._refresh_first_use_instruction()
    assert window.viewer.first_use_instruction_visible
    assert not window.depth_assist_panel.overlay_check.isChecked()

    statuses: list[str] = []
    window.controller.one_click_status_changed.connect(statuses.append)
    with qtbot.waitSignal(window.controller.hypothesis_ready, timeout=5000):
        window._on_depth_seed_clicked(8, 6)
    assert window.accept_button.isVisible()
    assert "Proposal ready" in window.proposal_status_label.text()
    assert window.viewer.object_select_marker is None
    assert not window.viewer.object_select_marker_pulse_active
    assert not window.viewer.first_use_instruction_visible
    assert window.click_tool_buttons[ClickTool.INCLUDE].isEnabled()
    assert window.click_tool_buttons[ClickTool.EXCLUDE].isEnabled()
    assert window.click_tool_buttons[ClickTool.REGION].isEnabled()
    assert any("Analyzing" in item or "Building" in item or "Ready" in item for item in statuses)


def test_proposal_failure_keeps_manual_tools(tmp_path: Path, qtbot: QtBot) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.controller.import_media(_png_sequence(tmp_path)) is not None
    assert window.click_tool_buttons[ClickTool.INCLUDE].isEnabled()
    window._on_one_click_status_changed(ONE_CLICK_STATUS_FAILED)
    assert "Include/Exclude" in window.proposal_status_label.text()
    assert window.viewer.object_select_marker is None
    window._set_click_tool(ClickTool.INCLUDE)
    assert window.click_tool == ClickTool.INCLUDE
    window._set_click_tool(ClickTool.EXCLUDE)
    assert window.click_tool == ClickTool.EXCLUDE
    window._set_click_tool(ClickTool.REGION)
    assert window.click_tool == ClickTool.REGION
    assert window.generate_button.isEnabled()


def test_hiding_depth_assist_keeps_object_select(tmp_path: Path, qtbot: QtBot) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.controller.import_media(_png_sequence(tmp_path)) is not None
    window.depth_assist_action.setChecked(True)
    assert window.object_select_active
    window.depth_assist_dock.hide()
    assert window.object_select_active
    assert window.viewer.depth_pick_mode is True


def test_generate_hypothesis_tooltip_describes_manual_path(tmp_path: Path, qtbot: QtBot) -> None:
    window = _workspace(tmp_path, qtbot)
    tip = window.generate_button.toolTip().casefold()
    assert "object select" in tip
    assert "include" in tip


def _loaded_window(tmp_path: Path, qtbot: QtBot) -> WorkspaceWindow:
    window = _workspace(tmp_path, qtbot)
    assert window.controller.import_media(_png_sequence(tmp_path)) is not None
    shot = window.controller.active_shot
    assert shot is not None
    assert window.controller.request_frame(int(shot.master_frame))
    qtbot.waitUntil(lambda: window.viewer.original_frame is not None, timeout=2000)
    return window


def test_object_select_click_acks_before_controller(tmp_path: Path, qtbot: QtBot) -> None:
    window = _loaded_window(tmp_path, qtbot)
    original = np.ascontiguousarray(window.viewer.original_frame)
    captured: dict[str, object] = {}

    def fake_start(seed_x: int, seed_y: int) -> bool:
        captured["marker"] = window.viewer.object_select_marker
        captured["status"] = window.proposal_status_label.text()
        captured["frame"] = np.ascontiguousarray(window.viewer.original_frame)
        captured["pulse"] = window.viewer.object_select_marker_pulse_active
        return False

    window.controller.start_one_click_proposal = fake_start  # type: ignore[method-assign]
    window._on_depth_seed_clicked(8, 6)
    assert captured["marker"] == (8, 6)
    assert captured["status"] == OBJECT_SELECTED_STATUS
    assert captured["pulse"] is True
    assert window.viewer.object_select_marker == (8, 6)
    assert window.viewer.object_select_marker_frame == window._current_frame
    assert np.array_equal(captured["frame"], original)
    assert np.array_equal(window.viewer.original_frame, original)


def test_object_select_marker_clears_on_fail_cancel_tool_and_frame(
    tmp_path: Path, qtbot: QtBot
) -> None:
    window = _loaded_window(tmp_path, qtbot)
    shot = window.controller.active_shot
    assert shot is not None
    window.viewer.set_object_select_marker(3, 4, frame_number=int(shot.master_frame))
    assert window.viewer.object_select_marker == (3, 4)
    window._on_one_click_status_changed(ONE_CLICK_STATUS_FAILED)
    assert window.viewer.object_select_marker is None
    assert not window.viewer.object_select_marker_pulse_active

    window.viewer.set_object_select_marker(3, 4, frame_number=int(shot.master_frame))
    window._on_one_click_status_changed(ONE_CLICK_STATUS_CANCELLED)
    assert window.viewer.object_select_marker is None

    window.viewer.set_object_select_marker(3, 4, frame_number=int(shot.master_frame))
    window._on_one_click_status_changed(ONE_CLICK_STATUS_READY_FOR_REVIEW)
    assert window.viewer.object_select_marker is None

    window.viewer.set_object_select_marker(3, 4, frame_number=int(shot.master_frame))
    window._set_click_tool(ClickTool.INCLUDE)
    assert window.viewer.object_select_marker is None

    window._set_click_tool(ClickTool.OBJECT_SELECT)
    window.viewer.set_object_select_marker(3, 4, frame_number=int(shot.master_frame))
    assert window.controller.request_frame(int(shot.master_frame) + 1)
    qtbot.waitUntil(
        lambda: window.viewer.object_select_marker is None,
        timeout=2000,
    )


def test_include_exclude_region_do_not_show_object_select_marker(
    tmp_path: Path, qtbot: QtBot
) -> None:
    window = _loaded_window(tmp_path, qtbot)
    window.viewer.resize(640, 360)
    window.viewer._update_display_rect()
    qtbot.waitUntil(lambda: not window.viewer._display_rect.isEmpty(), timeout=2000)

    window._set_click_tool(ClickTool.INCLUDE)
    _click_viewer_at(window.viewer, dx=-16)
    assert window.viewer.object_select_marker is None
    assert window.viewer.points

    window._set_click_tool(ClickTool.EXCLUDE)
    _click_viewer_at(window.viewer, dx=16)
    assert window.viewer.object_select_marker is None

    window.viewer.clear_guidance()
    window._set_click_tool(ClickTool.REGION)
    _click_viewer_at(window.viewer)
    assert window.viewer.object_select_marker is None
