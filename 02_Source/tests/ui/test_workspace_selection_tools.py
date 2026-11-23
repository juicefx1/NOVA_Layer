"""Phase D3.11 Selection Toolbar / Object Select UX tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image
from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QMessageBox
from pytestqt.qtbot import QtBot

from nova_layer.adapters.capabilities.fake_depth import FakeDepthAnalysisCapability
from nova_layer.adapters.media.image_sequence_reader import ImageSequenceReader
from nova_layer.app.depth_guidance import guidance_point_key
from nova_layer.app.project_controller import (
    ONE_CLICK_STATUS_ANALYZING_DEPTH,
    ONE_CLICK_STATUS_BUILDING_REGION,
    ONE_CLICK_STATUS_CANCELLED,
    ONE_CLICK_STATUS_FAILED,
    ONE_CLICK_STATUS_GENERATING_HYPOTHESIS,
    ONE_CLICK_STATUS_PREPARING_GUIDANCE,
    ONE_CLICK_STATUS_READY_FOR_REVIEW,
    ProjectController,
)
from nova_layer.domain.models import (
    BoundingRegion,
    GuidancePoint,
    SkeletonGuidance,
    ValidationState,
)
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


def _click_viewer_at(
    viewer: GuidanceViewer,
    *,
    dx: int = 0,
    dy: int = 0,
    shift: bool = False,
) -> None:
    viewer._update_display_rect()
    rect = viewer._display_rect
    assert not rect.isEmpty()
    point = QPoint(rect.center().x() + dx, rect.center().y() + dy)
    modifiers = (
        Qt.KeyboardModifier.ShiftModifier if shift else Qt.KeyboardModifier.NoModifier
    )
    local_position = point.toPointF()
    event = QMouseEvent(
        QMouseEvent.Type.MouseButtonPress,
        local_position,
        local_position,
        viewer.mapToGlobal(point).toPointF(),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        modifiers,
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


def test_advanced_menu_corrects_an_interior_frame(
    tmp_path: Path, qtbot: QtBot, monkeypatch
) -> None:
    window = _workspace(tmp_path, qtbot)
    controller = window.controller
    assert controller.import_media(_png_sequence(tmp_path, frames=5)) is not None
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    original_reference = dict(controller.smart_layer_frame_sources())[1]
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(4, ValidationState.ACCEPTED)
    validation_dialog = window.validation_dialog
    assert validation_dialog is not None
    assert "Validated" in validation_dialog.summary.text()
    window._current_frame = 1
    window._sync_advanced_menu()
    assert window.mask_correction_action.isEnabled()

    window.mask_correction_action.trigger()
    dialog = window.correction_dialog
    assert dialog is not None
    dialog.viewer.set_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")], None
    )
    dialog.apply_correction()

    shot = controller.active_shot
    assert shot is not None
    layer = shot.smart_layers[0]
    assert [item.frame_number for item in layer.mask_corrections] == [1]
    assert {item.frame_number for item in layer.frame_results} == {0, 2, 4}
    assert "Validated" not in validation_dialog.summary.text()
    assert not validation_dialog.extraction_preview_label.isVisible()
    assert not dialog.isVisible()

    saved_reference = layer.mask_corrections[0].mask_reference
    window.mask_correction_action.trigger()
    stale_dialog = window.correction_dialog
    assert stale_dialog is not None
    stale_dialog.viewer.set_guidance(
        [GuidancePoint(x=0.4, y=0.4, polarity="positive")], None
    )
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    stale_dialog.apply_correction()
    assert layer.mask_corrections[0].mask_reference == saved_reference
    assert stale_dialog.isVisible()
    stale_dialog.reject()

    window._sync_advanced_menu()
    assert window.remove_mask_correction_action.isVisible()
    original_observation = layer.mask_corrections[0].replaced_observation
    layer.mask_corrections[0].replaced_observation = None
    window._sync_advanced_menu()
    assert not window.remove_mask_correction_action.isEnabled()
    layer.mask_corrections[0].replaced_observation = original_observation
    window._sync_advanced_menu()
    assert window.remove_mask_correction_action.isEnabled()
    monkeypatch.setattr(
        QMessageBox, "question", lambda *args, **kwargs: QMessageBox.StandardButton.Yes
    )
    window.remove_mask_correction_action.trigger()
    assert layer.mask_corrections == []
    assert dict(controller.smart_layer_frame_sources())[1] == original_reference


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
    assert not window.generate_button.isEnabled()
    window.viewer.set_guidance(
        [GuidancePoint(x=0.4, y=0.5, polarity="positive")],
        None,
    )
    window._refresh_workflow_enabled()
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


def test_shift_click_does_not_restart_one_click(tmp_path: Path, qtbot: QtBot) -> None:
    window = _loaded_window(tmp_path, qtbot)
    calls = {"one": 0, "extend": 0}

    def fake_one(seed_x: int, seed_y: int) -> bool:
        del seed_x, seed_y
        calls["one"] += 1
        return False

    def fake_extend(seed_x: int, seed_y: int) -> bool:
        del seed_x, seed_y
        calls["extend"] += 1
        return True

    window.controller.start_one_click_proposal = fake_one  # type: ignore[method-assign]
    window.controller.extend_one_click_selection = fake_extend  # type: ignore[method-assign]
    window._on_depth_seed_clicked(8, 6, shift=True)
    assert calls["one"] == 0
    assert calls["extend"] == 1
    assert window.viewer.interaction_hud is not None
    assert window.viewer.interaction_hud[0] == "Adding to selection…"


def test_shift_click_accumulates_positive_points(tmp_path: Path, qtbot: QtBot) -> None:
    window = _loaded_window(tmp_path, qtbot)
    original = np.ascontiguousarray(window.viewer.original_frame)
    with qtbot.waitSignal(window.controller.hypothesis_ready, timeout=5000):
        window._on_depth_seed_clicked(8, 6)
    shot = window.controller.active_shot
    assert shot is not None and shot.smart_layers
    intent = shot.smart_layers[0].artist_intent
    baseline = list(intent.points)
    assert baseline
    manual = GuidancePoint(x=0.15, y=0.2, polarity="positive")
    assert (
        window.controller.update_artist_guidance(
            [*baseline, manual],
            intent.bounding_region,
            intent.skeleton_guidance,
        )
        is not None
    )
    one_calls: list[tuple[int, int]] = []
    original_one = window.controller.start_one_click_proposal

    def wrapped_one(seed_x: int, seed_y: int) -> bool:
        one_calls.append((seed_x, seed_y))
        return original_one(seed_x, seed_y)

    window.controller.start_one_click_proposal = wrapped_one  # type: ignore[method-assign]
    with qtbot.waitSignal(window.controller.hypothesis_ready, timeout=5000):
        window._on_depth_seed_clicked(12, 10, shift=True)
    with qtbot.waitSignal(window.controller.hypothesis_ready, timeout=5000):
        window._on_depth_seed_clicked(4, 4, shift=True)
    assert one_calls == []
    points = window.controller.active_shot.smart_layers[0].artist_intent.points
    baseline_positives = [point for point in baseline if point.polarity == "positive"]
    positives = [point for point in points if point.polarity == "positive"]
    assert any(point.x == manual.x and point.y == manual.y for point in positives)
    for kept in baseline_positives:
        assert any(
            point.x == kept.x and point.y == kept.y and point.polarity == "positive"
            for point in positives
        )
    assert len(positives) == len(baseline_positives) + 3
    proposal = window.controller.last_depth_guidance
    assert proposal is not None
    proposal_points = (*proposal.positive_points, *proposal.negative_points)
    proposal_keys = {guidance_point_key(point) for point in proposal_points}
    assert proposal_keys == set(window.controller.depth_guidance_point_keys)
    assert proposal_keys <= {guidance_point_key(point) for point in points}
    if window.controller.depth_bbox_owned:
        assert proposal.bounding_region == (
            window.controller.active_shot.smart_layers[0].artist_intent.bounding_region
        )
    assert window.depth_assist_panel.guidance_positive_label.text() == str(
        len(proposal.positive_points)
    )
    assert window.depth_assist_panel.guidance_negative_label.text() == str(
        len(proposal.negative_points)
    )
    assert window.viewer.overlay_caption == "Object proposal"
    assert np.array_equal(window.viewer.original_frame, original)


def test_object_select_hud_stages_and_failure_reason(tmp_path: Path, qtbot: QtBot) -> None:
    window = _loaded_window(tmp_path, qtbot)
    original = np.ascontiguousarray(window.viewer.original_frame)
    window._acknowledge_object_select(8, 6)
    assert window.viewer.interaction_hud == ("Object selected", "Analyzing depth…")
    window._on_one_click_status_changed(ONE_CLICK_STATUS_ANALYZING_DEPTH)
    assert window.viewer.interaction_hud == ("Object selected", "Analyzing depth…")
    window._on_one_click_status_changed(ONE_CLICK_STATUS_BUILDING_REGION)
    assert window.viewer.interaction_hud == ("Building region…", "")
    window._on_one_click_status_changed(ONE_CLICK_STATUS_PREPARING_GUIDANCE)
    assert window.viewer.interaction_hud == ("Preparing guidance…", "")
    window._on_one_click_status_changed(ONE_CLICK_STATUS_GENERATING_HYPOTHESIS)
    assert window.viewer.interaction_hud == ("Generating proposal…", "")
    window._on_one_click_status_changed(ONE_CLICK_STATUS_READY_FOR_REVIEW)
    assert window.viewer.interaction_hud == ("Ready for review", "")
    window.controller._last_one_click_failure_reason = "SAM backend unavailable"
    window._on_one_click_status_changed(ONE_CLICK_STATUS_FAILED)
    assert window.viewer.interaction_hud == (
        "Object proposal failed",
        "SAM backend unavailable",
    )
    window._on_one_click_status_changed(ONE_CLICK_STATUS_CANCELLED)
    assert window.viewer.interaction_hud == ("Cancelled", "")
    window.viewer.set_interaction_hud("stale")
    window._set_click_tool(ClickTool.INCLUDE)
    assert window.viewer.interaction_hud is None
    assert np.array_equal(window.viewer.original_frame, original)


def test_depth_guide_caption_distinct_from_proposal(tmp_path: Path, qtbot: QtBot) -> None:
    window = _loaded_window(tmp_path, qtbot)
    region = np.zeros((20, 30), dtype=bool)
    region[4:10, 4:12] = True
    window.viewer.set_depth_region_mask(region)
    assert window.viewer.overlay_caption == "Depth guide"
    hypothesis = np.zeros((20, 30), dtype=np.uint8)
    hypothesis[3:14, 3:16] = 255
    window.viewer.set_mask_overlay(hypothesis)
    assert window.viewer.overlay_caption == "Object proposal"


def test_shift_modifier_detected_from_viewer(tmp_path: Path, qtbot: QtBot) -> None:
    window = _loaded_window(tmp_path, qtbot)
    window.viewer.resize(640, 360)
    window.viewer._update_display_rect()
    qtbot.waitUntil(lambda: not window.viewer._display_rect.isEmpty(), timeout=2000)
    captured: list[bool] = []
    window.controller.start_one_click_proposal = (  # type: ignore[method-assign]
        lambda *args, **kwargs: False
    )
    window.controller.extend_one_click_selection = (  # type: ignore[method-assign]
        lambda *args, **kwargs: captured.append(True) or True
    )
    _click_viewer_at(window.viewer, shift=True)
    assert window.viewer.last_click_shift is True
    assert captured == [True]


def test_controller_guidance_changed_refreshes_viewer_and_summary(
    tmp_path: Path, qtbot: QtBot
) -> None:
    window = _loaded_window(tmp_path, qtbot)
    window.viewer.set_guidance([], None, SkeletonGuidance())
    window.guidance_summary.setText("No guidance")
    point = GuidancePoint(x=0.42, y=0.31, polarity="positive")
    box = BoundingRegion(x=0.1, y=0.2, width=0.4, height=0.3)
    assert (
        window.controller.update_artist_guidance([point], box, SkeletonGuidance())
        is not None
    )
    assert len(window.viewer.points) == 1
    assert window.viewer.points[0].x == point.x
    assert window.viewer.points[0].y == point.y
    assert window.viewer.bounding_region is not None
    assert window.viewer.bounding_region.width == box.width
    assert "+1" in window.guidance_summary.text()
    assert "region set" in window.guidance_summary.text()


def test_manual_include_does_not_recurse_guidance_changed(
    tmp_path: Path, qtbot: QtBot
) -> None:
    window = _loaded_window(tmp_path, qtbot)
    window.viewer.resize(640, 360)
    window.viewer._update_display_rect()
    qtbot.waitUntil(lambda: not window.viewer._display_rect.isEmpty(), timeout=2000)
    saves = {"n": 0}
    original_save = window.controller.update_artist_guidance

    def wrapped_save(*args: object, **kwargs: object) -> object:
        saves["n"] += 1
        assert saves["n"] < 4
        return original_save(*args, **kwargs)

    window.controller.update_artist_guidance = wrapped_save  # type: ignore[method-assign]
    window._set_click_tool(ClickTool.INCLUDE)
    _click_viewer_at(window.viewer, dx=-12)
    assert saves["n"] == 1
    assert len(window.viewer.points) == 1
    assert window.controller.active_shot is not None
    stored = window.controller.active_shot.smart_layers[0].artist_intent.points
    assert len(stored) == 1
    assert "+1" in window.guidance_summary.text()
