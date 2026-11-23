from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication, QLabel, QMessageBox, QWidget

from nova_layer.adapters.persistence.json_store import JsonProjectStore
from nova_layer.app.project_controller import (
    ONE_CLICK_STATUS_GENERATING_HYPOTHESIS,
    ProjectController,
)
from nova_layer.domain.models import (
    ArtistIntent,
    GuidancePoint,
    MediaLinkState,
    MediaReference,
    Project,
    Sequence,
    Shot,
    SmartLayer,
)
from nova_layer.object_workflow.application.workspace_manager import WorkspaceManager
from nova_layer.ui.guidance_viewer import ClickTool
from nova_layer.ui.main_window import APP_STYLESHEET, apply_app_theme
from nova_layer.ui.workspace import WorkspaceWindow


def _workspace(tmp_path: Path, qtbot: object) -> WorkspaceWindow:
    WorkspaceManager.reset_shared_for_tests()
    workspace = WorkspaceManager(tmp_path / "workspace.json")
    workspace.load()
    root = tmp_path / "proj"
    root.mkdir()
    controller = ProjectController()
    assert controller.create_project("Workspace Smoke", root) is not None
    window = WorkspaceWindow(controller, workspace=workspace)
    apply_app_theme(window)
    qtbot.addWidget(window)  # type: ignore[attr-defined]
    window.show()
    return window


def _left(window: QWidget, child: QWidget) -> int:
    return child.mapTo(window, child.rect().topLeft()).x()


def test_workspace_has_view_color_settings_and_header_controls(
    qtbot: object,
    tmp_path: Path,
) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.windowTitle() == "Workspace Smoke — NOVA Layer"
    assert window.import_button.isVisible()
    assert window.open_button.isVisible()
    assert window.color_settings_action is not None
    menus = [action.text() for action in window.menuBar().actions()]
    assert any("View" in text for text in menus)


def test_primary_workflow_order_and_project_first(qtbot: object, tmp_path: Path) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.primary_workflow_order == (
        "openProjectButton",
        "importMediaButton",
        "objectSelectButton",
        "regionSelectButton",
        "includeButton",
        "excludeButton",
        "boneButton",
        "generateProposalButton",
        "acceptHypothesisButton",
        "propagateButton",
    )
    assert _left(window, window.open_button) < _left(window, window.import_button)
    assert _left(window, window.import_button) < _left(
        window, window.click_tool_buttons[ClickTool.OBJECT_SELECT]
    )
    assert _left(window, window.click_tool_buttons[ClickTool.OBJECT_SELECT]) < _left(
        window, window.click_tool_buttons[ClickTool.REGION]
    )
    assert _left(window, window.click_tool_buttons[ClickTool.INCLUDE]) < _left(
        window, window.click_tool_buttons[ClickTool.EXCLUDE]
    )
    assert window.click_tool_buttons[ClickTool.INCLUDE].geometry().y() > window.click_tool_buttons[
        ClickTool.OBJECT_SELECT
    ].geometry().y()
    assert window.accept_button.geometry().y() > window.generate_button.geometry().y()
    assert window.propagate_button.geometry().y() == window.accept_button.geometry().y()
    captions = [
        label.text()
        for label in window.workflow_bar.findChildren(QLabel)
        if label.objectName() == "workflowGroupCaption"
    ]
    assert captions == [
        "PROJECT",
        "SELECT",
        "REFINE",
        "GENERATE",
        "REVIEW",
        "PROPAGATE",
        "OUTPUT",
    ]


def test_advanced_actions_not_on_primary_row(qtbot: object, tmp_path: Path) -> None:
    window = _workspace(tmp_path, qtbot)
    assert window.advanced_button.parent() is window.workflow_bar
    assert window.body_25_button.parent().objectName() == "advancedWorkflowHost"
    assert window.auto_fuse_pose_button.parent().objectName() == "advancedWorkflowHost"
    assert window.correct_pose_button.parent().objectName() == "advancedWorkflowHost"
    host = window.body_25_button.parent()
    assert host is not None
    assert host.maximumWidth() == 0


def test_workflow_fits_laptop_widths_without_hiding_project(
    qtbot: object,
    tmp_path: Path,
) -> None:
    window = _workspace(tmp_path, qtbot)
    for width, height in ((1280, 800), (1440, 900), (1728, 1117)):
        window.resize(width, height)
        qtbot.wait(20)
        for widget in (
            window.open_button,
            window.import_button,
            window.click_tool_buttons[ClickTool.OBJECT_SELECT],
            window.click_tool_buttons[ClickTool.INCLUDE],
            window.click_tool_buttons[ClickTool.EXCLUDE],
            window.generate_button,
            window.accept_button,
            window.reject_button,
        ):
            assert widget.isVisible()
            geo = widget.geometry()
            mapped = widget.mapTo(window.workflow_bar, geo.topLeft())
            assert mapped.x() >= 0
            assert mapped.x() + widget.width() <= window.workflow_bar.width() + 24
            window_x = widget.mapTo(window, geo.topLeft()).x()
            assert window_x + widget.width() <= width + 8
        assert window.viewer.width() >= 400


def test_generate_disabled_until_guidance(qtbot: object, tmp_path: Path) -> None:
    window = _workspace(tmp_path, qtbot)
    assert not window.click_tool_buttons[ClickTool.OBJECT_SELECT].isEnabled()
    assert not window.generate_button.isEnabled()
    assert window.accept_button.isVisible()
    assert not window.accept_button.isEnabled()
    assert window.propagate_button.isVisible()
    assert not window.propagate_button.isEnabled()


def test_project_and_media_switch_controls_are_disabled_while_processing(
    qtbot: object,
    tmp_path: Path,
) -> None:
    window = _workspace(tmp_path, qtbot)
    window.relink_button.setVisible(True)
    window.relink_button.setEnabled(True)

    window._processing_started("interactive_hypothesis")

    assert not window.open_button.isEnabled()
    assert not window.import_button.isEnabled()
    assert not window.relink_button.isEnabled()
    assert not window.viewer.isEnabled()
    assert not window.apply_button.isEnabled()
    assert not window.advanced_button.isEnabled()
    assert all(not button.isEnabled() for button in window.click_tool_buttons.values())

    # Depth completion can synchronously start the one-click SAM job. The
    # outer completion must not re-enable state-switch controls underneath it.
    window.controller._last_one_click_status = ONE_CLICK_STATUS_GENERATING_HYPOTHESIS
    window._processing_finished("depth_analysis")
    assert window.cancel_button.isVisible()
    assert not window.open_button.isEnabled()
    assert not window.import_button.isEnabled()
    assert not window.relink_button.isEnabled()

    window._reset_processing_ui()

    assert window.open_button.isEnabled()
    assert window.import_button.isEnabled()
    assert window.relink_button.isEnabled()
    assert window.viewer.isEnabled()
    assert not window.apply_button.isEnabled()
    assert window.advanced_button.isEnabled()


def test_recovery_clears_stale_pixels_and_disables_unlinked_media(
    qtbot: object,
    tmp_path: Path,
) -> None:
    window = _workspace(tmp_path, qtbot)
    project = window.controller.project
    assert project is not None
    project.sequences = [
        Sequence(
            shots=[
                Shot(
                    media=MediaReference(
                        relative_path="media/missing.mov",
                        source_path=str(tmp_path / "missing.mov"),
                        fingerprint="sha256:missing",
                        frame_count=1,
                        frame_rate=24.0,
                        width=12,
                        height=8,
                        link_state=MediaLinkState.MISSING,
                    ),
                    range_start=0,
                    range_end=0,
                    master_frame=0,
                )
            ]
        )
    ]
    window.viewer.set_frame(np.full((8, 12, 3), 219, dtype=np.uint8))
    window.viewer.set_mask_overlay(np.full((8, 12), 255, dtype=np.uint8))
    window.depth_assist_panel.clear_depth_guidance_button.setEnabled(True)
    window.viewer.blockSignals(True)
    try:
        window.viewer.set_guidance(
            [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
            None,
        )
    finally:
        window.viewer.blockSignals(False)

    window._project_recovered(project)

    assert window.viewer.original_frame is None
    assert window.viewer._mask_overlay is None
    assert not window.viewer.points
    assert not window.depth_assist_panel.clear_depth_guidance_button.isEnabled()
    assert not window.timeline.isEnabled()
    assert not window.click_tool_buttons[ClickTool.OBJECT_SELECT].isEnabled()
    assert not window.generate_button.isEnabled()
    assert "relinked" in window.statusBar().currentMessage()


@pytest.mark.parametrize(
    ("answer", "method_name"),
    (
        (QMessageBox.StandardButton.Yes, "restore_recovery"),
        (QMessageBox.StandardButton.No, "discard_recovery"),
    ),
)
def test_failed_recovery_action_remains_available_for_explicit_retry(
    answer: QMessageBox.StandardButton,
    method_name: str,
    qtbot: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _workspace(tmp_path, qtbot)
    package = window.controller.package_path
    assert package is not None
    journal = window.controller._store.recovery_path(package)
    journal.write_text("{}", encoding="utf-8")
    outcomes = iter((False, True))
    calls: list[str] = []

    def resolve() -> bool:
        calls.append(method_name)
        return next(outcomes)

    monkeypatch.setattr(window.controller, method_name, resolve)
    monkeypatch.setattr(
        QMessageBox,
        "question",
        staticmethod(lambda *args, **kwargs: answer),
    )

    window._recovery_available(str(journal))

    assert calls == [method_name]
    assert window.recovery_action.isVisible()
    assert window._pending_recovery_journal == str(journal)
    assert "Resolve Recovery Data" in window.statusBar().currentMessage()

    window.recovery_action.trigger()

    assert calls == [method_name, method_name]
    assert not window.recovery_action.isVisible()
    assert window._pending_recovery_journal is None


def test_programmatic_shot_guidance_does_not_save_and_failed_edit_resyncs(
    qtbot: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    window = _workspace(tmp_path, qtbot)
    project = window.controller.project
    assert project is not None
    original = GuidancePoint(x=0.25, y=0.4, polarity="positive")
    layer = SmartLayer(
        artist_intent=ArtistIntent(master_frame=0, points=[original]),
    )
    shot = Shot(
        media=MediaReference(
            relative_path="media/source.mov",
            source_path=str(tmp_path / "source.mov"),
            fingerprint="sha256:source",
            frame_count=1,
            frame_rate=24.0,
            width=12,
            height=8,
        ),
        range_start=0,
        range_end=0,
        master_frame=0,
        smart_layers=[layer],
    )
    project.sequences = [Sequence(shots=[shot])]
    calls: list[list[GuidancePoint]] = []

    def fail_save(
        points: list[GuidancePoint],
        _bounding_region: object,
        _skeleton_guidance: object,
    ) -> None:
        calls.append(list(points))
        return None

    monkeypatch.setattr(window.controller, "update_artist_guidance", fail_save)

    window.set_shot(shot)

    assert not calls
    assert window.viewer.points == [original]

    edited = GuidancePoint(x=0.75, y=0.6, polarity="negative")
    window.viewer.set_guidance([edited], None)

    assert calls == [[edited]]
    assert window.viewer.points == [original]


def test_media_identity_change_clears_frame_bound_overlays(
    qtbot: object,
    tmp_path: Path,
) -> None:
    window = _workspace(tmp_path, qtbot)
    project = window.controller.project
    assert project is not None
    shot = Shot(
        media=MediaReference(
            relative_path="media/first.mov",
            source_path=str(tmp_path / "first.mov"),
            fingerprint="sha256:first",
            frame_count=1,
            frame_rate=24.0,
            width=12,
            height=8,
        ),
        range_start=0,
        range_end=0,
        master_frame=0,
    )
    project.sequences = [Sequence(shots=[shot])]
    window.set_shot(shot)
    frame = np.full((8, 12, 3), 33, dtype=np.uint8)
    window.viewer.set_frame(frame)
    window.viewer.set_false_color_frame(frame)
    window.viewer.set_depth_overlay(np.full((8, 12), 127, dtype=np.uint8))
    window.viewer.set_mask_overlay(np.full((8, 12), 255, dtype=np.uint8))

    replacement_media = shot.media.model_copy(
        update={
            "relative_path": "media/second.mov",
            "source_path": str(tmp_path / "second.mov"),
            "fingerprint": "sha256:second",
        },
        deep=True,
    )
    replacement = shot.model_copy(update={"media": replacement_media}, deep=True)
    project.sequences[0].shots[0] = replacement

    window.set_shot(replacement)

    assert window.viewer.original_frame is None
    assert window.viewer._false_color_frame is None
    assert window.viewer._depth_grayscale is None
    assert window.viewer._mask_overlay is None


def test_opening_smart_layer_project_preserves_recovery_until_user_choice(
    qtbot: object,
    tmp_path: Path,
) -> None:
    media = MediaReference(
        relative_path="media/missing.mov",
        source_path=str(tmp_path / "missing.mov"),
        fingerprint="sha256:missing",
        frame_count=1,
        frame_rate=24.0,
        width=12,
        height=8,
        link_state=MediaLinkState.MISSING,
    )
    project = Project(
        name="Journal Guard",
        sequences=[
            Sequence(
                shots=[
                    Shot(
                        media=media,
                        range_start=0,
                        range_end=0,
                        master_frame=0,
                        smart_layers=[
                            SmartLayer(
                                artist_intent=ArtistIntent(
                                    master_frame=0,
                                    points=[
                                        GuidancePoint(
                                            x=0.4,
                                            y=0.5,
                                            polarity="positive",
                                        )
                                    ],
                                )
                            )
                        ],
                    )
                ]
            )
        ],
    )
    store = JsonProjectStore()
    package = tmp_path / project.package_name
    store.save(project, package)
    recovery = store.recovery_path(package)
    recovery.write_bytes((package / "manifest.json").read_bytes())
    controller = ProjectController(store=store)
    windows: list[WorkspaceWindow] = []

    def create_workspace(_project: Project) -> None:
        manager = WorkspaceManager(tmp_path / "journal-workspace.json")
        manager.load()
        window = WorkspaceWindow(controller, workspace=manager)
        qtbot.addWidget(window)  # type: ignore[attr-defined]
        controller.recovery_available.disconnect(window._recovery_available)
        windows.append(window)

    notices: list[str] = []
    controller.project_changed.connect(create_workspace)
    controller.recovery_available.connect(notices.append)

    assert controller.open_project(package) is not None

    assert len(windows) == 1
    assert recovery.is_file()
    assert notices == [str(recovery)]
    expected_points = project.sequences[0].shots[0].smart_layers[0].artist_intent.points
    assert windows[0].viewer.points == expected_points


def _bright_pixel_ratio(widget: QWidget) -> float:
    image = widget.grab().toImage()
    bright = 0
    total = 0
    for y in range(0, image.height(), 2):
        for x in range(0, image.width(), 2):
            color = QColor(image.pixel(x, y))
            luma = (0.2126 * color.red() + 0.7152 * color.green() + 0.0722 * color.blue()) / 255.0
            total += 1
            if luma >= 0.42:
                bright += 1
    return bright / max(total, 1)


def test_app_stylesheet_covers_toolbuttons_labels_and_inputs() -> None:
    sheet = APP_STYLESHEET
    assert "QLabel {" in sheet
    assert "QToolButton" in sheet
    assert "QToolButton:disabled" in sheet
    assert "QToolButton:checked" in sheet
    assert "QToolButton:focus" in sheet
    assert "QMenu {" in sheet
    assert "QLineEdit" in sheet
    assert "QAbstractSpinBox" in sheet
    assert "min-height: 24px" in sheet
    assert "max-height: 28px" in sheet


def test_workflow_chrome_has_light_text_on_dark_background(
    qtbot: object,
    tmp_path: Path,
) -> None:
    window = _workspace(tmp_path, qtbot)
    app = QApplication.instance()
    assert app is not None
    assert app.style().objectName().lower() == "fusion"
    qtbot.wait(30)
    object_select = window.click_tool_buttons[ClickTool.OBJECT_SELECT]
    include = window.click_tool_buttons[ClickTool.INCLUDE]
    captions = [
        label
        for label in window.workflow_bar.findChildren(QLabel)
        if label.objectName() == "workflowGroupCaption"
    ]
    inspector_labels = [
        child
        for child in window.findChildren(QLabel)
        if child.isVisible() and child.text() in {"Media", "TIMELINE"}
    ]
    sampled = (object_select, include, window.generate_button, *captions[:2], *inspector_labels)
    for widget in sampled:
        assert widget.isVisible()
        assert _bright_pixel_ratio(widget) >= 0.04
    assert object_select.height() <= 32
    assert include.height() <= 32
