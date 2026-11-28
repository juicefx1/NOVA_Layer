from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QDockWidget,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStatusBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from nova_layer.adapters.color.settings import ResolvedColorSettings
from nova_layer.adapters.media.image_sequence_reader import sequence_first_frame_number
from nova_layer.adapters.persistence.safe_paths import (
    UnsafePackagePathError,
    assert_path_outside_root,
)
from nova_layer.app.depth_assist_telemetry import (
    EVENT_ANALYZE_SCENE,
    EVENT_BBOX_CHANGED,
    EVENT_DEPTH_ASSIST_APPLIED,
    EVENT_DEPTH_GUIDANCE_CLEARED,
    EVENT_DEPTH_REGION_PICKED,
    EVENT_GENERATE_HYPOTHESIS,
    EVENT_HYPOTHESIS_ACCEPTED,
    EVENT_HYPOTHESIS_REJECTED,
    EVENT_MANUAL_NEGATIVE,
    EVENT_MANUAL_POSITIVE,
    EVENT_ONE_CLICK_DEPTH_ANALYSIS,
    EVENT_ONE_CLICK_DEPTH_CACHE_HIT,
    EVENT_ONE_CLICK_GUIDANCE_APPLIED,
    EVENT_ONE_CLICK_HYPOTHESIS_STARTED,
    EVENT_ONE_CLICK_PROPOSAL_CANCELLED,
    EVENT_ONE_CLICK_PROPOSAL_FAILED,
    EVENT_ONE_CLICK_PROPOSAL_READY,
    EVENT_ONE_CLICK_PROPOSAL_STARTED,
    EVENT_ONE_CLICK_REGION_CREATED,
    EVENT_REFINE_ROUND_STARTED,
    EVENT_TOLERANCE_CHANGED,
    DepthAssistTelemetryRecorder,
    export_session_json,
    summarize_depth_assist_session,
)
from nova_layer.app.effective_color_settings import (
    EffectiveColorApplication,
    apply_effective_color_settings,
)
from nova_layer.app.false_color import FalseColorMode, FalseColorSettings, legend_for_mode
from nova_layer.app.pixel_inspection import empty_pixel_inspection
from nova_layer.app.project_controller import (
    ONE_CLICK_STATUS_ANALYZING_DEPTH,
    ONE_CLICK_STATUS_BUILDING_REGION,
    ONE_CLICK_STATUS_CANCELLED,
    ONE_CLICK_STATUS_FAILED,
    ONE_CLICK_STATUS_GENERATING_HYPOTHESIS,
    ONE_CLICK_STATUS_IN_PROGRESS,
    ONE_CLICK_STATUS_INVALID,
    ONE_CLICK_STATUS_PREPARING_GUIDANCE,
    ONE_CLICK_STATUS_READY_FOR_REVIEW,
    ProjectController,
)
from nova_layer.domain.models import (
    BoundingRegion,
    GuidancePoint,
    MaturityState,
    MediaLinkState,
    Project,
    Shot,
    SkeletonFusionCandidate,
    SkeletonGuidance,
    SmartLayerRender,
)
from nova_layer.domain.skeleton_presets import openpose_body_25_preset
from nova_layer.object_workflow.application.workspace_manager import WorkspaceManager
from nova_layer.ui.alpha_edge_settings_dialog import AlphaEdgeSettingsDialog
from nova_layer.ui.color_pipeline_diagnostics_dialog import ColorPipelineDiagnosticsDialog
from nova_layer.ui.color_settings_dialog import ColorSettingsDialog
from nova_layer.ui.depth_assist_panel import DepthAssistPanel
from nova_layer.ui.false_color_controls import FalseColorControlsPanel
from nova_layer.ui.frame_numbers import FrameSpinBox
from nova_layer.ui.guidance_viewer import ClickTool, GuidanceMode, GuidanceViewer
from nova_layer.ui.histogram_panel import HistogramPanel
from nova_layer.ui.lifecycle_timeline import LifecycleTimeline
from nova_layer.ui.performance_hud import (
    PerformanceHudSettings,
    format_performance_hud_lines,
    format_performance_hud_text,
)
from nova_layer.ui.pixel_inspector import PixelInspectorPanel
from nova_layer.ui.validation_dialog import CorrectionDialog, ValidationDialog

logger = logging.getLogger(__name__)


def render_combo_label(
    render: SmartLayerRender,
    *,
    range_start: int,
    range_end: int,
) -> str:
    """Inspector combo text: version, stored frame span, Historical if off-range."""
    label = f"Render v{render.version:04d} · {render.frame_start}–{render.frame_end}"
    if (render.frame_start, render.frame_end) != (range_start, range_end):
        label += " · Historical"
    if render.protected:
        label += " · Protected"
    return label


_PROCESSING_JOB_LABELS = {
    "smart_layer_export": "Smart Layer Export",
    "smart_layer_render": "Smart Layer Render",
    "bidirectional_propagation": "Propagation",
    "background_removal_clip": "Background Removal Clip",
    "background_removal_preview": "Background Removal Preview",
    "depth_analysis": "Depth Analysis",
    "interactive_hypothesis": "Object Proposal",
}

OBJECT_SELECTED_STATUS = "Object selected — analyzing…"

_WORKFLOW_BAR_STYLE = """
QWidget#workflowBar QPushButton,
QWidget#workflowBar QToolButton {
    min-height: 24px;
    max-height: 28px;
    padding: 1px 8px;
    font-size: 12px;
    color: #f5f7fa;
    background: #242a35;
    border: 1px solid #3a4352;
}
QWidget#workflowBar QPushButton:disabled,
QWidget#workflowBar QToolButton:disabled {
    color: #8b95a5;
    background: #1a1e26;
}
QWidget#workflowBar QPushButton:checked,
QWidget#workflowBar QToolButton:checked {
    color: #ffffff;
    background: #5d72f2;
}
QWidget#workflowBar QLabel#workflowGroupCaption {
    color: #c5cdd8;
    font-size: 9px;
    font-weight: 700;
    letter-spacing: 0.7px;
    padding: 0 2px 0 8px;
}
"""

_ONE_CLICK_STATUS_UI = {
    ONE_CLICK_STATUS_ANALYZING_DEPTH: "Analyzing depth…",
    ONE_CLICK_STATUS_BUILDING_REGION: "Building region…",
    ONE_CLICK_STATUS_PREPARING_GUIDANCE: "Preparing guidance…",
    ONE_CLICK_STATUS_GENERATING_HYPOTHESIS: "Generating proposal…",
    ONE_CLICK_STATUS_READY_FOR_REVIEW: (
        "Proposal ready — Accept, Reject, or use Include / Exclude to refine."
    ),
    ONE_CLICK_STATUS_FAILED: ("Object proposal failed — try Include/Exclude or Depth Assist."),
    ONE_CLICK_STATUS_INVALID: ("Object proposal failed — try Include/Exclude or Depth Assist."),
    ONE_CLICK_STATUS_IN_PROGRESS: "Object proposal already in progress",
    ONE_CLICK_STATUS_CANCELLED: "Cancelled",
}

_CLICK_TOOL_TO_GUIDANCE = {
    ClickTool.OBJECT_SELECT: GuidanceMode.NAVIGATE,
    ClickTool.INCLUDE: GuidanceMode.POSITIVE,
    ClickTool.EXCLUDE: GuidanceMode.NEGATIVE,
    ClickTool.REGION: GuidanceMode.BOUNDING_REGION,
    ClickTool.BONE: GuidanceMode.SKELETON,
}


class WorkspaceWindow(QMainWindow):
    def __init__(
        self,
        controller: ProjectController,
        *,
        workspace: WorkspaceManager | None = None,
    ) -> None:
        super().__init__()
        from nova_layer.ui.main_window import apply_app_theme

        apply_app_theme(self)
        project = controller.project
        if project is None:
            raise ValueError("Workspace requires an active project")
        self.controller = controller
        self._workspace = workspace or WorkspaceManager.shared()
        self._depth_study_recorder = DepthAssistTelemetryRecorder()
        self._study_last_points: tuple[tuple[float, float, str], ...] = ()
        self._study_last_bbox: BoundingRegion | None = None
        self._study_saw_hypothesis = False
        self._click_tool = ClickTool.OBJECT_SELECT
        self._object_select_extending = False
        self._syncing_controller_guidance = False
        self._last_color_application: EffectiveColorApplication | None = None
        self.validation_dialog: ValidationDialog | None = None
        self.correction_dialog: CorrectionDialog | None = None
        self._pending_frame = 0
        self._current_frame = 0
        # Source frame number of index 0 (e.g. 180 for frame_0180.png); display only.
        self._frame_offset = 0
        self._frame_offset_signature: tuple[object, ...] | None = None
        # Latest alpha preview (frame index, straight RGBA) and how to display it.
        self._matte_preview: tuple[int, NDArray[np.uint8]] | None = None
        self._matte_view_mode = "composite"
        self._source_frame: tuple[int, NDArray[np.uint8]] | None = None
        self._displayed_media_signature: tuple[str, str | None, str] | None = None
        self._pending_skeleton_correction: SkeletonGuidance | None = None
        self._scrub_timer = QTimer(self)
        self._scrub_timer.setSingleShot(True)
        self._scrub_timer.setInterval(45)
        self._scrub_timer.timeout.connect(self._request_pending_frame)
        self._pixel_hover_xy: tuple[int, int] | None = None
        self._pixel_inspect_pending: tuple[int, int] | None = None
        self._pixel_inspect_timer = QTimer(self)
        self._pixel_inspect_timer.setSingleShot(True)
        self._pixel_inspect_timer.setInterval(33)
        self._pixel_inspect_timer.timeout.connect(self._flush_pixel_inspection)
        self._last_pixel_inspection_key: tuple[str, int, int, int] | None = None
        self._histogram_refresh_timer = QTimer(self)
        self._histogram_refresh_timer.setSingleShot(True)
        self._histogram_refresh_timer.setInterval(150)
        self._histogram_refresh_timer.timeout.connect(self._flush_histogram_refresh)
        self._false_color_settings = FalseColorSettings()
        self._false_color_refresh_timer = QTimer(self)
        self._false_color_refresh_timer.setSingleShot(True)
        self._false_color_refresh_timer.setInterval(120)
        self._false_color_refresh_timer.timeout.connect(self._flush_false_color_refresh)
        self._performance_hud_settings = PerformanceHudSettings()
        self._performance_hud_timer = QTimer(self)
        self._performance_hud_timer.setSingleShot(True)
        self._performance_hud_timer.setInterval(250)
        self._performance_hud_timer.timeout.connect(self._flush_performance_hud)
        self._last_performance_hud_signature: str | None = None
        self._pending_recovery_journal: str | None = None
        self._shutdown_controller_on_close = True
        self.setObjectName("workspaceWindow")
        self.setWindowTitle(f"{project.name} — NOVA Layer")
        self.resize(1280, 800)
        self.setMinimumSize(1024, 640)
        self._build_menus()
        self._build_pixel_inspector_dock()
        self._build_histogram_dock()
        self._build_false_color_dock()
        self._build_depth_assist_dock()

        root = QWidget()
        outer = QVBoxLayout(root)
        outer.setContentsMargins(12, 10, 12, 8)
        outer.setSpacing(8)

        outer.addLayout(self._build_header(project))
        outer.addLayout(self._build_content())
        outer.addWidget(self._build_timeline())
        self.setCentralWidget(root)
        self._wire_pixel_inspector()
        self._wire_histogram_panel()
        self._wire_false_color_panel()
        self._wire_depth_assist_panel()

        status = QStatusBar()
        status.showMessage("Ready — import media to begin")
        self.setStatusBar(status)

        self._apply_effective_color_settings()

        controller.shot_changed.connect(self.set_shot)
        controller.frame_ready.connect(self.set_frame)
        controller.hypothesis_ready.connect(self._show_hypothesis)
        controller.hypothesis_state_changed.connect(self._set_hypothesis_state)
        controller.validation_ready.connect(self._show_validation_ready)
        controller.validation_state_changed.connect(self._validation_state_changed)
        controller.correction_applied.connect(self._mask_correction_applied)
        controller.mask_correction_removed.connect(self._mask_correction_removed)
        controller.smart_layer_render_ready.connect(self._smart_layer_render_ready)
        controller.background_removal_preview_ready.connect(self._background_removal_preview_ready)
        controller.smart_layer_export_ready.connect(self._smart_layer_export_ready)
        controller.production_ready_changed.connect(self._production_ready_changed)
        controller.render_integrity_ready.connect(self._render_integrity_ready)
        controller.render_protection_changed.connect(self._render_protection_changed)
        controller.render_comparison_ready.connect(self._render_comparison_ready)
        controller.render_deleted.connect(self._render_deleted)
        controller.benchmark_case_exported.connect(self._benchmark_case_exported)
        controller.depth_pose_case_exported.connect(self._depth_pose_case_exported)
        controller.skeleton_tracking_ready.connect(self._skeleton_tracking_ready)
        controller.skeleton_correction_applied.connect(self._skeleton_correction_applied)
        controller.skeleton_correction_removed.connect(self._skeleton_correction_removed)
        controller.skeleton_retracking_ready.connect(self._skeleton_retracking_ready)
        controller.depth_analysis_started.connect(self._depth_analysis_started)
        controller.depth_analysis_ready.connect(self._depth_analysis_ready)
        controller.depth_analysis_failed.connect(self._depth_analysis_failed)
        controller.depth_analysis_cancelled.connect(self._depth_analysis_cancelled)
        controller.depth_region_ready.connect(self._depth_region_ready)
        controller.depth_region_cleared.connect(self._depth_region_cleared)
        controller.depth_guidance_applied.connect(self._depth_guidance_applied)
        controller.depth_guidance_cleared.connect(self._depth_guidance_cleared)
        controller.one_click_status_changed.connect(self._on_one_click_status_changed)
        controller.error_occurred.connect(self._on_controller_error)
        controller.skeleton_fusion_candidate_ready.connect(self._review_skeleton_fusion)
        controller.skeleton_fusion_reviewed.connect(self._skeleton_fusion_reviewed)
        controller.processing_started.connect(self._processing_started)
        controller.processing_progress.connect(self._processing_progress)
        controller.processing_finished.connect(self._processing_finished)
        controller.processing_cancelled.connect(self._processing_cancelled)
        controller.processing_failed.connect(self._processing_failed)
        controller.media_link_state_changed.connect(self._media_link_state_changed)
        controller.recovery_available.connect(self._recovery_available)
        controller.project_recovered.connect(self._project_recovered)
        controller.project_migrated.connect(self._project_migrated)
        controller.guidance_changed.connect(self._refresh_viewer_guidance_from_controller)
        if controller.active_shot is not None:
            self.set_shot(controller.active_shot)
        self._set_click_tool(ClickTool.OBJECT_SELECT)
        self._refresh_workflow_enabled()

    def _apply_effective_color_settings(self) -> EffectiveColorApplication:
        """Resolve project + workspace color settings and apply DisplayTransform."""
        application = apply_effective_color_settings(
            self.controller,
            self._workspace,
            project_root=self.controller.package_path,
        )
        self._last_color_application = application
        self._schedule_histogram_refresh()
        self._schedule_false_color_refresh()
        self._schedule_performance_hud_refresh()
        return application

    @property
    def last_resolved_color_settings(self) -> ResolvedColorSettings | None:
        if self._last_color_application is None:
            return None
        return self._last_color_application.resolved

    @property
    def color_resolve_warnings(self) -> tuple[str, ...]:
        resolved = self.last_resolved_color_settings
        if resolved is None:
            return ()
        return resolved.warnings

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        self.recovery_action = file_menu.addAction("Resolve Recovery Data…")
        self.recovery_action.setObjectName("recoveryAction")
        self.recovery_action.setVisible(False)
        self.recovery_action.triggered.connect(self._retry_recovery)

        view_menu = self.menuBar().addMenu("&View")
        self.color_settings_action = view_menu.addAction("Color Settings…")
        self.color_settings_action.setObjectName("colorSettingsAction")
        self.color_settings_action.triggered.connect(self._open_color_settings)
        self.color_pipeline_diagnostics_action = view_menu.addAction("Color Pipeline Diagnostics…")
        self.color_pipeline_diagnostics_action.setObjectName("colorPipelineDiagnosticsAction")
        self.color_pipeline_diagnostics_action.triggered.connect(
            self._open_color_pipeline_diagnostics
        )
        self.pixel_inspector_action = view_menu.addAction("Pixel Inspector")
        self.pixel_inspector_action.setObjectName("pixelInspectorAction")
        self.pixel_inspector_action.setCheckable(True)
        self.pixel_inspector_action.setChecked(False)
        self.pixel_inspector_action.toggled.connect(self._set_pixel_inspector_visible)
        self.histogram_action = view_menu.addAction("Histogram")
        self.histogram_action.setObjectName("histogramAction")
        self.histogram_action.setCheckable(True)
        self.histogram_action.setChecked(False)
        self.histogram_action.toggled.connect(self._set_histogram_visible)
        self.false_color_action = view_menu.addAction("False Color")
        self.false_color_action.setObjectName("falseColorAction")
        self.false_color_action.setCheckable(True)
        self.false_color_action.setChecked(False)
        self.false_color_action.toggled.connect(self._set_false_color_visible)
        self.depth_assist_action = view_menu.addAction("Depth Assist")
        self.depth_assist_action.setObjectName("depthAssistAction")
        self.depth_assist_action.setCheckable(True)
        self.depth_assist_action.setChecked(False)
        self.depth_assist_action.toggled.connect(self._set_depth_assist_visible)
        self.performance_hud_action = view_menu.addAction("Performance HUD")
        self.performance_hud_action.setObjectName("performanceHudAction")
        self.performance_hud_action.setCheckable(True)
        self.performance_hud_action.setChecked(False)
        self.performance_hud_action.toggled.connect(self._toggle_performance_hud)
        self.performance_hud_expanded_action = view_menu.addAction("Performance HUD Expanded")
        self.performance_hud_expanded_action.setObjectName("performanceHudExpandedAction")
        self.performance_hud_expanded_action.setCheckable(True)
        self.performance_hud_expanded_action.setChecked(False)
        self.performance_hud_expanded_action.toggled.connect(self._toggle_performance_hud_expanded)
        self._build_matte_view_menu(view_menu)

    def _build_matte_view_menu(self, view_menu: QMenu) -> None:
        """How alpha previews are shown: Alt+1…5, or M to cycle."""
        from nova_layer.app.alpha_extraction import MATTE_VIEW_LABELS, MATTE_VIEW_MODES

        menu = view_menu.addMenu("Matte View")
        menu.setObjectName("matteViewMenu")
        self._matte_view_group = QActionGroup(self)
        self._matte_view_group.setExclusive(True)
        self.matte_view_actions: dict[str, QAction] = {}
        for index, mode in enumerate(MATTE_VIEW_MODES, start=1):
            action = menu.addAction(MATTE_VIEW_LABELS[mode])
            action.setObjectName(f"matteView_{mode}")
            action.setCheckable(True)
            action.setShortcut(f"Alt+{index}")
            action.setChecked(mode == self._matte_view_mode)
            action.triggered.connect(lambda _checked=False, m=mode: self.set_matte_view_mode(m))
            self._matte_view_group.addAction(action)
            self.matte_view_actions[mode] = action
        menu.addSeparator()
        cycle = menu.addAction("Next Matte View")
        cycle.setObjectName("matteViewCycle")
        cycle.setShortcut("M")
        cycle.triggered.connect(self._cycle_matte_view)

    def set_matte_view_mode(self, mode: str) -> None:
        from nova_layer.app.alpha_extraction import MATTE_VIEW_MODES

        if mode not in MATTE_VIEW_MODES:
            raise ValueError(f"unknown matte view mode: {mode!r}")
        self._matte_view_mode = mode
        action = self.matte_view_actions.get(mode)
        if action is not None and not action.isChecked():
            action.setChecked(True)
        self._show_matte_preview()

    def _cycle_matte_view(self) -> None:
        from nova_layer.app.alpha_extraction import MATTE_VIEW_MODES

        index = MATTE_VIEW_MODES.index(self._matte_view_mode)
        self.set_matte_view_mode(MATTE_VIEW_MODES[(index + 1) % len(MATTE_VIEW_MODES)])

    def _show_matte_preview(self) -> bool:
        """Redraw the stored alpha preview if it belongs to the current frame."""
        from nova_layer.app.alpha_extraction import MATTE_VIEW_LABELS, render_matte_view

        preview = self._matte_preview
        if preview is None or preview[0] != self._current_frame:
            return False
        frame_number, rgba = preview
        source = self._source_frame
        plate = source[1] if source is not None and source[0] == frame_number else None
        self.viewer.set_frame(render_matte_view(rgba, self._matte_view_mode, source_rgb=plate))
        self.viewer.set_mask_overlay(None)
        self.frame_label.setText(
            f"Frame {self._frame_text(frame_number)} · Alpha preview · "
            f"{MATTE_VIEW_LABELS[self._matte_view_mode]} (M: next view)"
        )
        return True

    def _toggle_performance_hud(self, enabled: bool) -> None:
        self._performance_hud_settings = PerformanceHudSettings(
            enabled=bool(enabled),
            compact=self._performance_hud_settings.compact,
            opacity=self._performance_hud_settings.opacity,
        )
        if not enabled:
            self._performance_hud_timer.stop()
            self._last_performance_hud_signature = None
            self.viewer.clear_performance_hud()
            return
        self._refresh_performance_hud()

    def _toggle_performance_hud_expanded(self, expanded: bool) -> None:
        self._performance_hud_settings = PerformanceHudSettings(
            enabled=self._performance_hud_settings.enabled,
            compact=not bool(expanded),
            opacity=self._performance_hud_settings.opacity,
        )
        if self._performance_hud_settings.enabled:
            self._refresh_performance_hud()

    def _schedule_performance_hud_refresh(self, *, force: bool = False) -> None:
        if not self._performance_hud_settings.enabled:
            return
        if force:
            self._performance_hud_timer.start(0)
        elif not self._performance_hud_timer.isActive():
            self._performance_hud_timer.start()

    def _flush_performance_hud(self) -> None:
        if not self._performance_hud_settings.enabled:
            return
        self._refresh_performance_hud()

    def _refresh_performance_hud(self) -> None:
        if not self._performance_hud_settings.enabled:
            return
        diagnostics = self.controller.color_pipeline_diagnostics
        signature = format_performance_hud_text(
            diagnostics,
            compact=self._performance_hud_settings.compact,
        )
        if (
            signature == self._last_performance_hud_signature
            and self.viewer._performance_hud_enabled
        ):
            return
        lines = format_performance_hud_lines(
            diagnostics,
            compact=self._performance_hud_settings.compact,
        )
        self._last_performance_hud_signature = signature
        self.viewer.set_performance_hud(
            enabled=True,
            lines=lines,
            opacity=self._performance_hud_settings.opacity,
            signature=signature,
        )

    def _build_pixel_inspector_dock(self) -> None:
        self.pixel_inspector_panel = PixelInspectorPanel()
        self.pixel_inspector_dock = QDockWidget("Pixel Inspector", self)
        self.pixel_inspector_dock.setObjectName("pixelInspectorDock")
        self.pixel_inspector_dock.setWidget(self.pixel_inspector_panel)
        self.pixel_inspector_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.pixel_inspector_dock)
        self.pixel_inspector_dock.hide()
        self.pixel_inspector_dock.visibilityChanged.connect(
            self._on_pixel_inspector_visibility_changed
        )

    def _build_histogram_dock(self) -> None:
        self.histogram_panel = HistogramPanel()
        self.histogram_dock = QDockWidget("Histogram", self)
        self.histogram_dock.setObjectName("histogramDock")
        self.histogram_dock.setWidget(self.histogram_panel)
        self.histogram_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.histogram_dock)
        self.histogram_dock.hide()
        self.histogram_dock.visibilityChanged.connect(self._on_histogram_visibility_changed)

    def _build_false_color_dock(self) -> None:
        self.false_color_panel = FalseColorControlsPanel()
        self.false_color_dock = QDockWidget("False Color", self)
        self.false_color_dock.setObjectName("falseColorDock")
        self.false_color_dock.setWidget(self.false_color_panel)
        self.false_color_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.false_color_dock)
        self.false_color_dock.hide()
        self.false_color_dock.visibilityChanged.connect(self._on_false_color_visibility_changed)

    def _build_depth_assist_dock(self) -> None:
        self.depth_assist_panel = DepthAssistPanel()
        self.depth_assist_dock = QDockWidget("Depth Assist", self)
        self.depth_assist_dock.setObjectName("depthAssistDock")
        self.depth_assist_dock.setWidget(self.depth_assist_panel)
        self.depth_assist_dock.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea | Qt.DockWidgetArea.RightDockWidgetArea
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.depth_assist_dock)
        self.depth_assist_dock.hide()
        self.depth_assist_dock.visibilityChanged.connect(self._on_depth_assist_visibility_changed)
        self.depth_assist_panel.set_empty_state()

    def _wire_depth_assist_panel(self) -> None:
        panel = self.depth_assist_panel
        panel.analyze_requested.connect(self._request_depth_analysis)
        panel.cancel_requested.connect(self._on_depth_cancel_requested)
        panel.overlay_toggled.connect(self._on_depth_overlay_toggled)
        panel.opacity_changed.connect(self._on_depth_opacity_changed)
        panel.pick_toggled.connect(self._on_depth_pick_toggled)
        panel.one_click_toggled.connect(self._on_one_click_toggled)
        panel.tolerance_changed.connect(self._on_depth_tolerance_changed)
        panel.clear_region_requested.connect(self.controller.clear_depth_region)
        panel.assist_requested.connect(self._on_depth_assist_requested)
        panel.clear_depth_guidance_requested.connect(self._on_clear_depth_guidance)
        panel.study_mode_toggled.connect(self._on_depth_study_mode_toggled)
        panel.start_study_requested.connect(self._on_start_depth_study)
        panel.finish_study_requested.connect(self._on_finish_depth_study)
        panel.export_study_requested.connect(self._on_export_depth_study)
        self.viewer.depth_seed_clicked.connect(self._on_depth_seed_clicked)
        try:
            self.generate_button.clicked.disconnect()
        except (RuntimeError, TypeError):
            pass
        self.generate_button.clicked.connect(self._on_generate_hypothesis_clicked)

    def _study_media_fingerprint(self) -> str | None:
        shot = self.controller.active_shot
        if shot is None or shot.media is None:
            return None
        fingerprint = getattr(shot.media, "fingerprint", None)
        return None if fingerprint is None else str(fingerprint)

    def _study_frame_number(self) -> int | None:
        shot = self.controller.active_shot
        if shot is not None:
            return int(shot.master_frame)
        return int(self._current_frame)

    def _study_backend_model_id(self) -> str | None:
        diagnostics = self.controller.depth_backend_diagnostics()
        model_id = getattr(diagnostics, "model_id", None)
        return None if model_id is None else str(model_id)

    def _refresh_study_counters(self) -> None:
        session = self._depth_study_recorder.current_session
        if session is None:
            finished = self._depth_study_recorder.last_finished_session
            if finished is None:
                self.depth_assist_panel.clear_study_counters()
                return
            summary = summarize_depth_assist_session(finished)
            self.depth_assist_panel.update_study_counters(
                interactions=summary.primary_interactions,
                refine_rounds=summary.refine_rounds,
                duration_seconds=summary.duration_seconds,
            )
            return
        summary = summarize_depth_assist_session(session)
        from time import monotonic

        duration = float(monotonic() - session.started_at_monotonic)
        self.depth_assist_panel.update_study_counters(
            interactions=summary.primary_interactions,
            refine_rounds=summary.refine_rounds,
            duration_seconds=duration,
        )

    def _record_study_event(self, event_type: str, **kwargs: object) -> None:
        if not self._depth_study_recorder.is_recording:
            return
        kwargs.setdefault("frame_number", self._study_frame_number())
        self._depth_study_recorder.record_event(event_type, **kwargs)  # type: ignore[arg-type]
        self._refresh_study_counters()

    def _on_depth_study_mode_toggled(self, enabled: bool) -> None:
        self._depth_study_recorder.set_enabled(bool(enabled))
        if not enabled:
            if self._depth_study_recorder.is_recording:
                self._depth_study_recorder.finish_session(notes="study_mode_disabled")
            self._depth_study_recorder.clear()
            self.depth_assist_panel.set_study_recording(False)
            self.depth_assist_panel.set_study_export_enabled(False)
            self.depth_assist_panel.clear_study_counters()
            self._study_saw_hypothesis = False
        else:
            self.depth_assist_panel.set_study_recording(False)
            self.depth_assist_panel.set_study_export_enabled(
                self._depth_study_recorder.last_finished_session is not None
            )

    def _on_start_depth_study(self) -> None:
        if not self.depth_assist_panel.study_mode_enabled():
            return
        workflow = self.depth_assist_panel.selected_study_workflow()
        if workflow not in ("manual", "depth_assist"):
            workflow = "manual"
        self._depth_study_recorder.set_enabled(True)
        self._study_saw_hypothesis = False
        self._depth_study_recorder.start_session(
            workflow=workflow,  # type: ignore[arg-type]
            media_fingerprint=self._study_media_fingerprint(),
            backend_model_id=self._study_backend_model_id(),
            frame_number=self._study_frame_number(),
        )
        self.depth_assist_panel.set_study_recording(True)
        self.depth_assist_panel.set_study_export_enabled(False)
        self._refresh_study_counters()
        self.statusBar().showMessage(f"Artist Study started · workflow={workflow}")

    def _on_finish_depth_study(self) -> None:
        if not self._depth_study_recorder.is_recording:
            return
        finished = self._depth_study_recorder.finish_session()
        self.depth_assist_panel.set_study_recording(False)
        self.depth_assist_panel.set_study_export_enabled(finished is not None)
        if finished is not None:
            self._refresh_study_counters()
            summary = summarize_depth_assist_session(finished)
            self.statusBar().showMessage(
                "Artist Study finished · "
                f"primary={summary.primary_interactions} refine={summary.refine_rounds}"
            )

    def _on_export_depth_study(self) -> None:
        session = self._depth_study_recorder.last_finished_session
        if session is None:
            self.statusBar().showMessage("Finish a study before exporting.")
            return
        path, _filter = QFileDialog.getSaveFileName(
            self,
            "Export Artist Study JSON",
            "depth_assist_study.json",
            "JSON (*.json)",
        )
        if not path:
            return
        destination = Path(path)
        package_path = self.controller.package_path
        if package_path is not None:
            try:
                destination = assert_path_outside_root(
                    package_path,
                    destination,
                    label="Artist Study export destination",
                )
            except UnsafePackagePathError as exc:
                self.statusBar().showMessage(f"Artist Study export failed · {exc}")
                return
        export_session_json(session, destination)
        self.statusBar().showMessage(f"Artist Study exported · {destination.name}")

    def _on_generate_hypothesis_clicked(self) -> None:
        self._record_study_event(EVENT_GENERATE_HYPOTHESIS)
        self._study_saw_hypothesis = True
        self.controller.start_hypothesis()

    def _set_depth_assist_visible(self, visible: bool) -> None:
        self.depth_assist_dock.setVisible(visible)
        if visible:
            self._refresh_depth_assist_empty_state()

    def _on_depth_assist_visibility_changed(self, visible: bool) -> None:
        if self.depth_assist_action.isChecked() != visible:
            self.depth_assist_action.blockSignals(True)
            self.depth_assist_action.setChecked(visible)
            self.depth_assist_action.blockSignals(False)
        if not visible:
            self.viewer.set_depth_pick_mode(False)
            self.depth_assist_panel.pick_button.blockSignals(True)
            self.depth_assist_panel.pick_button.setChecked(False)
            self.depth_assist_panel.pick_button.blockSignals(False)
            self._sync_viewer_seed_mode()
            self._refresh_first_use_instruction()

    def _refresh_depth_assist_empty_state(self) -> None:
        shot = self.controller.active_shot
        if shot is None or shot.media is None or shot.media.source_path is None:
            self.depth_assist_panel.set_empty_state()
            self._sync_object_select_to_panel()
            return
        self.depth_assist_panel.set_one_click_enabled(True)
        self._sync_object_select_to_panel()
        if not self.controller.is_depth_backend_available():
            diagnostics = self.controller.depth_backend_diagnostics()
            detail = getattr(diagnostics, "last_error", None) or "Depth model unavailable."
            self.depth_assist_panel.set_depth_available(False)
            self.depth_assist_panel.set_status(
                f"{detail} — Continue without Depth using Artist Guidance."
            )
            return
        if self.controller.last_depth_frame is not None:
            self.depth_assist_panel.set_depth_available(True)
            device = getattr(self.controller.depth_backend_diagnostics(), "device", None)
            device_note = f" · {device}" if device else ""
            self.depth_assist_panel.set_status(
                f"Depth ready{device_note} — enable Depth Overlay or Pick Region."
            )
        else:
            self.depth_assist_panel.set_depth_available(False)
            self.depth_assist_panel.set_status(
                "Depth model ready — Analyze Scene on the Master Frame (SOURCE prior)."
            )

    def _request_depth_analysis(self) -> None:
        if self.controller.active_shot is None:
            self.depth_assist_panel.set_status("Import media before Analyze Scene.")
            return
        started = self.controller.start_depth_analysis()
        if not started:
            self.depth_assist_panel.set_analyzing(False)

    def _depth_analysis_started(self, frame_number: int) -> None:
        self.depth_assist_panel.set_analyzing(True)
        self._record_study_event(
            EVENT_ANALYZE_SCENE,
            frame_number=int(frame_number),
            backend_model_id=self._study_backend_model_id(),
        )
        diagnostics = self.controller.depth_backend_diagnostics()
        load_state = getattr(diagnostics, "load_state", "")
        device = getattr(diagnostics, "device", None)
        suffix = ""
        if load_state == "loading":
            suffix = " · Loading depth model…"
        elif device:
            suffix = f" · Using {device}"
        if getattr(diagnostics, "used_cpu_fallback", False):
            suffix = " · Using CPU fallback"
        self.depth_assist_panel.set_status(
            f"Analyzing Scene · frame {self._frame_text(frame_number)}{suffix}"
        )

    def _depth_analysis_ready(self, depth_frame: object) -> None:
        if not self.controller.one_click_in_progress:
            self.depth_assist_panel.set_analyzing(False)
        self.depth_assist_panel.set_depth_available(True)
        if self.controller.one_click_in_progress:
            if self.depth_assist_panel.overlay_check.isChecked():
                self._apply_depth_overlay_to_viewer()
            return
        frame_number = getattr(depth_frame, "frame_number", "?")
        self.depth_assist_panel.set_status(
            f"Depth ready · frame {self._frame_text(frame_number)}. "
            "Depth Regions are spatial priors, not mattes."
        )
        if self.depth_assist_panel.overlay_check.isChecked():
            self._apply_depth_overlay_to_viewer()

    def _depth_analysis_failed(self, message: str) -> None:
        self.depth_assist_panel.set_analyzing(False)
        if self.controller.last_one_click_status == ONE_CLICK_STATUS_FAILED:
            self.depth_assist_panel.set_status(ONE_CLICK_STATUS_FAILED)
            return
        self.depth_assist_panel.set_status(
            f"{message} — Continue without Depth using Artist Guidance."
        )

    def _depth_analysis_cancelled(self) -> None:
        self.depth_assist_panel.set_analyzing(False)
        if self.controller.last_one_click_status == ONE_CLICK_STATUS_CANCELLED:
            self.depth_assist_panel.set_status(ONE_CLICK_STATUS_CANCELLED)
            return
        self.depth_assist_panel.set_status("Depth analysis cancelled.")

    def _apply_depth_overlay_to_viewer(self) -> None:
        gray = self.controller.depth_visualization_grayscale(near_white=True)
        if gray is None:
            self.viewer.clear_depth_overlay()
            return
        self.viewer.set_depth_overlay(
            gray,
            enabled=True,
            opacity=self.depth_assist_panel.current_opacity(),
        )

    def _on_depth_overlay_toggled(self, enabled: bool) -> None:
        if not enabled:
            self.viewer.set_depth_overlay_enabled(False)
            # Restore False Color if dock visible / mode active.
            self._schedule_false_color_refresh(force=True)
            return
        if self.controller.last_depth_frame is None:
            self.depth_assist_panel.overlay_check.blockSignals(True)
            self.depth_assist_panel.overlay_check.setChecked(False)
            self.depth_assist_panel.overlay_check.blockSignals(False)
            self.depth_assist_panel.set_status("Analyze Scene before enabling Depth Overlay.")
            return
        self._apply_depth_overlay_to_viewer()

    def _on_depth_opacity_changed(self, opacity: float) -> None:
        self.viewer.set_depth_overlay_opacity(opacity)

    def _on_depth_pick_toggled(self, enabled: bool) -> None:
        if enabled and self.controller.last_depth_frame is None:
            self.depth_assist_panel.pick_button.blockSignals(True)
            self.depth_assist_panel.pick_button.setChecked(False)
            self.depth_assist_panel.pick_button.blockSignals(False)
            self.depth_assist_panel.set_status("Analyze Scene before picking a Depth Region.")
            return
        if enabled:
            self._discard_skeleton_correction()
            self._uncheck_all_click_tools()
            self.viewer.clear_object_select_marker()
            self.viewer.set_mode(GuidanceMode.NAVIGATE)
            self._sync_object_select_to_panel()
            self.depth_assist_panel.set_status(
                "Pick Region — click the viewer to seed a Depth Region (not a matte)."
            )
            self._sync_viewer_seed_mode()
            self._refresh_first_use_instruction()
            return
        self._set_click_tool(ClickTool.OBJECT_SELECT)

    def _on_one_click_toggled(self, enabled: bool) -> None:
        if enabled:
            self._set_click_tool(ClickTool.OBJECT_SELECT)
            return
        if self.object_select_active:
            self._sync_object_select_to_panel()

    def _sync_object_select_to_panel(self) -> None:
        wanted = self.object_select_active
        button = self.depth_assist_panel.one_click_button
        if button.isChecked() == wanted:
            return
        button.blockSignals(True)
        button.setChecked(wanted)
        button.blockSignals(False)

    def _sync_viewer_seed_mode(self) -> None:
        picking = self.depth_assist_panel.pick_button.isChecked()
        if picking:
            self.viewer.set_depth_pick_mode(True, cursor=Qt.CursorShape.CrossCursor)
        elif self.object_select_active:
            self.viewer.set_depth_pick_mode(True, cursor=Qt.CursorShape.CrossCursor)
        else:
            self.viewer.set_depth_pick_mode(False)

    def _on_depth_cancel_requested(self) -> None:
        if self.controller.one_click_in_progress or self.controller.selection_extend_active:
            self.controller.cancel_one_click_proposal()
            return
        self.controller.cancel_depth_analysis()

    def _on_one_click_status_changed(self, status: str) -> None:
        display = _ONE_CLICK_STATUS_UI.get(status, status)
        self.depth_assist_panel.set_status(display)
        self.proposal_status_label.setText(display)
        self.statusBar().showMessage(display)
        self._apply_object_select_hud(status)
        self._refresh_first_use_instruction()
        busy = status in {
            ONE_CLICK_STATUS_ANALYZING_DEPTH,
            ONE_CLICK_STATUS_BUILDING_REGION,
            ONE_CLICK_STATUS_PREPARING_GUIDANCE,
            ONE_CLICK_STATUS_GENERATING_HYPOTHESIS,
        }
        if busy:
            self.depth_assist_panel.set_analyzing(True)
        elif status != ONE_CLICK_STATUS_IN_PROGRESS:
            self.depth_assist_panel.set_analyzing(False)
        if status in {
            ONE_CLICK_STATUS_READY_FOR_REVIEW,
            ONE_CLICK_STATUS_FAILED,
            ONE_CLICK_STATUS_CANCELLED,
            ONE_CLICK_STATUS_INVALID,
        }:
            self.viewer.clear_object_select_marker()
        event_type = {
            ONE_CLICK_STATUS_ANALYZING_DEPTH: EVENT_ONE_CLICK_DEPTH_ANALYSIS,
            ONE_CLICK_STATUS_BUILDING_REGION: EVENT_ONE_CLICK_REGION_CREATED,
            ONE_CLICK_STATUS_PREPARING_GUIDANCE: EVENT_ONE_CLICK_GUIDANCE_APPLIED,
            ONE_CLICK_STATUS_GENERATING_HYPOTHESIS: EVENT_ONE_CLICK_HYPOTHESIS_STARTED,
            ONE_CLICK_STATUS_READY_FOR_REVIEW: EVENT_ONE_CLICK_PROPOSAL_READY,
            ONE_CLICK_STATUS_FAILED: EVENT_ONE_CLICK_PROPOSAL_FAILED,
            ONE_CLICK_STATUS_CANCELLED: EVENT_ONE_CLICK_PROPOSAL_CANCELLED,
        }.get(status)
        if event_type is not None:
            request = self.controller.one_click_request
            self._record_study_event(
                event_type,
                frame_number=None if request is None else int(request.frame_number),
            )

    def _apply_object_select_hud(self, status: str) -> None:
        if self._object_select_extending:
            if status == ONE_CLICK_STATUS_GENERATING_HYPOTHESIS:
                self.viewer.set_interaction_hud("Adding to selection…")
                return
            if status == ONE_CLICK_STATUS_READY_FOR_REVIEW:
                self.viewer.set_interaction_hud("Selection updated")
                self._object_select_extending = False
                return
            if status == ONE_CLICK_STATUS_FAILED:
                reason = self.controller.last_one_click_failure_reason or ""
                self.viewer.set_interaction_hud("Could not extend selection", reason)
                self._object_select_extending = False
                return
            if status == ONE_CLICK_STATUS_CANCELLED:
                self.viewer.set_interaction_hud("Cancelled")
                self._object_select_extending = False
                return
        if status == ONE_CLICK_STATUS_ANALYZING_DEPTH:
            self.viewer.set_interaction_hud("Object selected", "Analyzing depth…")
        elif status == ONE_CLICK_STATUS_BUILDING_REGION:
            self.viewer.set_interaction_hud("Building region…")
        elif status == ONE_CLICK_STATUS_PREPARING_GUIDANCE:
            self.viewer.set_interaction_hud("Preparing guidance…")
        elif status == ONE_CLICK_STATUS_GENERATING_HYPOTHESIS:
            self.viewer.set_interaction_hud("Generating proposal…")
        elif status == ONE_CLICK_STATUS_READY_FOR_REVIEW:
            self.viewer.set_interaction_hud("Ready for review")
        elif status == ONE_CLICK_STATUS_FAILED:
            reason = self.controller.last_one_click_failure_reason or "Unknown error"
            self.viewer.set_interaction_hud("Object proposal failed", reason)
        elif status == ONE_CLICK_STATUS_INVALID:
            self.viewer.set_interaction_hud("Object proposal failed", "Invalid click")
        elif status == ONE_CLICK_STATUS_CANCELLED:
            self.viewer.set_interaction_hud("Cancelled")
        elif status == ONE_CLICK_STATUS_IN_PROGRESS:
            self.viewer.set_interaction_hud("Object proposal already in progress")

    def _on_controller_error(self, message: str) -> None:
        logger.error("Workspace controller error: %s", message)
        if self.controller.last_one_click_status == ONE_CLICK_STATUS_FAILED:
            reason = self.controller.last_one_click_failure_reason or message
            if self._object_select_extending:
                self.viewer.set_interaction_hud("Could not extend selection", reason)
            else:
                self.viewer.set_interaction_hud("Object proposal failed", reason)

    def _acknowledge_object_select(self, x: int, y: int) -> None:
        self.viewer.set_object_select_marker(x, y, frame_number=int(self._current_frame))
        self.proposal_status_label.setText(OBJECT_SELECTED_STATUS)
        self.statusBar().showMessage(OBJECT_SELECTED_STATUS)
        self.depth_assist_panel.set_status(OBJECT_SELECTED_STATUS)
        self.viewer.set_interaction_hud("Object selected", "Analyzing depth…")
        self._refresh_first_use_instruction()

    def _on_depth_seed_clicked(self, x: int, y: int, shift: bool | None = None) -> None:
        if shift is None:
            shift = bool(self.viewer.last_click_shift)
        if self.object_select_active:
            if shift:
                self._on_object_select_shift_click(x, y)
                return
            self._object_select_extending = False
            self.viewer.set_mask_overlay(None)
            self._acknowledge_object_select(x, y)
            self._record_study_event(EVENT_ONE_CLICK_PROPOSAL_STARTED)
            started = self.controller.start_one_click_proposal(x, y)
            request = self.controller.one_click_request
            if started and request is not None and request.used_depth_cache:
                self._record_study_event(EVENT_ONE_CLICK_DEPTH_CACHE_HIT)
            if not started:
                if self.controller.last_one_click_status in {
                    ONE_CLICK_STATUS_FAILED,
                    ONE_CLICK_STATUS_INVALID,
                    ONE_CLICK_STATUS_CANCELLED,
                }:
                    self.viewer.clear_object_select_marker()
                    self._refresh_first_use_instruction()
            return
        region = self.controller.select_depth_region(
            x=x,
            y=y,
            tolerance=self.depth_assist_panel.current_tolerance(),
        )
        if region is None:
            self.depth_assist_panel.set_status("Could not create a Depth Region at this click.")
            return
        self._record_study_event(
            EVENT_DEPTH_REGION_PICKED,
            tolerance=float(region.tolerance),
            region_coverage=float(region.coverage),
            warning=region.warning,
            bbox_present=region.bounding_box is not None,
        )

    def _on_object_select_shift_click(self, x: int, y: int) -> None:
        self._object_select_extending = True
        self.viewer.set_interaction_hud("Adding to selection…")
        shot = self.controller.active_shot
        if shot is not None:
            width = max(1, int(shot.media.width))
            height = max(1, int(shot.media.height))
            extra = GuidancePoint(
                x=(int(x) + 0.5) / float(width),
                y=(int(y) + 0.5) / float(height),
                polarity="positive",
            )
            current = list(self.viewer.points)
            self.viewer.blockSignals(True)
            try:
                self.viewer.set_guidance(
                    [*current, extra],
                    self.viewer.bounding_region,
                    self.viewer.skeleton_guidance,
                )
            finally:
                self.viewer.blockSignals(False)
        started = self.controller.extend_one_click_selection(x, y)
        if started:
            self._refresh_viewer_guidance_from_controller()
            self._refresh_first_use_instruction()
            return
        if self.controller.last_one_click_status == ONE_CLICK_STATUS_IN_PROGRESS:
            self._object_select_extending = False
            self.viewer.set_interaction_hud("Object proposal already in progress")
            return
        reason = self.controller.last_one_click_failure_reason or "Unknown error"
        self._object_select_extending = False
        self.viewer.set_interaction_hud("Could not extend selection", reason)
        self._refresh_first_use_instruction()

    def _on_depth_tolerance_changed(self, tolerance: float) -> None:
        self.controller.set_depth_region_tolerance(tolerance)
        region = self.controller.last_depth_region
        self._record_study_event(
            EVENT_TOLERANCE_CHANGED,
            tolerance=float(tolerance),
            region_coverage=None if region is None else float(region.coverage),
            warning=None if region is None else region.warning,
        )
        if region is None:
            return
        # Re-seed with previous click when tolerance changes.
        updated = self.controller.select_depth_region(
            x=region.seed_x,
            y=region.seed_y,
            tolerance=tolerance,
        )
        if updated is not None:
            self._depth_region_ready(updated)

    def _depth_region_ready(self, region: object) -> None:
        from nova_layer.app.depth_region import DepthRegion

        if not isinstance(region, DepthRegion):
            return
        self.depth_assist_panel.apply_region(region)
        if region.pixel_count > 0:
            self.viewer.set_depth_region_mask(region.mask)
        else:
            self.viewer.clear_depth_region_mask()

    def _depth_region_cleared(self) -> None:
        self.depth_assist_panel.clear_region_stats()
        self.viewer.clear_depth_region_mask()

    def _on_depth_assist_requested(self) -> None:
        ok = self.controller.apply_depth_region_as_guidance()
        if not ok:
            self.depth_assist_panel.set_status(
                "Assist with Depth failed — pick a valid Depth Region on the Master Frame first."
            )
            return
        proposal = self.controller.last_depth_guidance
        region = self.controller.last_depth_region
        self._record_study_event(
            EVENT_DEPTH_ASSIST_APPLIED,
            tolerance=None if region is None else float(region.tolerance),
            region_coverage=None if region is None else float(region.coverage),
            positive_count=None if proposal is None else len(proposal.positive_points),
            negative_count=None if proposal is None else len(proposal.negative_points),
            bbox_present=None if proposal is None else proposal.bounding_region is not None,
            warning=None if proposal is None else proposal.warning,
        )
        self._refresh_viewer_guidance_from_controller()

    def _on_clear_depth_guidance(self) -> None:
        if not self.controller.clear_depth_assist_guidance():
            self.depth_assist_panel.set_status(
                "Could not save the cleared Depth Assist guidance; resolve recovery first."
            )
            return
        self._refresh_viewer_guidance_from_controller()
        self.depth_assist_panel.clear_guidance_summary()
        self.depth_assist_panel.set_status(
            "Depth Assist guidance cleared — manual Artist Guidance preserved."
        )
        self._record_study_event(EVENT_DEPTH_GUIDANCE_CLEARED)

    def _depth_guidance_applied(self, proposal: object) -> None:
        from nova_layer.app.depth_guidance import DepthGuidanceProposal

        if isinstance(proposal, DepthGuidanceProposal):
            self.depth_assist_panel.apply_guidance_proposal(proposal)
        self._refresh_viewer_guidance_from_controller()

    def _depth_guidance_cleared(self) -> None:
        self.depth_assist_panel.clear_guidance_summary()

    def _refresh_viewer_guidance_from_controller(self, *_args: object) -> None:
        if self._syncing_controller_guidance:
            return
        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            points: list[GuidancePoint] = []
            bounding_region = None
            skeleton_guidance = SkeletonGuidance()
        else:
            intent = shot.smart_layers[0].artist_intent
            points = intent.points
            bounding_region = intent.bounding_region
            skeleton_guidance = intent.skeleton_guidance
        self._syncing_controller_guidance = True
        disconnected = False
        try:
            self.viewer.guidance_changed.disconnect(self._save_guidance)
            disconnected = True
        except (TypeError, RuntimeError):
            disconnected = False
        self.viewer.blockSignals(True)
        try:
            self.viewer.set_guidance(
                points,
                bounding_region,
                skeleton_guidance,
            )
        finally:
            self.viewer.blockSignals(False)
            if disconnected:
                self.viewer.guidance_changed.connect(self._save_guidance)
            self._syncing_controller_guidance = False
        self._update_guidance_summary(
            points,
            bounding_region,
            skeleton_guidance,
        )

    def _wire_false_color_panel(self) -> None:
        self.false_color_panel.settings_changed.connect(self._on_false_color_settings)
        self.false_color_panel.reset_requested.connect(self._on_false_color_reset)

    def _set_false_color_visible(self, visible: bool) -> None:
        self.false_color_dock.setVisible(visible)
        if visible:
            self._schedule_false_color_refresh(force=True)
        else:
            self._false_color_refresh_timer.stop()
            # Closing the dock restores original preview display when mode was active.
            if self._false_color_settings.mode is not FalseColorMode.OFF:
                self.viewer.clear_false_color()

    def _on_false_color_visibility_changed(self, visible: bool) -> None:
        if self.false_color_action.isChecked() != visible:
            self.false_color_action.blockSignals(True)
            self.false_color_action.setChecked(visible)
            self.false_color_action.blockSignals(False)
        if visible:
            self._schedule_false_color_refresh(force=True)
        else:
            self._false_color_refresh_timer.stop()
            if self._false_color_settings.mode is not FalseColorMode.OFF:
                self.viewer.clear_false_color()

    def _on_false_color_settings(self, settings: object) -> None:
        if isinstance(settings, FalseColorSettings):
            self._false_color_settings = settings
        self._schedule_false_color_refresh(force=True)

    def _on_false_color_reset(self) -> None:
        self._false_color_settings = FalseColorSettings()
        self.viewer.clear_false_color()
        self.false_color_panel.set_status("Reset to Off")

    def _schedule_false_color_refresh(self, *, force: bool = False) -> None:
        if not getattr(self, "false_color_dock", None):
            return
        settings = self._false_color_settings
        if settings.mode is FalseColorMode.OFF:
            self.viewer.clear_false_color()
            if getattr(self, "false_color_panel", None):
                self.false_color_panel.set_status("Off — original preview")
            return
        if not self.false_color_dock.isVisible():
            return
        if force:
            self._false_color_refresh_timer.start(0)
        elif not self._false_color_refresh_timer.isActive():
            self._false_color_refresh_timer.start()

    def _flush_false_color_refresh(self) -> None:
        if not self.false_color_dock.isVisible():
            return
        self._refresh_false_color()

    def _refresh_false_color(self) -> None:
        settings = self._false_color_settings
        if settings.mode is FalseColorMode.OFF:
            self.viewer.clear_false_color()
            self.false_color_panel.set_status("Off — original preview")
            return
        if not self.false_color_dock.isVisible():
            return
        rgb, warning = self.controller.get_false_color_frame(
            mode=settings.mode,
            opacity=settings.opacity,
        )
        if rgb is None:
            self.viewer.clear_false_color()
            self.false_color_panel.set_status(warning or "No media")
            return
        legend = [(band.label, band.color) for band in legend_for_mode(settings.mode)]
        self.viewer.set_false_color_frame(
            rgb,
            legend=legend,
            show_legend=settings.show_legend,
        )
        self.false_color_panel.set_status(warning or "Ready")

    def _wire_histogram_panel(self) -> None:
        self.histogram_panel.policy_changed.connect(
            lambda _policy: self._schedule_histogram_refresh(force=True)
        )
        self.histogram_panel.channel_mode_changed.connect(
            lambda _mode: self.histogram_panel.apply_histogram(self.histogram_panel._histogram)
        )
        self.histogram_panel.refresh_requested.connect(lambda: self._refresh_histogram(force=True))
        self.histogram_panel.auto_refresh_changed.connect(self._on_histogram_auto_refresh_changed)

    def _set_histogram_visible(self, visible: bool) -> None:
        self.histogram_dock.setVisible(visible)
        if visible:
            self._schedule_histogram_refresh(force=True)
        else:
            self._histogram_refresh_timer.stop()

    def _on_histogram_visibility_changed(self, visible: bool) -> None:
        if self.histogram_action.isChecked() != visible:
            self.histogram_action.blockSignals(True)
            self.histogram_action.setChecked(visible)
            self.histogram_action.blockSignals(False)
        if visible:
            self._schedule_histogram_refresh(force=True)
        else:
            self._histogram_refresh_timer.stop()

    def _on_histogram_auto_refresh_changed(self, enabled: bool) -> None:
        if enabled and self.histogram_dock.isVisible():
            self._schedule_histogram_refresh(force=True)

    def _schedule_histogram_refresh(self, *, force: bool = False) -> None:
        if not getattr(self, "histogram_dock", None):
            return
        if not self.histogram_dock.isVisible():
            return
        if not force and not self.histogram_panel.auto_refresh:
            return
        if force:
            self._histogram_refresh_timer.start(0)
        elif not self._histogram_refresh_timer.isActive():
            self._histogram_refresh_timer.start()

    def _flush_histogram_refresh(self) -> None:
        if not self.histogram_dock.isVisible():
            return
        self._refresh_histogram(force=False)

    def _refresh_histogram(self, *, force: bool = False) -> None:
        if not self.histogram_dock.isVisible():
            return
        if not force and not self.histogram_panel.auto_refresh:
            return
        shot = self.controller.active_shot
        if shot is None or shot.media is None:
            self.histogram_panel.clear(status="No media")
            return
        histogram = self.controller.get_frame_histogram(
            policy=self.histogram_panel.current_policy()
        )
        if histogram is None:
            self.histogram_panel.clear(status="No media")
            return
        self.histogram_panel.apply_histogram(histogram)

    def _wire_pixel_inspector(self) -> None:
        self.viewer.pixel_hovered.connect(self._on_pixel_hovered)
        self.viewer.pixel_hover_cleared.connect(self._on_pixel_hover_cleared)

    def _set_pixel_inspector_visible(self, visible: bool) -> None:
        self.pixel_inspector_dock.setVisible(visible)
        if not visible:
            self._pixel_inspect_timer.stop()
            self._pixel_inspect_pending = None
        elif self._pixel_hover_xy is not None:
            self._schedule_pixel_inspection(*self._pixel_hover_xy)

    def _on_pixel_inspector_visibility_changed(self, visible: bool) -> None:
        if self.pixel_inspector_action.isChecked() != visible:
            self.pixel_inspector_action.blockSignals(True)
            self.pixel_inspector_action.setChecked(visible)
            self.pixel_inspector_action.blockSignals(False)
        if not visible:
            self._pixel_inspect_timer.stop()
            self._pixel_inspect_pending = None

    def _on_pixel_hovered(self, x: int, y: int) -> None:
        self._pixel_hover_xy = (x, y)
        if not self.pixel_inspector_dock.isVisible():
            return
        self._schedule_pixel_inspection(x, y)

    def _on_pixel_hover_cleared(self) -> None:
        self._pixel_hover_xy = None
        self._pixel_inspect_pending = None
        self._pixel_inspect_timer.stop()
        self._last_pixel_inspection_key = None
        if self.pixel_inspector_dock.isVisible():
            self.pixel_inspector_panel.apply_inspection(
                empty_pixel_inspection(warning="Outside image"),
                diagnostics=self.controller.color_pipeline_diagnostics,
            )

    def _schedule_pixel_inspection(self, x: int, y: int) -> None:
        self._pixel_inspect_pending = (x, y)
        if not self._pixel_inspect_timer.isActive():
            self._pixel_inspect_timer.start()

    def _flush_pixel_inspection(self) -> None:
        if not self.pixel_inspector_dock.isVisible():
            return
        pending = self._pixel_inspect_pending
        if pending is None:
            return
        self._refresh_pixel_inspection(pending[0], pending[1])

    def _refresh_pixel_inspection(self, x: int, y: int) -> None:
        if not self.pixel_inspector_dock.isVisible():
            return
        shot = self.controller.active_shot
        if shot is None or shot.media is None:
            self.pixel_inspector_panel.clear(status="No media")
            return
        source_path = shot.media.source_path
        if not source_path:
            self.pixel_inspector_panel.clear(status="No media path")
            return
        media_path = Path(source_path)
        frame_number = self._current_frame
        key = (str(media_path.resolve()), frame_number, x, y)
        if key == self._last_pixel_inspection_key:
            return
        inspection = self.controller.inspect_pixel(media_path, frame_number, x, y)
        self._last_pixel_inspection_key = key
        self.pixel_inspector_panel.apply_inspection(
            inspection,
            diagnostics=self.controller.color_pipeline_diagnostics,
        )
        depth_frame = self.controller.last_depth_frame
        if (
            depth_frame is not None
            and depth_frame.frame_number == frame_number
            and 0 <= y < depth_frame.depth.shape[0]
            and 0 <= x < depth_frame.depth.shape[1]
        ):
            value = float(depth_frame.depth[y, x])
            valid = depth_frame.valid_mask
            if valid is not None and not bool(valid[y, x]):
                self.pixel_inspector_panel.set_depth_readout(None, note="invalid")
            elif not np.isfinite(value):
                self.pixel_inspector_panel.set_depth_readout(None, note="non-finite")
            else:
                self.pixel_inspector_panel.set_depth_readout(value)
        else:
            self.pixel_inspector_panel.set_depth_readout(None)

    def _open_color_settings(self) -> None:
        dialog = ColorSettingsDialog(
            self.controller,
            parent=self,
            workspace=self._workspace,
            apply_effective=self._apply_effective_color_settings,
        )
        dialog.exec()

    def _open_color_pipeline_diagnostics(self) -> None:
        """View → Color Pipeline Diagnostics… (read-only runtime snapshot)."""
        dialog = ColorPipelineDiagnosticsDialog(self.controller, parent=self)
        dialog.exec()

    # Alias matching Phase 9B-2 naming.
    def _show_color_pipeline_diagnostics(self) -> None:
        self._open_color_pipeline_diagnostics()

    def _build_header(self, project: Project) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.project_heading = QLabel(project.name)
        self.project_heading.setObjectName("projectHeading")
        layout.addWidget(self.project_heading)
        layout.addStretch()
        self.media_link_label = QLabel()
        self.media_link_label.setObjectName("mediaLinkWarning")
        self.media_link_label.setVisible(False)
        layout.addWidget(self.media_link_label)
        self.relink_button = QPushButton("Relink Media")
        self.relink_button.setVisible(False)
        self.relink_button.clicked.connect(self._request_relink)
        layout.addWidget(self.relink_button)
        self.processing_progress = QProgressBar()
        self.processing_progress.setFixedWidth(140)
        self.processing_progress.setVisible(False)
        layout.addWidget(self.processing_progress)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self.controller.cancel_processing)
        layout.addWidget(self.cancel_button)
        return layout

    def _build_content(self) -> QHBoxLayout:
        layout = QHBoxLayout()
        layout.setSpacing(10)

        viewer_column = QVBoxLayout()
        viewer_column.setSpacing(6)
        self.viewer = GuidanceViewer()
        self.viewer.setMinimumSize(480, 270)
        self.viewer.setSizePolicy(
            QSizePolicy.Policy.Expanding,
            QSizePolicy.Policy.Expanding,
        )
        self.viewer.setFrameShape(QFrame.Shape.StyledPanel)
        self.viewer.guidance_changed.connect(self._save_guidance)
        self.viewer.skeleton_correction_changed.connect(self._stage_skeleton_correction)
        self.viewer.skeleton_joint_label_requested.connect(self._label_skeleton_joint)

        inspector = QFrame()
        inspector.setObjectName("shotInspector")
        inspector.setMinimumWidth(168)
        inspector.setMaximumWidth(200)
        inspector.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
        form = QFormLayout(inspector)
        form.setContentsMargins(8, 8, 8, 8)
        form.setSpacing(6)
        self.media_name = QLabel("No media")
        self.media_details = QLabel("—")
        self.media_details.setWordWrap(True)
        self.range_start = FrameSpinBox()
        self.range_end = FrameSpinBox()
        self.master_frame = FrameSpinBox()
        self.apply_button = QPushButton("Apply Shot Settings")
        self.apply_button.clicked.connect(self._apply_shot_settings)
        for spinbox in (self.range_start, self.range_end, self.master_frame):
            spinbox.setEnabled(False)
        self.apply_button.setEnabled(False)
        form.addRow("Media", self.media_name)
        form.addRow("Properties", self.media_details)
        form.addRow("Range Start", self.range_start)
        form.addRow("Range End", self.range_end)
        form.addRow("Master Frame", self.master_frame)
        form.addRow(self.apply_button)
        self.guidance_summary = QLabel("No guidance")
        self.guidance_summary.setWordWrap(True)
        form.addRow("Guidance", self.guidance_summary)
        self._inspector_form = form

        viewer_column.addWidget(self._build_workflow_bar())
        viewer_column.addWidget(self.viewer, 1)
        layout.addLayout(viewer_column, 1)
        layout.addWidget(inspector)
        return layout

    def _toolbar_caption(self, text: str) -> QLabel:
        label = QLabel(text)
        label.setObjectName("workflowGroupCaption")
        label.setStyleSheet("color: #8f99aa; font-size: 9px; font-weight: 700;")
        label.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        return label

    def _compact_workflow_button(self, widget: QWidget) -> None:
        widget.setMinimumWidth(0)
        widget.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        widget.setStyleSheet(
            "min-height: 24px; max-height: 28px; padding: 1px 6px; font-size: 12px; "
            "color: #f5f7fa; background: #242a35;"
        )

    def _workflow_separator(self) -> QFrame:
        split = QFrame()
        split.setFrameShape(QFrame.Shape.VLine)
        split.setFrameShadow(QFrame.Shadow.Sunken)
        split.setFixedWidth(6)
        return split

    def _build_workflow_bar(self) -> QWidget:
        bar = QWidget()
        bar.setObjectName("workflowBar")
        bar.setStyleSheet(_WORKFLOW_BAR_STYLE)
        self.workflow_bar = bar
        root = QVBoxLayout(bar)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        primary = QHBoxLayout()
        primary.setSpacing(4)
        review = QHBoxLayout()
        review.setSpacing(4)

        primary.addWidget(self._toolbar_caption("PROJECT"))
        self.open_button = QPushButton("Open")
        self.open_button.setObjectName("openProjectButton")
        self.open_button.setToolTip("Open an existing NOVA project")
        self.open_button.clicked.connect(self._request_open_project)
        primary.addWidget(self.open_button)
        self.import_button = QPushButton("Import")
        self.import_button.setObjectName("importMediaButton")
        self.import_button.setToolTip("Import media to create the first Shot")
        self.import_button.clicked.connect(self._request_import)
        primary.addWidget(self.import_button)
        primary.addWidget(self._workflow_separator())

        primary.addWidget(self._toolbar_caption("SELECT"))
        self.click_tool_buttons: dict[ClickTool, QToolButton] = {}
        self._click_tool_group = QActionGroup(self)
        self._click_tool_group.setExclusive(True)
        self._click_tool_group.setExclusionPolicy(QActionGroup.ExclusionPolicy.ExclusiveOptional)
        select_specs: tuple[tuple[ClickTool, str, str, str], ...] = (
            (
                ClickTool.OBJECT_SELECT,
                "Object Select",
                "objectSelectButton",
                "Click a person or object to create a proposal",
            ),
            (
                ClickTool.REGION,
                "Region",
                "regionSelectButton",
                "Draw a region around the object",
            ),
        )
        refine_specs: tuple[tuple[ClickTool, str, str, str], ...] = (
            (
                ClickTool.INCLUDE,
                "+ Include",
                "includeButton",
                "Click or drag to add spaced positive guidance points; then Generate",
            ),
            (
                ClickTool.EXCLUDE,
                "- Exclude",
                "excludeButton",
                "Click or drag to add spaced negative guidance points; then Generate",
            ),
            (
                ClickTool.BONE,
                "Bone",
                "boneButton",
                "Draw pose bones to refine skeleton guidance",
            ),
        )
        for tool, label, object_name, tooltip in select_specs:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setToolTip(tooltip)
            action.setData(tool.value)
            if tool == ClickTool.OBJECT_SELECT:
                action.setChecked(True)
            self._click_tool_group.addAction(action)
            button = QToolButton()
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            button.setEnabled(False)
            button.setToolTip(tooltip)
            button.setObjectName(object_name)
            self.click_tool_buttons[tool] = button
            primary.addWidget(button)
        primary.addStretch(1)

        review.addWidget(self._toolbar_caption("REFINE"))
        for tool, label, object_name, tooltip in refine_specs:
            action = QAction(label, self)
            action.setCheckable(True)
            action.setToolTip(tooltip)
            action.setData(tool.value)
            self._click_tool_group.addAction(action)
            button = QToolButton()
            button.setDefaultAction(action)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
            button.setEnabled(False)
            button.setToolTip(tooltip)
            button.setObjectName(object_name)
            self.click_tool_buttons[tool] = button
            review.addWidget(button)
        self.clear_guidance_button = QToolButton()
        self.clear_guidance_button.setText("Clear")
        self.clear_guidance_button.setEnabled(False)
        self.clear_guidance_button.setToolTip("Clear Include/Exclude points, region, and bones")
        self.clear_guidance_button.clicked.connect(self.viewer.clear_guidance)
        review.addWidget(self.clear_guidance_button)
        self._click_tool_group.triggered.connect(self._on_click_tool_triggered)
        self.object_select_button = self.click_tool_buttons[ClickTool.OBJECT_SELECT]
        self.guidance_buttons = {
            GuidanceMode.POSITIVE: self.click_tool_buttons[ClickTool.INCLUDE],
            GuidanceMode.NEGATIVE: self.click_tool_buttons[ClickTool.EXCLUDE],
            GuidanceMode.BOUNDING_REGION: self.click_tool_buttons[ClickTool.REGION],
            GuidanceMode.SKELETON: self.click_tool_buttons[ClickTool.BONE],
        }

        review.addWidget(self._workflow_separator())
        review.addWidget(self._toolbar_caption("GENERATE"))
        self.generate_button = QPushButton("Generate")
        self.generate_button.setObjectName("generateProposalButton")
        self.generate_button.setEnabled(False)
        self.generate_button.setToolTip(
            "Create a proposal from Include / Exclude / Region guidance. "
            "Object Select already generates a proposal from a click."
        )
        self.generate_button.clicked.connect(self.controller.start_hypothesis)
        review.addWidget(self.generate_button)
        review.addStretch(1)

        output = QHBoxLayout()
        output.setSpacing(4)
        output.addWidget(self._toolbar_caption("REVIEW"))
        self.accept_button = QPushButton("Accept")
        self.accept_button.setObjectName("acceptHypothesisButton")
        self.accept_button.setToolTip("Accept this proposal")
        self.accept_button.clicked.connect(self.controller.accept_hypothesis)
        self.reject_button = QPushButton("Reject")
        self.reject_button.setToolTip("Reject this proposal and return to guidance")
        self.reject_button.clicked.connect(self.controller.reject_hypothesis)
        self.refine_button = QPushButton("Refine")
        self.refine_button.setToolTip("Use Include / Exclude to refine, then generate again")
        self.refine_button.clicked.connect(self._refine_hypothesis)
        for review_button in (self.accept_button, self.reject_button, self.refine_button):
            review_button.setEnabled(False)
            output.addWidget(review_button)
        output.addWidget(self._workflow_separator())
        output.addWidget(self._toolbar_caption("PROPAGATE"))
        self.propagate_button = QPushButton("Propagate")
        self.propagate_button.setObjectName("propagateButton")
        self.propagate_button.setEnabled(False)
        self.propagate_button.clicked.connect(self.controller.start_propagation)
        output.addWidget(self.propagate_button)
        output.addWidget(self._workflow_separator())
        output.addWidget(self._toolbar_caption("OUTPUT"))
        self.render_button = QPushButton("Render")
        self.render_button.setEnabled(False)
        self.render_button.clicked.connect(self._request_smart_layer_render)
        output.addWidget(self.render_button)
        self.export_button = QPushButton("Export")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self._request_render_export)
        output.addWidget(self.export_button)
        output.addStretch(1)

        self._build_advanced_controls(primary)
        self.proposal_status_label = QLabel("")
        self.proposal_status_label.setObjectName("proposalStatusLabel")
        self.proposal_status_label.setMaximumWidth(180)
        primary.addWidget(self.proposal_status_label)

        root.addLayout(primary)
        root.addLayout(review)
        root.addLayout(output)
        self.primary_workflow_order = (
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
        for widget in (
            self.open_button,
            self.import_button,
            *self.click_tool_buttons.values(),
            self.clear_guidance_button,
            self.generate_button,
            self.accept_button,
            self.reject_button,
            self.refine_button,
            self.propagate_button,
            self.render_button,
            self.export_button,
            self.advanced_button,
        ):
            self._compact_workflow_button(widget)
        self.object_select_button.setStyleSheet(
            "min-height: 24px; max-height: 28px; padding: 1px 6px; "
            "font-size: 12px; font-weight: 700; color: #f5f7fa; background: #242a35;"
        )
        return bar

    def _build_advanced_controls(self, layout: QHBoxLayout) -> None:
        self.advanced_button = QToolButton()
        self.advanced_button.setObjectName("advancedWorkflowButton")
        self.advanced_button.setText("Advanced ▾")
        self.advanced_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.advanced_button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        advanced_menu = QMenu(self.advanced_button)
        self.advanced_button.setMenu(advanced_menu)
        layout.addWidget(self.advanced_button)

        self._advanced_host = QWidget(self)
        self._advanced_host.setObjectName("advancedWorkflowHost")
        self._advanced_host.setMaximumSize(0, 0)
        host = QVBoxLayout(self._advanced_host)
        host.setContentsMargins(0, 0, 0, 0)

        self.body_25_button = QToolButton()
        self.body_25_button.setText("BODY_25")
        self.body_25_button.setEnabled(False)
        self.body_25_button.setToolTip("Advanced: apply a BODY_25 pose preset")
        self.body_25_button.clicked.connect(self._apply_body_25_preset)
        self.auto_fuse_pose_button = QPushButton("Auto Fuse Pose")
        self.auto_fuse_pose_button.setEnabled(False)
        self.auto_fuse_pose_button.setToolTip("Advanced: fuse detected pose with depth")
        self.auto_fuse_pose_button.clicked.connect(
            lambda: self.controller.start_skeleton_fusion_detection(self._current_frame)
        )
        self.correct_pose_button = QToolButton()
        self.correct_pose_button.setText("✦ Correct Pose")
        self.correct_pose_button.setCheckable(True)
        self.correct_pose_button.setEnabled(False)
        self.correct_pose_button.setToolTip("Advanced: drag joints to correct the tracked pose")
        self.correct_pose_button.clicked.connect(self._toggle_skeleton_correction)
        self.save_pose_button = QPushButton("Save Pose")
        self.save_pose_button.setVisible(False)
        self.save_pose_button.clicked.connect(self._save_skeleton_correction)
        self.remove_pose_button = QPushButton("Remove Correction")
        self.remove_pose_button.setVisible(False)
        self.remove_pose_button.clicked.connect(self._remove_skeleton_correction)
        self.retrack_pose_button = QPushButton("Update Pose Track")
        self.retrack_pose_button.setVisible(False)
        self.retrack_pose_button.clicked.connect(self.controller.start_skeleton_retracking)
        self.alpha_extraction_mode = QComboBox()
        self.alpha_extraction_mode.setObjectName("alphaExtractionMode")
        self.alpha_extraction_mode.addItem("Alpha: Mask refine", "mask_refine")
        self.alpha_extraction_mode.addItem("Alpha: Color matting", "color_affinity")
        self.alpha_extraction_mode.addItem("Alpha: Neural matting", "neural_onnx")
        self.alpha_extraction_mode.addItem("Alpha: BiRefNet HR matting", "birefnet_onnx")
        self.alpha_extraction_mode.setCurrentIndex(
            self.alpha_extraction_mode.findData(self.controller.alpha_extraction_mode)
        )
        self.alpha_extraction_mode.setToolTip(
            "Mask refine preserves the mask. Color matting estimates soft edges from RGB. "
            "Neural matting requires a configured ONNX model. "
            "BiRefNet HR matting refines hair and fine edges around the confirmed object "
            "(requires the BiRefNet ONNX model). "
            "Choose a mode, preview, then Process Clip and Export."
        )
        self.alpha_extraction_mode.currentIndexChanged.connect(self._alpha_extraction_changed)
        self.bg_removal_preview_button = QPushButton("Run Background Removal")
        self.bg_removal_preview_button.setObjectName("backgroundRemovalPreviewButton")
        self.bg_removal_preview_button.setVisible(False)
        self.bg_removal_preview_button.setToolTip(
            "Extract the current frame with the Background Removal plugin"
        )
        self.bg_removal_preview_button.clicked.connect(self._request_background_removal_preview)
        self.bg_removal_clip_button = QPushButton("Process Clip (BG Removal)")
        self.bg_removal_clip_button.setObjectName("backgroundRemovalClipButton")
        self.bg_removal_clip_button.setVisible(False)
        self.bg_removal_clip_button.setEnabled(False)
        self.bg_removal_clip_button.setToolTip(
            "Requires validated Start/Master/End and one mask per frame in the shot range"
        )
        self.bg_removal_clip_button.clicked.connect(self._request_background_removal_clip)
        self.benchmark_export_button = QPushButton("Add Benchmark Case")
        self.benchmark_export_button.setVisible(False)
        self.benchmark_export_button.clicked.connect(self._request_benchmark_export)
        self.depth_pose_export_button = QPushButton("Add Pose QA Case")
        self.depth_pose_export_button.setVisible(False)
        self.depth_pose_export_button.clicked.connect(self._request_depth_pose_export)
        self.render_version = QComboBox()
        self.render_version.setVisible(False)
        self.render_version.currentIndexChanged.connect(self._render_version_changed)
        self._inspector_form.addRow("Render", self.render_version)
        self.protect_render_button = QPushButton("Protect Version")
        self.protect_render_button.setCheckable(True)
        self.protect_render_button.setVisible(False)
        self.protect_render_button.clicked.connect(self._toggle_render_protection)
        self.compare_render_button = QPushButton("Compare Previous")
        self.compare_render_button.setVisible(False)
        self.compare_render_button.clicked.connect(self._compare_previous_render)
        self.render_details_button = QPushButton("Render Details")
        self.render_details_button.setVisible(False)
        self.render_details_button.clicked.connect(self._show_render_details)
        self.delete_render_button = QPushButton("Delete Version")
        self.delete_render_button.setVisible(False)
        self.delete_render_button.clicked.connect(self._delete_selected_render)
        self.promote_production_button = QPushButton("Mark Production Ready")
        self.promote_production_button.setVisible(False)
        self.promote_production_button.clicked.connect(self._request_production_ready)
        self.verify_render_button = QPushButton("Verify Render")
        self.verify_render_button.setVisible(False)
        self.verify_render_button.clicked.connect(self._verify_selected_render)

        advanced_widgets = (
            self.body_25_button,
            self.auto_fuse_pose_button,
            self.correct_pose_button,
            self.save_pose_button,
            self.remove_pose_button,
            self.retrack_pose_button,
            self.alpha_extraction_mode,
            self.bg_removal_preview_button,
            self.bg_removal_clip_button,
            self.benchmark_export_button,
            self.depth_pose_export_button,
            self.render_version,
            self.protect_render_button,
            self.compare_render_button,
            self.render_details_button,
            self.delete_render_button,
            self.promote_production_button,
            self.verify_render_button,
        )
        for widget in advanced_widgets:
            if widget is self.render_version:
                continue
            host.addWidget(widget)
        self._alpha_menu = QMenu("Alpha", advanced_menu)
        advanced_menu.addMenu(self._alpha_menu)
        alpha_menu = self._alpha_menu
        self._alpha_menu_actions: list[QAction] = []
        for index in range(self.alpha_extraction_mode.count()):
            action = alpha_menu.addAction(self.alpha_extraction_mode.itemText(index))
            action.setCheckable(True)
            action.triggered.connect(
                lambda _checked=False, choice=index: self.alpha_extraction_mode.setCurrentIndex(
                    choice
                )
            )
            self._alpha_menu_actions.append(action)
        alpha_menu.addSeparator()
        self._alpha_edge_settings_action = alpha_menu.addAction("Matte Edge Settings…")
        self._alpha_edge_settings_action.triggered.connect(self._request_alpha_edge_settings)
        alpha_menu.aboutToShow.connect(self._sync_advanced_menu)
        self._advanced_menu_entries: list[tuple[QAction, QWidget]] = []
        for widget in advanced_widgets:
            if widget is self.render_version:
                continue
            label = widget.text() if hasattr(widget, "text") else ""
            if not label:
                continue
            action = advanced_menu.addAction(label)
            action.triggered.connect(lambda _checked=False, target=widget: target.click())
            self._advanced_menu_entries.append((action, widget))
        advanced_menu.aboutToShow.connect(self._sync_advanced_menu)
        self.mask_correction_action = advanced_menu.addAction("Correct Current Frame…")
        self.mask_correction_action.triggered.connect(self._request_mask_correction)
        self.remove_mask_correction_action = advanced_menu.addAction(
            "Remove Current Mask Correction…"
        )
        self.remove_mask_correction_action.triggered.connect(
            self._request_remove_mask_correction
        )
        self.relight_action = advanced_menu.addAction("VFX Passes / Relight Preview…")
        self.relight_action.triggered.connect(self._request_relight_preview)
        self.ai_background_action = advanced_menu.addAction("AI Background…")
        self.ai_background_action.triggered.connect(self._request_ai_background)

    def _request_ai_background(self) -> None:
        from nova_layer.ui.ai_background_dialog import AIBackgroundDialog

        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            self.statusBar().showMessage("Create a Smart Layer and an RGBA preview first.")
            return
        AIBackgroundDialog(self.controller, self).exec()

    def _request_mask_correction(self) -> None:
        frame_number = int(self._current_frame)
        preview = self.controller.correction_preview(frame_number)
        if preview is None:
            self.statusBar().showMessage(
                "Select a propagated non-master frame in the Shot Range first."
            )
            return
        frame, mask = preview
        self.correction_dialog = CorrectionDialog(self.controller, frame_number, frame, mask)
        self.correction_dialog.setStyleSheet(self.styleSheet())
        self.correction_dialog.show()

    def _request_remove_mask_correction(self) -> None:
        frame_number = int(self._current_frame)
        answer = QMessageBox.question(
            self,
            "Remove Mask Correction",
            f"Restore the previous tracked mask on Frame {self._frame_text(frame_number)}? "
            "The correction stays in history. Rerun tracking to update neighboring frames.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.controller.remove_interior_mask_correction(frame_number)

    def _request_relight_preview(self) -> None:
        from nova_layer.ui.relight_dialog import RelightDialog

        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            self.statusBar().showMessage("Create a Smart Layer before importing VFX passes.")
            return
        RelightDialog(self.controller, self).exec()

    def _sync_advanced_menu(self) -> None:
        for index, action in enumerate(self._alpha_menu_actions):
            action.setChecked(index == self.alpha_extraction_mode.currentIndex())
            action.setEnabled(self.alpha_extraction_mode.isEnabled())
        self._alpha_edge_settings_action.setEnabled(
            self.alpha_extraction_mode.isEnabled()
            and self.controller.alpha_extraction_mode != "mask_refine"
        )
        for action, widget in self._advanced_menu_entries:
            action.setEnabled(widget.isEnabled())
            action.setVisible(not widget.isHidden())
            if hasattr(widget, "text"):
                action.setText(widget.text())
        shot = self.controller.active_shot
        self.mask_correction_action.setEnabled(
            bool(
                shot
                and shot.smart_layers
                and self._current_frame != shot.master_frame
                and any(
                    item.frame_number == self._current_frame
                    for item in shot.smart_layers[0].temporal_observations
                )
            )
        )
        active_correction = None
        if shot and shot.smart_layers:
            active_correction = next(
                (
                    item
                    for item in shot.smart_layers[0].mask_corrections
                    if item.frame_number == self._current_frame
                ),
                None,
            )
        self.remove_mask_correction_action.setVisible(active_correction is not None)
        can_restore = bool(
            active_correction
            and active_correction.replaced_observation is not None
            and active_correction.replaced_observation.mask_reference is not None
        )
        self.remove_mask_correction_action.setEnabled(can_restore)
        self.remove_mask_correction_action.setToolTip(
            "Restore the mask before this correction"
            if can_restore else "The original tracked mask was not recorded"
        )

    def _request_open_project(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self,
            "Open NOVA Project",
            options=QFileDialog.Option.ShowDirsOnly,
        )
        if directory:
            self.controller.open_project(Path(directory))

    def _build_timeline(self) -> QFrame:
        panel = QFrame()
        panel.setObjectName("timelinePanel")
        layout = QVBoxLayout(panel)
        labels = QHBoxLayout()
        timeline_title = QLabel("TIMELINE")
        self.frame_label = QLabel("Frame —")
        labels.addWidget(timeline_title)
        labels.addStretch()
        self.lifecycle_legend = QLabel("No tracking evidence")
        self.lifecycle_legend.setToolTip("Green: Tracked · Red: Lost · Blue: Recovered")
        labels.addWidget(self.lifecycle_legend)
        labels.addWidget(self.frame_label)
        layout.addLayout(labels)
        self.timeline = LifecycleTimeline()
        self.timeline.setEnabled(False)
        self.timeline.valueChanged.connect(self._timeline_changed)
        self.timeline.shot_range_previewed.connect(self._timeline_range_previewed)
        layout.addWidget(self.timeline)
        return panel

    def _request_import(self) -> None:
        choice = QMessageBox(self)
        choice.setWindowTitle("Import Media")
        choice.setText("Choose the media type to import.")
        video_button = choice.addButton("Video File…", QMessageBox.ButtonRole.AcceptRole)
        sequence_button = choice.addButton(
            "Image Sequence Folder…",
            QMessageBox.ButtonRole.ActionRole,
        )
        choice.addButton(QMessageBox.StandardButton.Cancel)
        choice.exec()
        clicked = choice.clickedButton()

        if clicked == video_button:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Import Media",
                filter="Video Files (*.mov *.mp4 *.m4v *.avi *.mkv);;All Files (*)",
            )
            if not path:
                return
            media_path = Path(path)
        elif clicked == sequence_button:
            directory = QFileDialog.getExistingDirectory(
                self,
                "Import Image Sequence",
                options=QFileDialog.Option.ShowDirsOnly,
            )
            if not directory:
                return
            media_path = Path(directory)
        else:
            return

        self.statusBar().showMessage("Inspecting media…")
        self.controller.import_media(media_path)

    def _request_relink(self) -> None:
        choice = QMessageBox(self)
        choice.setWindowTitle("Relink Source Media")
        choice.setText("Choose the media type to relink.")
        video_button = choice.addButton("Video File…", QMessageBox.ButtonRole.AcceptRole)
        sequence_button = choice.addButton(
            "Image Sequence Folder…",
            QMessageBox.ButtonRole.ActionRole,
        )
        choice.addButton(QMessageBox.StandardButton.Cancel)
        choice.exec()
        clicked = choice.clickedButton()

        if clicked == video_button:
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Relink Source Media",
                filter="Video Files (*.mov *.mp4 *.m4v *.avi *.mkv);;All Files (*)",
            )
            if not path:
                return
            replacement = Path(path)
        elif clicked == sequence_button:
            directory = QFileDialog.getExistingDirectory(
                self,
                "Relink Image Sequence",
                options=QFileDialog.Option.ShowDirsOnly,
            )
            if not directory:
                return
            replacement = Path(directory)
        else:
            return

        if self.controller.relink_media(replacement):
            return
        shot = self.controller.active_shot
        if shot is None or shot.media.link_state.value != "changed":
            return
        answer = QMessageBox.question(
            self,
            "Confirm Changed Media",
            "The selected media differs from the original. Replace the source reference and "
            "invalidate assumptions based on the previous media?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.controller.relink_media(replacement, accept_changed=True)

    def set_shot(self, shot: Shot) -> None:
        self.alpha_extraction_mode.blockSignals(True)
        self.alpha_extraction_mode.setCurrentIndex(
            self.alpha_extraction_mode.findData(self.controller.alpha_extraction_mode)
        )
        self.alpha_extraction_mode.blockSignals(False)
        media_signature = (
            str(shot.id),
            shot.media.source_path,
            str(shot.media.fingerprint),
        )
        if media_signature != self._displayed_media_signature:
            self.viewer.clear_frame()
            self._matte_preview = None
            self._displayed_media_signature = media_signature
        self.viewer.clear_object_select_marker()
        self.viewer.clear_interaction_hud()
        maximum = shot.media.frame_count - 1
        self.media_name.setText(shot.name)
        self.media_details.setText(
            f"{shot.media.width} × {shot.media.height}\n"
            f"{shot.media.frame_rate:.3f} fps\n{shot.media.frame_count} frames"
        )
        self._update_frame_offset(shot)
        for spinbox in (self.range_start, self.range_end, self.master_frame):
            spinbox.setRange(0, maximum)
            spinbox.set_offset(self._frame_offset)
            spinbox.setEnabled(True)
        self.range_start.setValue(shot.range_start)
        self.range_end.setValue(shot.range_end)
        self.master_frame.setValue(shot.master_frame)
        self.timeline.setRange(0, maximum)
        self.timeline.set_shot_range(shot.range_start, shot.range_end, shot.master_frame)
        self.timeline.setValue(shot.master_frame)
        self.timeline.setEnabled(shot.media.link_state == MediaLinkState.LINKED)
        self.apply_button.setEnabled(True)
        self.body_25_button.setEnabled(True)
        self._refresh_viewer_guidance_from_controller()
        if shot.smart_layers:
            layer = shot.smart_layers[0]
            self.timeline.set_observations(layer.temporal_observations)
            self.timeline.set_skeleton_corrections(layer.skeleton_corrections)
            self.retrack_pose_button.setVisible(bool(layer.skeleton_corrections))
            self.bg_removal_preview_button.setVisible(bool(layer.frame_results))
            self._refresh_background_removal_clip_controls()
            self.benchmark_export_button.setVisible(
                layer.object_identity.maturity_state
                in {MaturityState.VALIDATED, MaturityState.PRODUCTION_READY}
            )
            self.depth_pose_export_button.setVisible(self._pose_export_available(shot))
            self._refresh_render_controls(layer.renders)
            self._refresh_production_ready_button(layer)
        else:
            self.timeline.set_observations([])
            self.timeline.set_skeleton_corrections([])
            self.retrack_pose_button.setVisible(False)
            self.bg_removal_preview_button.setVisible(False)
            self._refresh_background_removal_clip_controls()
            self.benchmark_export_button.setVisible(False)
            self.depth_pose_export_button.setVisible(False)
            self.promote_production_button.setVisible(False)
            self._refresh_render_controls([])
        self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
        self.statusBar().showMessage(
            "Media ready — Object Select is active. Click a person or object, "
            "or use Include / Exclude / Region then Generate Hypothesis."
        )
        self._refresh_depth_assist_empty_state()
        self._sync_viewer_seed_mode()
        self._refresh_first_use_instruction()
        self._refresh_workflow_enabled()

    def _update_frame_offset(self, shot: Shot) -> None:
        """Show frames by the media's own numbers (frame_0180.png → 180)."""
        source = shot.media.source_path
        signature = (str(shot.id), source, str(shot.media.fingerprint))
        if signature == self._frame_offset_signature:
            return
        self._frame_offset_signature = signature
        self._frame_offset = sequence_first_frame_number(Path(source)) if source else 0

    def _frame_text(self, frame_index: object) -> str:
        if isinstance(frame_index, bool) or not isinstance(frame_index, int):
            return str(frame_index)
        return str(frame_index + self._frame_offset)

    def set_frame(self, frame_number: int, frame: NDArray[np.uint8]) -> None:
        self._discard_skeleton_correction()
        previous = int(self._current_frame)
        self._current_frame = frame_number
        self._source_frame = (int(frame_number), frame)
        self.viewer.set_frame(frame)
        if int(frame_number) != previous:
            self.viewer.clear_interaction_hud()
        if self.viewer.object_select_marker_frame is not None and int(
            self.viewer.object_select_marker_frame
        ) != int(frame_number):
            self.viewer.clear_object_select_marker()
        tracked_skeleton = None
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers and frame_number != shot.master_frame:
            observation = next(
                (
                    item
                    for item in shot.smart_layers[0].temporal_skeleton_observations
                    if item.frame_number == frame_number
                ),
                None,
            )
            if observation is not None:
                tracked_skeleton = observation.skeleton
        self.viewer.set_tracked_skeleton(tracked_skeleton)
        self.correct_pose_button.setEnabled(tracked_skeleton is not None)
        has_correction = bool(
            shot
            and shot.smart_layers
            and any(
                item.frame_number == frame_number
                for item in shot.smart_layers[0].skeleton_corrections
            )
        )
        self.remove_pose_button.setVisible(has_correction)
        self.frame_label.setText(f"Frame {self._frame_text(frame_number)}")
        self._last_pixel_inspection_key = None
        if self.pixel_inspector_dock.isVisible() and self._pixel_hover_xy is not None:
            self._schedule_pixel_inspection(*self._pixel_hover_xy)
        self._schedule_histogram_refresh()
        self._schedule_false_color_refresh()
        self._schedule_performance_hud_refresh()
        self._refresh_first_use_instruction()

    def _timeline_changed(self, frame_number: int) -> None:
        self._discard_skeleton_correction()
        self.correct_pose_button.setEnabled(False)
        self.remove_pose_button.setVisible(False)
        self.frame_label.setText(f"Frame {self._frame_text(frame_number)}")
        self._pending_frame = frame_number
        self._scrub_timer.start()

    def _request_pending_frame(self) -> None:
        self.controller.request_frame(self._pending_frame)

    def _timeline_range_previewed(self, start: int, end: int, master: int) -> None:
        self.range_start.setValue(start)
        self.range_end.setValue(end)
        self.master_frame.setValue(master)
        self.statusBar().showMessage(
            f"Shot Range preview: {self._frame_text(start)}–{self._frame_text(end)} · "
            f"Master Frame {self._frame_text(master)} · Apply to save"
        )

    def _apply_shot_settings(self) -> None:
        if self.controller.update_shot_selection(
            self.range_start.value(),
            self.range_end.value(),
            self.master_frame.value(),
        ):
            self.timeline.set_shot_range(
                self.range_start.value(), self.range_end.value(), self.master_frame.value()
            )
            self.timeline.setValue(self.master_frame.value())
            self.statusBar().showMessage("Shot Range and Master Frame saved")
            self._refresh_background_removal_clip_controls()

    @property
    def click_tool(self) -> ClickTool:
        return self._click_tool

    @property
    def object_select_active(self) -> bool:
        button = self.click_tool_buttons.get(ClickTool.OBJECT_SELECT)
        if button is None or not button.isChecked():
            return False
        if self.depth_assist_panel.pick_button.isChecked():
            return False
        if self.correct_pose_button.isChecked():
            return False
        return self._click_tool == ClickTool.OBJECT_SELECT

    def _uncheck_all_click_tools(self) -> None:
        self._click_tool_group.blockSignals(True)
        for button in self.click_tool_buttons.values():
            action = button.defaultAction()
            if action is not None:
                action.blockSignals(True)
                action.setChecked(False)
                action.blockSignals(False)
            else:
                button.blockSignals(True)
                button.setChecked(False)
                button.blockSignals(False)
        self._click_tool_group.blockSignals(False)

    def _on_click_tool_triggered(self, action: QAction) -> None:
        raw = action.data()
        try:
            tool = ClickTool(str(raw))
        except ValueError:
            return
        self._set_click_tool(tool, checked=action.isChecked())

    def _set_click_tool(self, tool: ClickTool, *, checked: bool = True) -> None:
        self._discard_skeleton_correction()
        if not checked:
            tool = ClickTool.OBJECT_SELECT
        if self.depth_assist_panel.pick_button.isChecked():
            self.depth_assist_panel.pick_button.blockSignals(True)
            self.depth_assist_panel.pick_button.setChecked(False)
            self.depth_assist_panel.pick_button.blockSignals(False)
        self._click_tool = tool
        for candidate, button in self.click_tool_buttons.items():
            action = button.defaultAction()
            want = candidate == tool
            if action is not None and action.isChecked() != want:
                action.blockSignals(True)
                action.setChecked(want)
                action.blockSignals(False)
            elif action is None and button.isChecked() != want:
                button.blockSignals(True)
                button.setChecked(want)
                button.blockSignals(False)
        self.viewer.set_mode(_CLICK_TOOL_TO_GUIDANCE[tool])
        if tool != ClickTool.OBJECT_SELECT:
            self.viewer.clear_object_select_marker()
            self.viewer.clear_interaction_hud()
        self._sync_object_select_to_panel()
        self._sync_viewer_seed_mode()
        self._refresh_first_use_instruction()
        if tool == ClickTool.OBJECT_SELECT:
            self.depth_assist_panel.set_status(
                "Object Select — click a person or object to create a proposal."
            )
        elif tool == ClickTool.INCLUDE:
            self.statusBar().showMessage(
                "Include — click missing areas. Generate Hypothesis when ready."
            )
        elif tool == ClickTool.EXCLUDE:
            self.statusBar().showMessage(
                "Exclude — click areas to remove. Generate Hypothesis when ready."
            )
        elif tool == ClickTool.REGION:
            self.statusBar().showMessage(
                "Region Select — drag a box around the object, then Generate Hypothesis."
            )

    def _select_guidance_mode(self, mode: GuidanceMode, checked: bool) -> None:
        reverse = {
            GuidanceMode.POSITIVE: ClickTool.INCLUDE,
            GuidanceMode.NEGATIVE: ClickTool.EXCLUDE,
            GuidanceMode.BOUNDING_REGION: ClickTool.REGION,
            GuidanceMode.SKELETON: ClickTool.BONE,
        }
        if mode == GuidanceMode.NAVIGATE:
            if self.depth_assist_panel.pick_button.isChecked():
                return
            self._set_click_tool(ClickTool.OBJECT_SELECT, checked=True)
            return
        mapped = reverse.get(mode)
        if mapped is None:
            return
        self._set_click_tool(mapped, checked=checked)

    def _refresh_first_use_instruction(self) -> None:
        shot = self.controller.active_shot
        has_media = (
            shot is not None and shot.media is not None and self.viewer.original_frame is not None
        )
        skeleton = self.viewer.skeleton_guidance
        has_guidance = bool(
            self.viewer.points
            or self.viewer.bounding_region is not None
            or skeleton.joints
            or skeleton.bones
        )
        has_proposal = (
            self.controller.one_click_in_progress
            or self.controller.selection_extend_active
            or self.accept_button.isEnabled()
            or self.viewer._mask_overlay is not None
            or self.viewer.interaction_hud is not None
        )
        show = has_media and self.object_select_active and not has_guidance and not has_proposal
        if show:
            self.viewer.set_first_use_instruction(
                "Select an object",
                "Click a person or object to create a layer proposal.",
            )
        else:
            self.viewer.set_first_use_instruction(None)

    def _toggle_skeleton_correction(self, checked: bool) -> None:
        self._uncheck_all_click_tools()
        self.viewer.clear_object_select_marker()
        self._sync_viewer_seed_mode()
        if not checked:
            self._discard_skeleton_correction()
            self._set_click_tool(ClickTool.OBJECT_SELECT)
            return
        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            self._discard_skeleton_correction()
            self._set_click_tool(ClickTool.OBJECT_SELECT)
            return
        layer = shot.smart_layers[0]
        observation = next(
            (
                item
                for item in layer.temporal_skeleton_observations
                if item.frame_number == self._current_frame
            ),
            None,
        )
        if observation is None:
            self._discard_skeleton_correction()
            self._set_click_tool(ClickTool.OBJECT_SELECT)
            return
        self._pending_skeleton_correction = observation.skeleton.model_copy(deep=True)
        self.viewer.begin_skeleton_correction(self._pending_skeleton_correction)
        self._sync_viewer_seed_mode()
        self._refresh_first_use_instruction()
        self.statusBar().showMessage("Pose correction — drag magenta joints, then choose Save Pose")

    def _stage_skeleton_correction(self, skeleton: SkeletonGuidance) -> None:
        self._pending_skeleton_correction = skeleton.model_copy(deep=True)
        self.save_pose_button.setVisible(True)
        self.statusBar().showMessage("Pose correction changed · Save Pose to commit")

    def _save_skeleton_correction(self) -> None:
        skeleton = self._pending_skeleton_correction
        if skeleton is None:
            return
        self.controller.apply_skeleton_correction(self._current_frame, skeleton)

    def _skeleton_correction_applied(
        self,
        frame_number: int,
        skeleton: SkeletonGuidance,
    ) -> None:
        if frame_number == self._current_frame:
            self.viewer.set_tracked_skeleton(skeleton)
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self.timeline.set_skeleton_corrections(shot.smart_layers[0].skeleton_corrections)
            self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
            self.depth_pose_export_button.setVisible(self._pose_export_available(shot))
        self._discard_skeleton_correction()
        self.correct_pose_button.setEnabled(True)
        self.remove_pose_button.setVisible(True)
        self.retrack_pose_button.setVisible(True)
        self.statusBar().showMessage(
            f"Artist pose correction saved · Frame {self._frame_text(frame_number)}"
        )

    def _remove_skeleton_correction(self) -> None:
        answer = QMessageBox.question(
            self,
            "Remove Pose Correction",
            f"Restore the model-tracked pose on Frame {self._frame_text(self._current_frame)}?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.controller.remove_skeleton_correction(self._current_frame)

    def _skeleton_correction_removed(
        self,
        frame_number: int,
        restored_skeleton: SkeletonGuidance | None,
    ) -> None:
        if frame_number == self._current_frame:
            self.viewer.set_tracked_skeleton(restored_skeleton)
            self.correct_pose_button.setEnabled(restored_skeleton is not None)
        self.remove_pose_button.setVisible(False)
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self.timeline.set_skeleton_corrections(shot.smart_layers[0].skeleton_corrections)
            self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
            self.retrack_pose_button.setVisible(bool(shot.smart_layers[0].skeleton_corrections))
            self.depth_pose_export_button.setVisible(self._pose_export_available(shot))
        self.statusBar().showMessage(
            f"Pose correction removed · Frame {self._frame_text(frame_number)}"
        )

    def _skeleton_retracking_ready(self, observations: list[object]) -> None:
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            layer = shot.smart_layers[0]
            self.timeline.set_observations(layer.temporal_observations)
            self.timeline.set_skeleton_corrections(layer.skeleton_corrections)
            self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
            current = next(
                (
                    item
                    for item in layer.temporal_skeleton_observations
                    if item.frame_number == self._current_frame
                ),
                None,
            )
            self.viewer.set_tracked_skeleton(current.skeleton if current is not None else None)
        self.statusBar().showMessage(
            f"Pose track updated from artist anchors · {len(observations)} frames"
        )

    def _review_skeleton_fusion(self, candidate: SkeletonFusionCandidate) -> None:
        self.viewer.set_fusion_preview(
            candidate.detected_skeleton,
            candidate.fused_skeleton,
            joint_depths=candidate.joint_depths,
            depth_confidences=candidate.depth_confidences,
        )
        conflicts = ", ".join(candidate.conflict_labels) if candidate.conflict_labels else "none"
        depth_values = list(candidate.joint_depths.values())
        depth_summary = (
            f"{len(depth_values)} samples · {min(depth_values):.3f}–{max(depth_values):.3f}"
            if depth_values
            else "no sampled depth"
        )
        answer = QMessageBox.question(
            self,
            "Review Artist-Guided Skeleton Fusion",
            "Orange: automatic detection\n"
            "Green: fused proposal\n"
            "Yellow: artist guidance\n\n"
            f"Matched joints: {len(candidate.joint_confidences)}\n"
            f"Depth evidence: {depth_summary}\n"
            f"Conflicts kept at artist positions: {conflicts}\n\n"
            "Accept the fused skeleton?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        self.controller.review_skeleton_fusion(
            candidate.id,
            accept=answer == QMessageBox.StandardButton.Yes,
        )

    def _skeleton_fusion_reviewed(self, candidate: SkeletonFusionCandidate) -> None:
        self.viewer.set_fusion_preview(None, None)
        shot = self.controller.active_shot
        if candidate.status == "accepted" and shot is not None and shot.smart_layers:
            if candidate.frame_number == shot.master_frame:
                self._refresh_viewer_guidance_from_controller()
            elif candidate.frame_number == self._current_frame:
                self.viewer.set_tracked_skeleton(candidate.fused_skeleton)
        if shot is not None:
            self.depth_pose_export_button.setVisible(self._pose_export_available(shot))
        self.statusBar().showMessage(
            f"Skeleton fusion {candidate.status} · Frame {self._frame_text(candidate.frame_number)}"
        )

    def _discard_skeleton_correction(self) -> None:
        self._pending_skeleton_correction = None
        if hasattr(self, "save_pose_button"):
            self.save_pose_button.setVisible(False)
        if hasattr(self, "correct_pose_button"):
            self.correct_pose_button.setChecked(False)
        if hasattr(self, "viewer"):
            self.viewer.end_skeleton_correction()

    def _save_guidance(
        self,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
        skeleton_guidance: SkeletonGuidance,
    ) -> None:
        layer = self.controller.update_artist_guidance(
            points,
            bounding_region,
            skeleton_guidance,
        )
        if layer is not None:
            if self._depth_study_recorder.is_recording:
                new_keys = {(round(p.x, 6), round(p.y, 6), p.polarity) for p in points}
                old_keys = set(self._study_last_points)
                for key in new_keys - old_keys:
                    if key[2] == "positive":
                        self._record_study_event(EVENT_MANUAL_POSITIVE)
                    elif key[2] == "negative":
                        self._record_study_event(EVENT_MANUAL_NEGATIVE)
                old_bbox = self._study_last_bbox
                bbox_changed = (old_bbox is None) != (bounding_region is None)
                if old_bbox is not None and bounding_region is not None:
                    bbox_changed = (
                        abs(old_bbox.x - bounding_region.x) > 1e-9
                        or abs(old_bbox.y - bounding_region.y) > 1e-9
                        or abs(old_bbox.width - bounding_region.width) > 1e-9
                        or abs(old_bbox.height - bounding_region.height) > 1e-9
                    )
                if bbox_changed and bounding_region is not None:
                    self._record_study_event(EVENT_BBOX_CHANGED, bbox_present=True)
                self._study_last_points = tuple(
                    (round(p.x, 6), round(p.y, 6), p.polarity) for p in points
                )
                self._study_last_bbox = bounding_region
            self._update_guidance_summary(points, bounding_region, skeleton_guidance)
            self.statusBar().showMessage("Artist Guidance saved")
        else:
            self.viewer.cancel_guidance_stroke()
            self._refresh_viewer_guidance_from_controller()
            self._study_last_points = tuple(
                (round(point.x, 6), round(point.y, 6), point.polarity)
                for point in self.viewer.points
            )
            self._study_last_bbox = self.viewer.bounding_region
        self._refresh_workflow_enabled()

    def _apply_body_25_preset(self) -> None:
        if self.viewer.skeleton_guidance.joints:
            answer = QMessageBox.question(
                self,
                "Replace Skeleton Guidance",
                "Replace the current skeleton with a neutral OpenPose BODY_25-compatible preset?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.viewer.apply_skeleton_preset(openpose_body_25_preset())
        self._set_click_tool(ClickTool.BONE)
        self.statusBar().showMessage(
            "BODY_25-compatible skeleton added · drag additional bones or relabel joints"
        )

    def _label_skeleton_joint(self, joint_id: UUID, current_label: str | None) -> None:
        label, accepted = QInputDialog.getText(
            self,
            "Label Skeleton Joint",
            "Semantic label (for example: left_shoulder)",
            text=current_label or "",
        )
        if not accepted:
            return
        normalized = label.strip().lower().replace("-", "_").replace(" ", "_")
        semantic_label = normalized or None
        if self.viewer.set_skeleton_joint_label(joint_id, semantic_label):
            self.statusBar().showMessage(
                f"Skeleton joint label saved · {semantic_label or 'unlabeled'}"
            )
            return
        QMessageBox.warning(
            self,
            "Invalid Joint Label",
            "Use a unique snake_case label beginning with a letter, such as left_shoulder.",
        )

    def _show_hypothesis(
        self,
        frame_number: int,
        mask: NDArray[np.uint8],
        confidence: float,
    ) -> None:
        display_frame = self.controller.consume_one_click_display_frame()
        if display_frame is not None and int(display_frame) != int(self._current_frame):
            self.depth_assist_panel.set_analyzing(False)
            self.depth_assist_panel.set_status(f"Proposal completed for frame {display_frame}")
            return
        self.viewer.clear_depth_region_mask()
        self.viewer.set_mask_overlay(mask)
        self.frame_label.setText(
            f"Frame {self._frame_text(frame_number)} · Hypothesis {confidence:.0%}"
        )
        self._show_review_controls(True)
        self.proposal_status_label.setText("Proposal ready")
        self.statusBar().showMessage(
            "Proposal ready — Accept, Reject, or use Include / Exclude to refine."
        )
        if (
            self.viewer.interaction_hud is None
            or self.viewer.interaction_hud[0] != "Selection updated"
        ):
            self.viewer.set_interaction_hud("Ready for review")
        self._refresh_first_use_instruction()
        self._refresh_workflow_enabled()

    def _set_hypothesis_state(self, state: str) -> None:
        if state == "confirmed":
            self._show_review_controls(False)
            self.bg_removal_preview_button.setVisible(True)
            self.statusBar().showMessage("Object Identity confirmed")
            self._record_study_event(EVENT_HYPOTHESIS_ACCEPTED)
            self._refresh_workflow_enabled()
        elif state == "rejected":
            self.viewer.set_mask_overlay(None)
            self._show_review_controls(False)
            self.bg_removal_preview_button.setVisible(False)
            self.statusBar().showMessage("Hypothesis rejected — use Include / Exclude to refine")
            self._record_study_event(EVENT_HYPOTHESIS_REJECTED)
            if self._study_saw_hypothesis:
                self._record_study_event(EVENT_REFINE_ROUND_STARTED)
            self._refresh_first_use_instruction()
            self._refresh_workflow_enabled()

    def _show_validation_ready(self, frame_results: list[object]) -> None:
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self.timeline.set_observations(shot.smart_layers[0].temporal_observations)
            self.timeline.set_skeleton_corrections(shot.smart_layers[0].skeleton_corrections)
            self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
        self.statusBar().showMessage(
            f"Propagation complete — {len(frame_results)} validation frames ready"
        )
        self.validation_dialog = ValidationDialog(self.controller)
        self.validation_dialog.setStyleSheet(self.styleSheet())
        self.validation_dialog.show()

    def _validation_state_changed(self, frame_results: list[object]) -> None:
        del frame_results
        shot = self.controller.active_shot
        layer = shot.smart_layers[0] if shot and shot.smart_layers else None
        renderable = bool(
            layer
            and layer.object_identity.maturity_state
            in {MaturityState.VALIDATED, MaturityState.PRODUCTION_READY}
        )
        self.render_button.setEnabled(renderable)
        self._refresh_background_removal_clip_controls()
        if layer is not None:
            self.bg_removal_preview_button.setVisible(bool(layer.frame_results) or renderable)
        self.benchmark_export_button.setVisible(renderable)
        if shot is not None:
            self.depth_pose_export_button.setVisible(self._pose_export_available(shot))
        if layer is not None:
            self._refresh_production_ready_button(layer)
        else:
            self.promote_production_button.setVisible(False)

    def _mask_correction_applied(
        self, frame_number: int, mask: NDArray[np.uint8], confidence: float
    ) -> None:
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self.timeline.set_observations(shot.smart_layers[0].temporal_observations)
            self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
        if frame_number == self._current_frame:
            self.viewer.set_mask_overlay(mask)
        self.statusBar().showMessage(
            f"Frame {self._frame_text(frame_number)} correction saved ({confidence:.0%}); "
            "rerun tracking to update neighbors."
        )

    def _mask_correction_removed(
        self, frame_number: int, mask: NDArray[np.uint8], confidence: float
    ) -> None:
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self.timeline.set_observations(shot.smart_layers[0].temporal_observations)
            self.lifecycle_legend.setText(self.timeline.lifecycle_summary())
        if frame_number == self._current_frame:
            self.viewer.set_mask_overlay(mask)
        self.statusBar().showMessage(
            f"Frame {self._frame_text(frame_number)} original mask restored ({confidence:.0%}); "
            "rerun tracking to update neighbors."
        )

    @staticmethod
    def _pose_export_available(shot: Shot) -> bool:
        if not shot.smart_layers:
            return False
        layer = shot.smart_layers[0]
        if not layer.artist_intent.skeleton_guidance.semantic_joint_map():
            return False
        return any(
            correction.frame_number == shot.master_frame
            for correction in layer.skeleton_corrections
        ) or any(
            candidate.frame_number == shot.master_frame and candidate.status == "accepted"
            for candidate in layer.skeleton_fusion_candidates
        )

    def _request_benchmark_export(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self,
            "Choose Real-Footage Benchmark Dataset",
        )
        if not directory:
            return
        case_id, accepted = QInputDialog.getText(
            self,
            "Add Benchmark Case",
            "Case ID (for example: human-closeup-01)",
        )
        if accepted and case_id.strip():
            self.controller.export_benchmark_case(Path(directory), case_id.strip())

    def _benchmark_case_exported(self, case_id: str, manifest_path: str) -> None:
        self.statusBar().showMessage(
            f"Benchmark candidate '{case_id}' added · human QA required · {manifest_path}"
        )

    def _request_depth_pose_export(self) -> None:
        directory = QFileDialog.getExistingDirectory(self, "Choose Depth/Pose QA Dataset")
        if not directory:
            return
        case_id, accepted = QInputDialog.getText(
            self,
            "Add Pose QA Case",
            "Case ID (for example: standing-person-front-01)",
        )
        if accepted and case_id.strip():
            self.controller.export_depth_pose_case(Path(directory), case_id.strip())

    def _depth_pose_case_exported(
        self, case_id: str, manifest_path: str, ground_truth_source: str
    ) -> None:
        source = ground_truth_source.replace("_", " ")
        self.statusBar().showMessage(
            f"Pose QA candidate '{case_id}' added from {source} · human QA required · "
            f"{manifest_path}"
        )

    def _skeleton_tracking_ready(self, observations: list[object]) -> None:
        self.statusBar().showMessage(
            f"Skeleton tracking complete · {len(observations)} temporal pose frames"
        )

    def _smart_layer_render_ready(self, render: object) -> None:
        version = getattr(render, "version", "—")
        frame_start = getattr(render, "frame_start", "—")
        frame_end = getattr(render, "frame_end", "—")
        self.statusBar().showMessage(
            f"Smart Layer render v{version} ready · frames {frame_start}–{frame_end}"
        )
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self._refresh_render_controls(shot.smart_layers[0].renders)
            index = self.render_version.findData(version)
            if index >= 0:
                self.render_version.setCurrentIndex(index)

    def _refresh_render_controls(self, renders: Sequence[SmartLayerRender]) -> None:
        current = self.render_version.currentData()
        shot = self.controller.active_shot
        self.render_version.blockSignals(True)
        self.render_version.clear()
        for render in renders:
            if shot is None:
                label = f"Render v{render.version:04d} · {render.frame_start}–{render.frame_end}"
                if render.protected:
                    label += " · Protected"
            else:
                label = render_combo_label(
                    render,
                    range_start=shot.range_start,
                    range_end=shot.range_end,
                )
            self.render_version.addItem(label, render.version)
        if current is not None:
            index = self.render_version.findData(current)
            if index >= 0:
                self.render_version.setCurrentIndex(index)
        self.render_version.blockSignals(False)
        available = self.render_version.count() > 0
        self.render_version.setVisible(available)
        self.protect_render_button.setVisible(available)
        self.compare_render_button.setVisible(self.render_version.count() > 1)
        self.render_details_button.setVisible(available)
        self.delete_render_button.setVisible(available)
        self.export_button.setEnabled(available)
        self.export_button.setVisible(True)
        self.verify_render_button.setVisible(available)
        if shot is not None and shot.smart_layers:
            self._refresh_production_ready_button(shot.smart_layers[0])
        else:
            self.promote_production_button.setVisible(False)
        self._render_version_changed()

    def _refresh_production_ready_button(self, layer: object) -> None:
        maturity = getattr(getattr(layer, "object_identity", None), "maturity_state", None)
        has_renders = bool(getattr(layer, "renders", ()))
        eligible = maturity == MaturityState.VALIDATED and has_renders
        already = maturity == MaturityState.PRODUCTION_READY
        self.promote_production_button.setVisible(eligible or already)
        self.promote_production_button.setEnabled(eligible)
        self.promote_production_button.setText(
            "Production Ready" if already else "Mark Production Ready"
        )

    def _request_production_ready(self) -> None:
        confirmed = QMessageBox.question(
            self,
            "Mark Production Ready",
            "Promote this validated Smart Layer to production_ready maturity?",
        )
        if confirmed != QMessageBox.StandardButton.Yes:
            return
        self.controller.promote_to_production_ready()

    def _production_ready_changed(self, layer: object) -> None:
        self._refresh_production_ready_button(layer)
        self.render_button.setEnabled(True)
        self.bg_removal_preview_button.setVisible(True)
        self._refresh_background_removal_clip_controls()
        self.benchmark_export_button.setVisible(True)
        self.statusBar().showMessage("Smart Layer marked production ready")

    def _selected_render(self) -> SmartLayerRender | None:
        version = self.render_version.currentData()
        shot = self.controller.active_shot
        if not isinstance(version, int) or shot is None or not shot.smart_layers:
            return None
        return next(
            (render for render in shot.smart_layers[0].renders if render.version == version),
            None,
        )

    def _render_version_changed(self, index: int = -1) -> None:
        del index
        render = self._selected_render()
        protected = bool(render and render.protected)
        self.protect_render_button.blockSignals(True)
        self.protect_render_button.setChecked(protected)
        self.protect_render_button.setText("Protected" if protected else "Protect Version")
        self.protect_render_button.blockSignals(False)
        self.delete_render_button.setEnabled(render is not None and not protected)
        current_version = render.version if render is not None else None
        has_previous = (
            any(
                isinstance(self.render_version.itemData(item), int)
                and self.render_version.itemData(item) < current_version
                for item in range(self.render_version.count())
            )
            if current_version is not None
            else False
        )
        self.compare_render_button.setEnabled(has_previous)

    def _toggle_render_protection(self, protected: bool) -> None:
        render = self._selected_render()
        if render is None or not self.controller.set_render_protected(render.version, protected):
            self._render_version_changed()

    def _compare_previous_render(self) -> None:
        render = self._selected_render()
        if render is None:
            return
        previous_versions = [
            version
            for item in range(self.render_version.count())
            if isinstance((version := self.render_version.itemData(item)), int)
            and version < render.version
        ]
        if previous_versions:
            self.controller.compare_render_versions(max(previous_versions), render.version)

    def _render_protection_changed(self, version: int, protected: bool) -> None:
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self._refresh_render_controls(shot.smart_layers[0].renders)
            index = self.render_version.findData(version)
            if index >= 0:
                self.render_version.setCurrentIndex(index)
        state = "protected" if protected else "unprotected"
        self.statusBar().showMessage(f"Render v{version:04d} {state}")

    def _render_comparison_ready(self, report: object) -> None:
        base = getattr(report, "base_version", 0)
        target = getattr(report, "target_version", 0)
        shared = getattr(report, "shared_frames", 0)
        if bool(getattr(report, "identical", False)):
            self.statusBar().showMessage(
                f"Render v{base:04d} and v{target:04d} are identical · {shared} shared frames"
            )
            return
        changed = len(getattr(report, "changed_frames", ()))
        added = len(getattr(report, "added_frames", ()))
        removed = len(getattr(report, "removed_frames", ()))
        self.statusBar().showMessage(
            f"Render v{base:04d} → v{target:04d}: "
            f"{changed} changed · {added} added · {removed} removed"
        )

    def _delete_selected_render(self) -> None:
        render = self._selected_render()
        if render is None:
            return
        answer = QMessageBox.question(
            self,
            "Delete Render Version",
            f"Delete Smart Layer render v{render.version:04d} and all of its PNG frames?\n\n"
            "This cannot be undone.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.controller.delete_smart_layer_render(render.version)

    def _show_render_details(self) -> None:
        render = self._selected_render()
        if render is None:
            return
        report = self.controller.inspect_smart_layer_render(render.version)
        if report is None:
            return
        integrity = "Valid" if report.integrity_valid else "Failed"
        protection = "Protected" if report.protected else "Unprotected"
        size = self._format_byte_size(report.storage_bytes)
        details = (
            f"Render version: v{report.version:04d}\n"
            f"Source Smart Layer: v{report.source_layer_version}\n"
            f"Created: {report.created_at}\n"
            f"Frame range: {report.frame_start}–{report.frame_end} "
            f"({report.frame_count} frames)\n"
            f"Storage: {size}\n"
            f"Protection: {protection}\n"
            f"Integrity: {integrity}"
        )
        if report.issues:
            details += "\n\nIssues:\n" + "\n".join(f"• {issue}" for issue in report.issues)
        QMessageBox.information(self, "Smart Layer Render Details", details)

    @staticmethod
    def _format_byte_size(size: int) -> str:
        value = float(size)
        for unit in ("B", "KB", "MB", "GB"):
            if value < 1024.0 or unit == "GB":
                return f"{value:.0f} {unit}" if unit == "B" else f"{value:.1f} {unit}"
            value /= 1024.0
        return f"{size} B"

    def _render_deleted(self, version: int) -> None:
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self._refresh_render_controls(shot.smart_layers[0].renders)
        else:
            self._refresh_render_controls([])
        self.statusBar().showMessage(f"Render v{version:04d} deleted")

    def _request_smart_layer_render(self) -> None:
        if self.controller.alpha_extraction_mode == "mask_refine":
            self.controller.start_smart_layer_render()
        else:
            self._request_background_removal_clip()

    def _alpha_extraction_changed(self, _index: int) -> None:
        mode = str(self.alpha_extraction_mode.currentData())
        if not self.controller.set_alpha_extraction_mode(mode):
            self.alpha_extraction_mode.blockSignals(True)
            self.alpha_extraction_mode.setCurrentIndex(
                self.alpha_extraction_mode.findData(self.controller.alpha_extraction_mode)
            )
            self.alpha_extraction_mode.blockSignals(False)
            return
        available, message = self.controller.background_removal_provider_available()
        self.alpha_extraction_mode.setToolTip(message)
        self.render_button.setToolTip(f"Render using {self.alpha_extraction_mode.currentText()}")
        self.bg_removal_preview_button.setEnabled(available)
        self.statusBar().showMessage(message)
        self._refresh_background_removal_clip_controls()

    def _request_alpha_edge_settings(self) -> None:
        if self.controller.alpha_extraction_mode == "mask_refine":
            return
        dialog = AlphaEdgeSettingsDialog(
            self.controller.alpha_extraction_recipe, self,
            shot_analyzer=self.controller.analyze_shot_for_matting,
        )
        if not dialog.exec():
            return
        runtime = dialog.selected_runtime()
        if runtime is not None and not self.controller.set_matting_runtime(runtime):
            return
        if self.controller.set_alpha_extraction_recipe(dialog.selected_recipe()):
            available, message = self.controller.background_removal_provider_available()
            self.alpha_extraction_mode.setToolTip(message)
            self.statusBar().showMessage(
                "Matte edge settings saved. Preview the frame before processing the clip."
                if available else message
            )

    def _request_background_removal_preview(self) -> None:
        self.controller.start_background_removal_preview(self._current_frame)

    def _request_background_removal_clip(self) -> None:
        readiness = self.controller.background_removal_clip_readiness()
        if not readiness.ready:
            QMessageBox.warning(
                self,
                "Background Removal Not Ready",
                readiness.reason,
            )
            self.statusBar().showMessage(readiness.reason)
            self._refresh_background_removal_clip_controls()
            return
        self.controller.start_background_removal_clip()

    def _refresh_background_removal_clip_controls(self) -> None:
        readiness = self.controller.background_removal_clip_readiness()
        self.bg_removal_clip_button.setVisible(True)
        busy = not self.cancel_button.isHidden()
        self.bg_removal_clip_button.setEnabled(readiness.ready and not busy)
        if readiness.ready:
            self.bg_removal_clip_button.setToolTip(
                "Run Background Removal across the shot range, then Export"
            )
        else:
            self.bg_removal_clip_button.setToolTip(readiness.reason)

    def _background_removal_preview_ready(
        self,
        frame_number: int,
        rgba: NDArray[np.uint8],
    ) -> None:
        self._matte_preview = (int(frame_number), np.asarray(rgba, dtype=np.uint8).copy())
        if frame_number != self._current_frame:
            self.statusBar().showMessage(
                f"Alpha preview completed for frame {self._frame_text(frame_number)}"
            )
            return
        self._show_matte_preview()
        self.statusBar().showMessage(
            f"Background Removal preview ready — frame {self._frame_text(frame_number)} "
            "(use Process Clip then Export for a full range)"
        )

    def _request_render_export(self) -> None:
        from nova_layer.export.smart_layer import (
            EXPORT_FORMAT_CHOICES,
            SCENE_LINEAR_EXPORT_DESCRIPTION,
            ExportFormat,
            SmartLayerExportError,
        )

        if not self.cancel_button.isHidden():
            QMessageBox.warning(
                self,
                "Export Busy",
                "Another processing job is running. Cancel it before exporting.",
            )
            return
        format_labels = {label: format_id for label, format_id, _desc in EXPORT_FORMAT_CHOICES}
        descriptions = {label: desc for label, _format_id, desc in EXPORT_FORMAT_CHOICES}
        prompt = (
            "Production format:\n\n"
            "OpenEXR — Current Render Look:\n"
            "  PREVIEW/SOURCE render RGB packaged as half EXR (not scene-linear).\n\n"
            "OpenEXR — Scene Linear:\n"
            f"  {SCENE_LINEAR_EXPORT_DESCRIPTION}\n"
            "  Viewer look is not applied (true scene export)."
        )
        label, accepted = QInputDialog.getItem(
            self,
            "Export Smart Layer Render",
            prompt,
            list(format_labels),
            0,
            False,
        )
        if not accepted:
            return
        format_id = format_labels[label]
        if format_id == ExportFormat.SCENE_OPENEXR_SEQUENCE.value:
            try:
                shot = self.controller.active_shot
                if shot is None:
                    raise SmartLayerExportError(
                        "True Scene export requires an active shot with an EXR "
                        "image sequence and OpenImageIO."
                    )
                self.controller._validate_true_scene_export_ready(shot)
            except SmartLayerExportError as exc:
                QMessageBox.warning(
                    self,
                    "Scene Linear Export Unavailable",
                    f"{descriptions[label]}\n\n{exc}",
                )
                return
        directory = QFileDialog.getExistingDirectory(self, "Export Smart Layer Render")
        if not directory:
            return
        version = self.render_version.currentData()
        if not isinstance(version, int):
            QMessageBox.warning(
                self,
                "Export Render",
                "No Smart Layer render is selected. Process Clip (Background Removal) "
                "or Render Smart Layer first, then export.",
            )
            return
        started = self.controller.start_smart_layer_export(
            Path(directory),
            version,
            format=format_id,
        )
        if not started:
            return

    def _smart_layer_export_ready(self, export_path: str) -> None:
        self.statusBar().showMessage(f"Smart Layer exported: {export_path}")

    def _verify_selected_render(self) -> None:
        version = self.render_version.currentData()
        if isinstance(version, int):
            self.controller.verify_smart_layer_render(version)

    def _render_integrity_ready(self, report: object) -> None:
        valid = bool(getattr(report, "valid", False))
        version = getattr(report, "version", "—")
        checked = getattr(report, "checked_files", 0)
        issues = getattr(report, "issues", ())
        if valid:
            self.statusBar().showMessage(
                f"Render v{version:04d} verified · {checked} frame checksums valid"
            )
        else:
            detail = issues[0] if issues else "Unknown integrity failure"
            self.statusBar().showMessage(f"Render verification failed: {detail}")

    def _processing_started(self, name: str) -> None:
        self.processing_progress.setRange(0, 0)
        self.processing_progress.setVisible(True)
        self.cancel_button.setVisible(True)
        self.open_button.setEnabled(False)
        self.import_button.setEnabled(False)
        self.relink_button.setEnabled(False)
        self.generate_button.setEnabled(False)
        self.propagate_button.setEnabled(False)
        self.render_button.setEnabled(False)
        self.alpha_extraction_mode.setEnabled(False)
        self.bg_removal_preview_button.setEnabled(False)
        self.bg_removal_clip_button.setEnabled(False)
        self.benchmark_export_button.setEnabled(False)
        self.depth_pose_export_button.setEnabled(False)
        self.export_button.setEnabled(False)
        self.promote_production_button.setEnabled(False)
        self.verify_render_button.setEnabled(False)
        self.protect_render_button.setEnabled(False)
        self.compare_render_button.setEnabled(False)
        self.render_details_button.setEnabled(False)
        self.delete_render_button.setEnabled(False)
        self.retrack_pose_button.setEnabled(False)
        self.auto_fuse_pose_button.setEnabled(False)
        self.viewer.setEnabled(False)
        for spinbox in (self.range_start, self.range_end, self.master_frame):
            spinbox.setEnabled(False)
        self.apply_button.setEnabled(False)
        self.advanced_button.setEnabled(False)
        self._refresh_workflow_enabled()
        label = _PROCESSING_JOB_LABELS.get(name, name)
        self.statusBar().showMessage(f"Processing: {label}")

    def _processing_progress(
        self,
        name: str,
        current: int,
        total: int,
        message: str,
    ) -> None:
        del name
        self.processing_progress.setRange(0, max(1, total))
        self.processing_progress.setValue(current)
        self.statusBar().showMessage(message)

    def _processing_finished(self, name: str) -> None:
        if name == "depth_analysis" and (
            self.controller.one_click_in_progress
            or self.controller.last_one_click_status == ONE_CLICK_STATUS_GENERATING_HYPOTHESIS
            or self.controller.selection_extend_active
        ):
            return
        self._reset_processing_ui()
        if name == "interactive_hypothesis" and self.controller.last_one_click_status in {
            ONE_CLICK_STATUS_READY_FOR_REVIEW,
            ONE_CLICK_STATUS_FAILED,
            ONE_CLICK_STATUS_CANCELLED,
        }:
            return
        label = _PROCESSING_JOB_LABELS.get(name, name)
        self.statusBar().showMessage(f"Completed: {label}")

    def _processing_cancelled(self, name: str) -> None:
        self._reset_processing_ui()
        if name == "smart_layer_export":
            self.statusBar().showMessage("Export cancelled — no partial export path committed")
        else:
            label = _PROCESSING_JOB_LABELS.get(name, name)
            self.statusBar().showMessage(f"Cancelled: {label} — no partial results committed")

    def _processing_failed(self, name: str, message: str) -> None:
        self._reset_processing_ui()
        label = _PROCESSING_JOB_LABELS.get(name, name)
        self.statusBar().showMessage(f"Failed: {label}: {message}")

    def _reset_processing_ui(self) -> None:
        if self.controller.is_shutting_down:
            self._lock_closing_ui()
            return
        self.processing_progress.setVisible(False)
        self.cancel_button.setVisible(False)
        self.open_button.setEnabled(True)
        self.import_button.setEnabled(True)
        self.relink_button.setEnabled(True)
        self.alpha_extraction_mode.setEnabled(True)
        available, _message = self.controller.background_removal_provider_available()
        self.bg_removal_preview_button.setEnabled(available)
        self.bg_removal_clip_button.setEnabled(True)
        self.benchmark_export_button.setEnabled(True)
        self.depth_pose_export_button.setEnabled(True)
        shot = self.controller.active_shot
        if shot is not None and shot.smart_layers:
            self._refresh_production_ready_button(shot.smart_layers[0])
        self.verify_render_button.setEnabled(True)
        self.protect_render_button.setEnabled(True)
        self.render_details_button.setEnabled(True)
        self.retrack_pose_button.setEnabled(True)
        self.viewer.setEnabled(True)
        self.advanced_button.setEnabled(True)
        shot = self.controller.active_shot
        has_shot = shot is not None
        for spinbox in (self.range_start, self.range_end, self.master_frame):
            spinbox.setEnabled(has_shot)
        self.apply_button.setEnabled(has_shot)
        self._render_version_changed()
        self._refresh_background_removal_clip_controls()
        self._refresh_workflow_enabled()

    def _media_link_state_changed(self, state: str, message: str) -> None:
        linked = state == "linked"
        busy = self.cancel_button.isVisible()
        self.media_link_label.setText(message)
        self.media_link_label.setVisible(not linked)
        self.relink_button.setVisible(not linked)
        self.relink_button.setEnabled(not busy)
        self.timeline.setEnabled(linked and self.controller.active_shot is not None)
        self._refresh_workflow_enabled()
        if not linked:
            self.statusBar().showMessage(message)

    def _recovery_available(self, journal_path: str) -> None:
        self._pending_recovery_journal = journal_path
        self.recovery_action.setVisible(True)
        answer = QMessageBox.question(
            self,
            "Recovery Data Found",
            "NOVA Layer found an autosave journal from an interrupted session.\n\n"
            f"{journal_path}\n\nRestore the autosaved state? Selecting No discards it.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.Yes,
        )
        if answer == QMessageBox.StandardButton.Yes:
            resolved = self.controller.restore_recovery()
        else:
            resolved = self.controller.discard_recovery()
        if resolved:
            self._pending_recovery_journal = None
            self.recovery_action.setVisible(False)
        else:
            self.statusBar().showMessage(
                "Recovery could not be resolved — retry from File > Resolve Recovery Data…"
            )

    def _retry_recovery(self) -> None:
        pending = self._pending_recovery_journal
        current = self.controller.recovery_journal_path
        if pending is None:
            return
        if current is None or str(current) != pending:
            self._pending_recovery_journal = None
            self.recovery_action.setVisible(False)
            self.statusBar().showMessage("Recovery journal is no longer available")
            return
        self._recovery_available(pending)

    def _project_recovered(self, project: Project) -> None:
        self._pending_recovery_journal = None
        self.recovery_action.setVisible(False)
        self.viewer.clear_frame()
        self.depth_assist_panel.clear_region_stats()
        self.depth_assist_panel.clear_guidance_summary()
        self.setWindowTitle(f"{project.name} — NOVA Layer")
        self._apply_effective_color_settings()
        shot = self.controller.active_shot
        if shot is not None:
            self.set_shot(shot)
        self._study_last_points = tuple(
            (round(point.x, 6), round(point.y, 6), point.polarity) for point in self.viewer.points
        )
        self._study_last_bbox = self.viewer.bounding_region
        if shot is not None and shot.media.link_state != MediaLinkState.LINKED:
            self.statusBar().showMessage(
                "Project state synchronized — source media must be relinked"
            )
        else:
            self.statusBar().showMessage("Project state synchronized after recovery")

    def _project_migrated(self, steps: list[str]) -> None:
        self._apply_effective_color_settings()
        self.statusBar().showMessage(
            f"Project loaded through schema migration: {', '.join(steps)}. "
            "The original package remains unchanged until the next save."
        )

    def _has_artist_guidance(self) -> bool:
        skeleton = self.viewer.skeleton_guidance
        if (
            self.viewer.points
            or self.viewer.bounding_region is not None
            or skeleton.joints
            or skeleton.bones
        ):
            return True
        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            return False
        intent = shot.smart_layers[0].artist_intent
        return bool(
            intent.points or intent.bounding_region is not None or intent.skeleton_guidance.joints
        )

    def _accepted_layer_ready(self) -> bool:
        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            return False
        return shot.smart_layers[0].object_identity.maturity_state in {
            MaturityState.CONFIRMED,
            MaturityState.VALIDATED,
            MaturityState.PRODUCTION_READY,
        }

    def _render_output_ready(self) -> bool:
        if self.render_version.count() > 0:
            return True
        shot = self.controller.active_shot
        if shot is None or not shot.smart_layers:
            return False
        return bool(shot.smart_layers[0].renders)

    def _refresh_workflow_enabled(self) -> None:
        shot = self.controller.active_shot
        has_media = (
            shot is not None
            and shot.media.source_path is not None
            and shot.media.link_state == MediaLinkState.LINKED
        )
        busy = self.cancel_button.isVisible()
        for button in self.click_tool_buttons.values():
            button.setEnabled(has_media and not busy)
        self.clear_guidance_button.setEnabled(has_media and not busy)
        self.body_25_button.setEnabled(has_media and not busy)
        self.generate_button.setEnabled(has_media and not busy and self._has_artist_guidance())
        self.propagate_button.setEnabled(has_media and not busy and self._accepted_layer_ready())
        renderable = False
        if shot is not None and shot.smart_layers:
            renderable = shot.smart_layers[0].object_identity.maturity_state in {
                MaturityState.VALIDATED,
                MaturityState.PRODUCTION_READY,
            }
        self.render_button.setEnabled(has_media and not busy and renderable)
        self.export_button.setEnabled(has_media and not busy and self._render_output_ready())
        self.accept_button.setVisible(True)
        self.reject_button.setVisible(True)
        self.refine_button.setVisible(True)
        self.propagate_button.setVisible(True)
        self.render_button.setVisible(True)
        self.export_button.setVisible(True)

    def _show_review_controls(self, visible: bool) -> None:
        self.accept_button.setVisible(True)
        self.reject_button.setVisible(True)
        self.refine_button.setVisible(True)
        self.accept_button.setEnabled(visible)
        self.reject_button.setEnabled(visible)
        self.refine_button.setEnabled(visible)

    def _refine_hypothesis(self) -> None:
        self.viewer.set_mask_overlay(None)
        self._show_review_controls(False)
        self.statusBar().showMessage("Use Include / Exclude to refine, then Generate Hypothesis.")
        self._refresh_first_use_instruction()
        self._record_study_event(EVENT_REFINE_ROUND_STARTED)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        if not self._shutdown_controller_on_close:
            super().closeEvent(event)
            return
        # Cancel background processing and wait briefly. On timeout keep the
        # window open but inert so its half-shutdown services cannot be reused.
        if not self.controller.shutdown(timeout_ms=5_000):
            self._lock_closing_ui()
            self.statusBar().showMessage(
                "A background job is still cancelling — try closing again in a moment.",
                8_000,
            )
            event.ignore()
            return
        super().closeEvent(event)

    def _lock_closing_ui(self) -> None:
        central = self.centralWidget()
        if central is not None:
            central.setEnabled(False)
        self.menuBar().setEnabled(False)
        self.cancel_button.setEnabled(False)

    def close_for_project_switch(self) -> None:
        """Close this view without shutting down its shared controller."""
        self._shutdown_controller_on_close = False
        self.close()
        self.deleteLater()

    def _update_guidance_summary(
        self,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
        skeleton_guidance: SkeletonGuidance | None = None,
    ) -> None:
        positive = sum(point.polarity == "positive" for point in points)
        negative = sum(point.polarity == "negative" for point in points)
        region = "region set" if bounding_region else "no region"
        skeleton = skeleton_guidance or SkeletonGuidance()
        self.auto_fuse_pose_button.setEnabled(bool(skeleton.semantic_joint_map()))
        self.guidance_summary.setText(
            f"+{positive}  −{negative}  · {region} · "
            f"{len(skeleton.joints)} joints/{len(skeleton.bones)} bones"
        )
        self._refresh_first_use_instruction()
        self._refresh_workflow_enabled()
