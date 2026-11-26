from __future__ import annotations

from enum import StrEnum
from typing import Literal
from uuid import UUID

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QNativeGestureEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QResizeEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import QLabel

from nova_layer.app.depth_region import blend_depth_overlay
from nova_layer.domain.models import (
    BoundingRegion,
    GuidancePoint,
    SkeletonBone,
    SkeletonGuidance,
    SkeletonJoint,
)


class GuidanceMode(StrEnum):
    NAVIGATE = "navigate"
    POSITIVE = "positive"
    NEGATIVE = "negative"
    MOVE_POINT = "move_point"
    REMOVE_POINT = "remove_point"
    BOUNDING_REGION = "bounding_region"
    SKELETON = "skeleton"
    SKELETON_CORRECTION = "skeleton_correction"


class ClickTool(StrEnum):
    """Exclusive viewer click tool (Phase D3.11). Not persisted."""

    OBJECT_SELECT = "object_select"
    INCLUDE = "include"
    EXCLUDE = "exclude"
    REGION = "region"
    BONE = "bone"


class GuidanceViewer(QLabel):
    guidance_changed = Signal(object, object, object)
    skeleton_correction_changed = Signal(object)
    skeleton_joint_label_requested = Signal(object, object)
    pixel_hovered = Signal(int, int)
    pixel_hover_cleared = Signal()
    depth_seed_clicked = Signal(int, int)

    def __init__(self) -> None:
        super().__init__("Import a video to create the first Shot")
        self.setObjectName("mediaViewer")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(640, 360)
        self.setMouseTracking(True)
        self._frame: NDArray[np.uint8] | None = None
        self._false_color_frame: NDArray[np.uint8] | None = None
        self._false_color_legend: list[tuple[str, tuple[int, int, int]]] = []
        self._show_false_color_legend = False
        self._performance_hud_enabled = False
        self._performance_hud_lines: tuple[object, ...] = ()
        self._performance_hud_opacity = 0.85
        self._performance_hud_signature: str | None = None
        self._image: QImage | None = None
        # View transform: 1.0 = fit to the widget; pan is in widget pixels.
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._pan_anchor: QPointF | None = None
        self.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self._mask_overlay: QImage | None = None
        self._depth_grayscale: NDArray[np.uint8] | None = None
        self._depth_overlay_enabled = False
        self._depth_overlay_opacity = 0.55
        self._depth_region_overlay: QImage | None = None
        self._depth_pick_mode = False
        self._object_select_marker: tuple[int, int, int | None] | None = None
        self._marker_pulse_scale = 1.0
        self._marker_pulse_alpha = 0
        self._marker_pulse_ms = 0
        self._marker_pulse_timer = QTimer(self)
        self._marker_pulse_timer.setInterval(16)
        self._marker_pulse_timer.timeout.connect(self._tick_marker_pulse)
        self._first_use_instruction: tuple[str, str] | None = None
        self._interaction_hud: tuple[str, str] | None = None
        self._overlay_caption: str | None = None
        self._last_click_shift = False
        self._suppress_false_color_for_depth = False
        self._display_rect = QRect()
        self._mode = GuidanceMode.NAVIGATE
        self._points: list[GuidancePoint] = []
        self._bounding_region: BoundingRegion | None = None
        self._skeleton_guidance = SkeletonGuidance()
        self._tracked_skeleton: SkeletonGuidance | None = None
        self._correction_skeleton: SkeletonGuidance | None = None
        self._detected_skeleton: SkeletonGuidance | None = None
        self._fused_skeleton: SkeletonGuidance | None = None
        self._fusion_joint_depths: dict[str, float] = {}
        self._fusion_depth_confidences: dict[str, float] = {}
        self._drag_joint_id: UUID | None = None
        self._drag_point_index: int | None = None
        self._drag_start: QPoint | None = None
        self._stroke_polarity: Literal["positive", "negative"] | None = None
        self._stroke_origin: tuple[float, float] | None = None
        self._stroke_last: tuple[float, float] | None = None
        self._stroke_end: tuple[float, float] | None = None
        self._stroke_points = 0
        self._last_hover_pixel: tuple[int, int] | None = None

    @property
    def points(self) -> list[GuidancePoint]:
        return list(self._points)

    @property
    def bounding_region(self) -> BoundingRegion | None:
        return self._bounding_region

    @property
    def skeleton_guidance(self) -> SkeletonGuidance:
        return self._skeleton_guidance.model_copy(deep=True)

    def set_mode(self, mode: GuidanceMode) -> None:
        # A toolbar switch can arrive before mouse release. Persist the sampled
        # points so they cannot linger in the viewer as unsaved guidance.
        if self._stroke_polarity is not None:
            self._finish_guidance_stroke()
        self._mode = mode
        cursor = (
            Qt.CursorShape.CrossCursor
            if mode != GuidanceMode.NAVIGATE
            else Qt.CursorShape.ArrowCursor
        )
        self.setCursor(cursor)

    def set_guidance(
        self,
        points: list[GuidancePoint],
        bounding_region: BoundingRegion | None,
        skeleton_guidance: SkeletonGuidance | None = None,
    ) -> None:
        self._points = list(points)
        self._bounding_region = bounding_region
        self._skeleton_guidance = (skeleton_guidance or SkeletonGuidance()).model_copy(deep=True)
        self._emit_guidance()
        self.update()

    def apply_skeleton_preset(self, skeleton: SkeletonGuidance) -> None:
        self._skeleton_guidance = skeleton.model_copy(deep=True)
        self._emit_guidance()
        self.update()

    def clear_guidance(self) -> None:
        self._clear_guidance_stroke()
        self._points.clear()
        self._bounding_region = None
        self._skeleton_guidance = SkeletonGuidance()
        self._emit_guidance()
        self.update()

    def remove_bounding_region(self) -> None:
        if self._bounding_region is None:
            return
        self._bounding_region = None
        self._emit_guidance()
        self.update()

    def remove_nearest_point(self, x: float, y: float, *, radius: float = 0.04) -> bool:
        if not self._points:
            return False
        nearest_index = min(
            range(len(self._points)),
            key=lambda index: (self._points[index].x - x) ** 2 + (self._points[index].y - y) ** 2,
        )
        point = self._points[nearest_index]
        if (point.x - x) ** 2 + (point.y - y) ** 2 > radius**2:
            return False
        del self._points[nearest_index]
        self._emit_guidance()
        self.update()
        return True

    def set_frame(self, frame: NDArray[np.uint8]) -> None:
        """Store the original PREVIEW buffer; display may use false-color overlay."""
        self._frame = np.ascontiguousarray(frame)
        self._rebuild_display_image()
        self._update_display_rect()
        self.update()

    def clear_frame(self) -> None:
        """Drop pixels and every overlay tied to the previous media frame."""
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._pan_anchor = None
        self._clear_guidance_stroke()
        self._frame = None
        self._false_color_frame = None
        self._false_color_legend = []
        self._show_false_color_legend = False
        self._depth_grayscale = None
        self._depth_overlay_enabled = False
        self._suppress_false_color_for_depth = False
        self._mask_overlay = None
        self._depth_region_overlay = None
        self._object_select_marker = None
        self._tracked_skeleton = None
        self._correction_skeleton = None
        self._detected_skeleton = None
        self._fused_skeleton = None
        self._fusion_joint_depths = {}
        self._fusion_depth_confidences = {}
        self._overlay_caption = None
        self._image = None
        self._display_rect = QRect()
        self.update()

    @property
    def original_frame(self) -> NDArray[np.uint8] | None:
        """Untouched preview buffer (never holds false-color pixels)."""
        if self._frame is None:
            return None
        return np.ascontiguousarray(self._frame)

    def set_false_color_frame(
        self,
        frame: NDArray[np.uint8] | None,
        *,
        legend: list[tuple[str, tuple[int, int, int]]] | None = None,
        show_legend: bool = False,
    ) -> None:
        """Set viewer-only false-color display buffer (does not replace ``_frame``)."""
        if frame is None:
            self._false_color_frame = None
        else:
            self._false_color_frame = np.ascontiguousarray(frame)
        self._false_color_legend = list(legend or [])
        self._show_false_color_legend = bool(show_legend) and bool(self._false_color_legend)
        self._rebuild_display_image()
        self._update_display_rect()
        self.update()

    def clear_false_color(self) -> None:
        self.set_false_color_frame(None, legend=None, show_legend=False)

    def set_depth_overlay(
        self,
        grayscale: NDArray[np.uint8] | None,
        *,
        enabled: bool = True,
        opacity: float = 0.55,
    ) -> None:
        """Set Depth Overlay grayscale (HxW uint8). Does not mutate ``_frame``.

        Conflict policy: while Depth Overlay is enabled, False Color display buffer
        is suppressed (settings/mode elsewhere unchanged).
        """
        if grayscale is None:
            self._depth_grayscale = None
        else:
            arr = np.asarray(grayscale)
            if arr.ndim != 2:
                raise ValueError(f"depth grayscale must be HxW, got {arr.shape}")
            self._depth_grayscale = np.ascontiguousarray(arr, dtype=np.uint8)
        self._depth_overlay_enabled = bool(enabled) and self._depth_grayscale is not None
        self._depth_overlay_opacity = max(0.0, min(1.0, float(opacity)))
        self._suppress_false_color_for_depth = self._depth_overlay_enabled
        self._rebuild_display_image()
        self._update_display_rect()
        self.update()

    def set_depth_overlay_enabled(self, enabled: bool) -> None:
        self._depth_overlay_enabled = bool(enabled) and self._depth_grayscale is not None
        self._suppress_false_color_for_depth = self._depth_overlay_enabled
        self._rebuild_display_image()
        self.update()

    def set_depth_overlay_opacity(self, opacity: float) -> None:
        self._depth_overlay_opacity = max(0.0, min(1.0, float(opacity)))
        if self._depth_overlay_enabled:
            self._rebuild_display_image()
            self.update()

    def clear_depth_overlay(self) -> None:
        self._depth_grayscale = None
        self._depth_overlay_enabled = False
        self._suppress_false_color_for_depth = False
        self._rebuild_display_image()
        self.update()

    def set_depth_region_mask(self, mask: NDArray[np.bool_] | None) -> None:
        """Highlight a Depth Region candidate (amber) above the depth grayscale."""
        if mask is None:
            self._depth_region_overlay = None
            if self._mask_overlay is None:
                self._overlay_caption = None
            self.update()
            return
        alpha = np.asarray(mask, dtype=bool)
        height, width = alpha.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[:, :, 0] = 255
        rgba[:, :, 1] = 176
        rgba[:, :, 2] = 48
        rgba[:, :, 3] = (alpha.astype(np.uint8) * 72)
        rgba = np.ascontiguousarray(rgba)
        self._depth_region_overlay = QImage(
            rgba.data,
            width,
            height,
            width * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()
        if self._mask_overlay is None:
            self._overlay_caption = "Depth guide"
        self.update()

    def clear_depth_region_mask(self) -> None:
        self.set_depth_region_mask(None)

    def set_depth_pick_mode(
        self,
        enabled: bool,
        *,
        cursor: Qt.CursorShape | None = None,
    ) -> None:
        """When True, clicks emit ``depth_seed_clicked`` and skip guidance edits."""
        self._depth_pick_mode = bool(enabled)
        if self._depth_pick_mode:
            self.setCursor(cursor or Qt.CursorShape.CrossCursor)
        else:
            self.set_mode(self._mode)

    @property
    def depth_pick_mode(self) -> bool:
        return self._depth_pick_mode

    def set_first_use_instruction(self, title: str | None, subtitle: str | None = None) -> None:
        if not title:
            self._first_use_instruction = None
        else:
            self._first_use_instruction = (str(title), str(subtitle or ""))
        self.update()

    @property
    def first_use_instruction_visible(self) -> bool:
        return self._first_use_instruction is not None

    def set_interaction_hud(self, title: str | None, subtitle: str | None = None) -> None:
        if not title:
            self._interaction_hud = None
        else:
            self._interaction_hud = (str(title), str(subtitle or ""))
        self.update()

    def clear_interaction_hud(self) -> None:
        self.set_interaction_hud(None)

    @property
    def interaction_hud(self) -> tuple[str, str] | None:
        return self._interaction_hud

    @property
    def overlay_caption(self) -> str | None:
        return self._overlay_caption

    @property
    def last_click_shift(self) -> bool:
        return self._last_click_shift

    def set_object_select_marker(
        self,
        x: int,
        y: int,
        *,
        frame_number: int | None = None,
    ) -> None:
        """Overlay-only Object Select target. Does not mutate ``_frame``."""
        self._object_select_marker = (int(x), int(y), frame_number)
        self._start_marker_pulse()
        self.update()

    def clear_object_select_marker(self) -> None:
        self._stop_marker_pulse()
        if self._object_select_marker is None:
            return
        self._object_select_marker = None
        self.update()

    @property
    def object_select_marker(self) -> tuple[int, int] | None:
        if self._object_select_marker is None:
            return None
        return self._object_select_marker[0], self._object_select_marker[1]

    @property
    def object_select_marker_frame(self) -> int | None:
        if self._object_select_marker is None:
            return None
        return self._object_select_marker[2]

    @property
    def object_select_marker_pulse_active(self) -> bool:
        return self._marker_pulse_timer.isActive()

    def _start_marker_pulse(self) -> None:
        self._marker_pulse_ms = 0
        self._marker_pulse_scale = 1.0
        self._marker_pulse_alpha = 200
        self._marker_pulse_timer.start()

    def _stop_marker_pulse(self) -> None:
        self._marker_pulse_timer.stop()
        self._marker_pulse_scale = 1.0
        self._marker_pulse_alpha = 0
        self._marker_pulse_ms = 0

    def _tick_marker_pulse(self) -> None:
        duration_ms = 400
        self._marker_pulse_ms += self._marker_pulse_timer.interval()
        t = min(1.0, self._marker_pulse_ms / float(duration_ms))
        self._marker_pulse_scale = 1.0 + 0.85 * t
        self._marker_pulse_alpha = int(round(200 * (1.0 - t)))
        if t >= 1.0:
            self._stop_marker_pulse()
        self.update()

    def set_performance_hud(
        self,
        *,
        enabled: bool,
        lines: tuple[object, ...] | list[object] | None = None,
        opacity: float = 0.85,
        signature: str | None = None,
    ) -> None:
        """Show/hide read-only Performance HUD overlay (does not touch frame buffers)."""
        opacity = max(0.0, min(1.0, float(opacity)))
        new_lines = tuple(lines or ())
        if (
            bool(enabled) == self._performance_hud_enabled
            and new_lines == self._performance_hud_lines
            and abs(opacity - self._performance_hud_opacity) < 1e-6
            and signature == self._performance_hud_signature
        ):
            return
        self._performance_hud_enabled = bool(enabled)
        self._performance_hud_lines = new_lines
        self._performance_hud_opacity = opacity
        self._performance_hud_signature = signature
        self.update()

    def clear_performance_hud(self) -> None:
        self.set_performance_hud(enabled=False, lines=(), signature=None)

    def _rebuild_display_image(self) -> None:
        # Conflict: Depth Overlay wins over False Color display buffer.
        use_false = (
            self._false_color_frame is not None and not self._suppress_false_color_for_depth
        )
        base = self._false_color_frame if use_false else self._frame
        if base is None:
            self._image = None
            return
        display = base
        if (
            self._depth_overlay_enabled
            and self._depth_grayscale is not None
            and self._frame is not None
            and self._depth_grayscale.shape == self._frame.shape[:2]
        ):
            display = blend_depth_overlay(
                self._frame,
                self._depth_grayscale,
                opacity=self._depth_overlay_opacity,
            )
        height, width, channels = display.shape
        self._image = QImage(
            display.data,
            width,
            height,
            channels * width,
            QImage.Format.Format_RGB888,
        ).copy()

    def widget_to_image_coordinates(
        self,
        position: QPointF,
    ) -> tuple[int, int] | None:
        """Map widget position to 0-based image pixels, or None if outside.

        Uses KeepAspectRatio fit (letterboxing). Does not clamp — outside the
        displayed image area returns ``None``.
        """
        self._update_display_rect()
        if self._image is None or self._display_rect.isEmpty():
            return None
        left = self._display_rect.left()
        top = self._display_rect.top()
        display_w = self._display_rect.width()
        display_h = self._display_rect.height()
        if display_w <= 0 or display_h <= 0:
            return None
        fx = (position.x() - left) / float(display_w)
        fy = (position.y() - top) / float(display_h)
        if fx < 0.0 or fy < 0.0 or fx >= 1.0 or fy >= 1.0:
            return None
        image_w = self._image.width()
        image_h = self._image.height()
        ix = int(fx * image_w)
        iy = int(fy * image_h)
        if ix < 0 or iy < 0 or ix >= image_w or iy >= image_h:
            return None
        return ix, iy

    def _update_display_rect(self) -> None:
        """Recompute the display rect: letterboxed fit, scaled by zoom and moved by pan.

        Every widget↔image mapping goes through this rect, so guidance clicks, hover
        and overlays stay correct at any zoom.
        """
        if self._image is None or self.width() <= 0 or self.height() <= 0:
            self._display_rect = QRect()
            return
        image_size = self._image.size()
        image_size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        width = max(1, round(image_size.width() * self._zoom))
        height = max(1, round(image_size.height() * self._zoom))
        x = round((self.width() - width) / 2 + self._pan.x())
        y = round((self.height() - height) / 2 + self._pan.y())
        self._display_rect = QRect(x, y, width, height)

    # -- zoom and pan -------------------------------------------------------------------
    MIN_ZOOM = 1.0
    MAX_ZOOM = 64.0

    @property
    def zoom(self) -> float:
        return self._zoom

    def _fit_scale(self) -> float:
        if self._image is None or self._image.width() <= 0:
            return 1.0
        size = self._image.size()
        size.scale(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        return size.width() / float(self._image.width())

    def zoom_to_fit(self) -> None:
        self._zoom = 1.0
        self._pan = QPointF(0.0, 0.0)
        self._update_display_rect()
        self.update()

    def zoom_to_actual_pixels(self, anchor: QPointF | None = None) -> None:
        """One image pixel per screen pixel (or more, if the fit is already larger)."""
        fit = self._fit_scale()
        target = max(self.MIN_ZOOM, 1.0 / fit) if fit > 0 else 1.0
        self.zoom_at(target / self._zoom, anchor)

    def zoom_at(self, factor: float, anchor: QPointF | None = None) -> None:
        """Multiply zoom by ``factor`` keeping the image point under ``anchor`` fixed."""
        if self._image is None or factor <= 0:
            return
        new_zoom = min(self.MAX_ZOOM, max(self.MIN_ZOOM, self._zoom * factor))
        if new_zoom == self._zoom:
            return
        self._update_display_rect()
        point = anchor if anchor is not None else QPointF(self.width() / 2, self.height() / 2)
        rect = self._display_rect
        fx = (point.x() - rect.left()) / max(1, rect.width())
        fy = (point.y() - rect.top()) / max(1, rect.height())
        self._zoom = new_zoom
        if new_zoom == self.MIN_ZOOM:
            self._pan = QPointF(0.0, 0.0)
        else:
            self._pan = QPointF(0.0, 0.0)
            self._update_display_rect()
            fresh = self._display_rect
            self._pan = QPointF(
                point.x() - (fresh.left() + fx * fresh.width()),
                point.y() - (fresh.top() + fy * fresh.height()),
            )
        self._update_display_rect()
        self.update()

    def pan_by(self, dx: float, dy: float) -> None:
        if self._zoom <= self.MIN_ZOOM:
            return
        self._pan = QPointF(self._pan.x() + dx, self._pan.y() + dy)
        self._update_display_rect()
        self.update()

    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._image is None:
            return super().wheelEvent(event)
        pixel = event.pixelDelta()
        ctrl = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if not pixel.isNull() and not ctrl:
            # Trackpad two-finger scroll pans; pinch (native gesture) zooms.
            self.pan_by(pixel.x(), pixel.y())
        else:
            steps = event.angleDelta().y() / 120.0
            if steps:
                self.zoom_at(1.25 ** steps, event.position())
        event.accept()

    def event(self, event: QEvent) -> bool:
        if isinstance(event, QNativeGestureEvent) and (
            event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
        ):
            self.zoom_at(1.0 + event.value(), event.position())
            return True
        return super().event(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_F and not event.modifiers():
            self.zoom_to_fit()
        elif event.key() == Qt.Key.Key_1 and not event.modifiers():
            self.zoom_to_actual_pixels()
        else:
            super().keyPressEvent(event)
            return
        event.accept()

    def set_mask_overlay(self, mask: NDArray[np.uint8] | None) -> None:
        if mask is None:
            self._mask_overlay = None
            self._overlay_caption = (
                "Depth guide" if self._depth_region_overlay is not None else None
            )
            self.update()
            return
        alpha = np.asarray(mask, dtype=np.uint8)
        height, width = alpha.shape
        rgba = np.zeros((height, width, 4), dtype=np.uint8)
        rgba[:, :, 0] = 104
        rgba[:, :, 1] = 134
        rgba[:, :, 2] = 255
        rgba[:, :, 3] = (alpha.astype(np.float32) * 0.42).astype(np.uint8)
        rgba = np.ascontiguousarray(rgba)
        self._mask_overlay = QImage(
            rgba.data,
            width,
            height,
            width * 4,
            QImage.Format.Format_RGBA8888,
        ).copy()
        self._overlay_caption = "Object proposal"
        self.update()

    def set_tracked_skeleton(self, skeleton: SkeletonGuidance | None) -> None:
        self._tracked_skeleton = skeleton.model_copy(deep=True) if skeleton is not None else None
        self.update()

    def begin_skeleton_correction(self, skeleton: SkeletonGuidance) -> None:
        self._correction_skeleton = skeleton.model_copy(deep=True)
        self.set_mode(GuidanceMode.SKELETON_CORRECTION)
        self.update()

    def end_skeleton_correction(self) -> None:
        self._correction_skeleton = None
        self._drag_joint_id = None
        self.set_mode(GuidanceMode.NAVIGATE)
        self.update()

    def set_fusion_preview(
        self,
        detected: SkeletonGuidance | None,
        fused: SkeletonGuidance | None,
        *,
        joint_depths: dict[str, float] | None = None,
        depth_confidences: dict[str, float] | None = None,
    ) -> None:
        self._detected_skeleton = detected.model_copy(deep=True) if detected else None
        self._fused_skeleton = fused.model_copy(deep=True) if fused else None
        self._fusion_joint_depths = dict(joint_depths or {}) if detected else {}
        self._fusion_depth_confidences = dict(depth_confidences or {}) if detected else {}
        self.update()

    @property
    def correction_skeleton(self) -> SkeletonGuidance | None:
        if self._correction_skeleton is None:
            return None
        return self._correction_skeleton.model_copy(deep=True)

    def paintEvent(self, event: QPaintEvent) -> None:
        super().paintEvent(event)
        painter = QPainter(self)
        if self._image is not None:
            self._update_display_rect()
            self._draw_scaled(painter, self._image)
            if self._depth_region_overlay is not None:
                self._draw_scaled(painter, self._depth_region_overlay)
            self._paint_object_select_marker(painter)
            if (
                self._show_false_color_legend
                and self._false_color_legend
                and not self._suppress_false_color_for_depth
            ):
                self._paint_false_color_legend(painter)
            self._paint_guidance(painter)
            if self._mask_overlay is not None:
                self._draw_scaled(painter, self._mask_overlay)
            self._paint_overlay_caption(painter)
            self._paint_zoom_badge(painter)
            if self._interaction_hud is not None:
                self._paint_interaction_hud(painter)
            elif self._first_use_instruction is not None:
                self._paint_first_use_instruction(painter)
        if self._performance_hud_enabled and self._performance_hud_lines:
            self._paint_performance_hud(painter)

    def _draw_scaled(self, painter: QPainter, image: QImage) -> None:
        """Draw ``image`` into the display rect, sampling only the visible part.

        Below ~2 screen pixels per image pixel the image is smoothed; above that each
        image pixel is drawn as a sharp block so single hair strands can be inspected.
        """
        rect = self._display_rect
        if rect.isEmpty() or image.isNull():
            return
        visible = rect.intersected(self.rect())
        if visible.isEmpty():
            return
        sx = image.width() / float(rect.width())
        sy = image.height() / float(rect.height())
        source = QRectF(
            (visible.left() - rect.left()) * sx, (visible.top() - rect.top()) * sy,
            visible.width() * sx, visible.height() * sy,
        )
        smooth = rect.width() < 2 * image.width()
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
        painter.drawImage(QRectF(visible), image, source)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, False)

    def _paint_zoom_badge(self, painter: QPainter) -> None:
        if self._zoom <= self.MIN_ZOOM or self._image is None:
            return
        percent = self._display_rect.width() / max(1, self._image.width()) * 100.0
        text = f"{percent:.0f}%  ·  F fit  ·  1 = 100%"
        metrics = painter.fontMetrics()
        width = metrics.horizontalAdvance(text) + 16
        height = metrics.height() + 8
        x = self.width() - width - 10
        y = self.height() - height - 10
        painter.fillRect(QRect(x, y, width, height), QColor(17, 19, 24, 190))
        painter.setPen(QColor("#e8ecf4"))
        painter.drawText(x + 8, y + 4 + metrics.ascent(), text)

    def _paint_false_color_legend(self, painter: QPainter) -> None:
        """Legend at top-right so Performance HUD can occupy top-left."""
        if self._display_rect.isEmpty():
            return
        width = 168
        row_h = 16
        height = 8 + len(self._false_color_legend) * row_h
        x = self._display_rect.right() - width - 4
        y = self._display_rect.top() + 8
        painter.setPen(QPen(QColor("#111318"), 1))
        bg = QColor(17, 19, 24, 180)
        painter.fillRect(QRect(x - 4, y - 4, width, height), bg)
        for label, color in self._false_color_legend:
            painter.fillRect(x, y + 2, 10, 10, QColor(*color))
            painter.setPen(QColor("#e8ecf4"))
            painter.drawText(x + 16, y + 10, label)
            y += row_h

    def _from_image_pixel(self, x: int, y: int) -> QPoint:
        if self._image is None or self._display_rect.isEmpty():
            return QPoint()
        width = max(1, self._image.width())
        height = max(1, self._image.height())
        px = self._display_rect.left() + ((x + 0.5) / width) * self._display_rect.width()
        py = self._display_rect.top() + ((y + 0.5) / height) * self._display_rect.height()
        return QPoint(int(round(px)), int(round(py)))

    def _paint_object_select_marker(self, painter: QPainter) -> None:
        if self._object_select_marker is None or self._display_rect.isEmpty():
            return
        x, y, _frame = self._object_select_marker
        pos = self._from_image_pixel(x, y)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self._marker_pulse_alpha > 0:
            painter.setPen(QPen(QColor(255, 226, 154, self._marker_pulse_alpha), 2))
            radius = 9.0 * self._marker_pulse_scale
            painter.drawEllipse(pos, radius, radius)
        painter.setPen(QPen(QColor("#111318"), 4))
        painter.drawEllipse(pos, 6, 6)
        painter.setPen(QPen(QColor("#ffe29a"), 2))
        painter.drawEllipse(pos, 6, 6)
        painter.drawLine(pos.x() - 10, pos.y(), pos.x() - 3, pos.y())
        painter.drawLine(pos.x() + 3, pos.y(), pos.x() + 10, pos.y())
        painter.drawLine(pos.x(), pos.y() - 10, pos.x(), pos.y() - 3)
        painter.drawLine(pos.x(), pos.y() + 3, pos.x(), pos.y() + 10)

    def _paint_overlay_caption(self, painter: QPainter) -> None:
        if not self._overlay_caption or self._display_rect.isEmpty():
            return
        metrics = painter.fontMetrics()
        text = self._overlay_caption
        pad_x = 8
        pad_y = 4
        width = metrics.horizontalAdvance(text) + pad_x * 2
        height = metrics.height() + pad_y * 2
        x = self._display_rect.left() + 10
        y = self._display_rect.top() + 10
        painter.fillRect(QRect(x, y, width, height), QColor(17, 19, 24, 176))
        if text == "Depth guide":
            painter.setPen(QColor("#ffe29a"))
        else:
            painter.setPen(QColor("#b8c7ff"))
        painter.drawText(x + pad_x, y + pad_y + metrics.ascent(), text)

    def _paint_interaction_hud(self, painter: QPainter) -> None:
        if self._interaction_hud is None or self._display_rect.isEmpty():
            return
        title, subtitle = self._interaction_hud
        margin = 16
        pad = 8
        width = min(360, max(200, self._display_rect.width() // 2))
        metrics = painter.fontMetrics()
        title_h = metrics.height()
        body_h = metrics.height() if subtitle else 0
        height = pad * 2 + title_h + (4 + body_h if subtitle else 0)
        x = self._display_rect.left() + 12
        y = self._display_rect.bottom() - height - margin
        painter.fillRect(QRect(x, y, width, height), QColor(17, 19, 24, 176))
        painter.setPen(QColor("#f2f4f8"))
        painter.drawText(x + pad, y + pad + metrics.ascent(), title)
        if subtitle:
            painter.setPen(QColor("#c5ccd8"))
            painter.drawText(x + pad, y + pad + title_h + 4 + metrics.ascent(), subtitle)

    def _paint_first_use_instruction(self, painter: QPainter) -> None:
        if self._first_use_instruction is None or self._display_rect.isEmpty():
            return
        title, subtitle = self._first_use_instruction
        margin = 16
        pad = 10
        width = min(420, max(240, self._display_rect.width() - 2 * margin))
        metrics = painter.fontMetrics()
        title_h = metrics.height() + 4
        body_h = metrics.height()
        height = pad * 2 + title_h + (body_h if subtitle else 0)
        x = self._display_rect.left() + (self._display_rect.width() - width) // 2
        y = self._display_rect.bottom() - height - margin
        painter.fillRect(QRect(x, y, width, height), QColor(17, 19, 24, 188))
        painter.setPen(QColor("#f2f4f8"))
        painter.drawText(x + pad, y + pad + metrics.ascent(), title)
        if subtitle:
            painter.setPen(QColor("#c5ccd8"))
            painter.drawText(x + pad, y + pad + title_h + metrics.ascent(), subtitle)

    def _paint_performance_hud(self, painter: QPainter) -> None:
        """Compact/expanded diagnostics panel at top-left of the viewer."""
        from nova_layer.ui.performance_hud import HudLine

        lines: list[HudLine] = []
        for item in self._performance_hud_lines:
            if isinstance(item, HudLine):
                lines.append(item)
            else:
                lines.append(HudLine(str(item)))
        if not lines:
            return

        margin = 8
        row_h = 14
        pad = 6
        max_width = max(160, min(self.width() - 2 * margin, 320))
        text_width = max_width - 2 * pad
        metrics = painter.fontMetrics()
        elided = [
            metrics.elidedText(line.text, Qt.TextElideMode.ElideRight, text_width)
            for line in lines
        ]
        box_h = pad * 2 + len(elided) * row_h
        box_w = max_width
        # Prefer image top-left; fall back to widget origin when no frame yet.
        if not self._display_rect.isEmpty():
            x = self._display_rect.left() + margin
            y = self._display_rect.top() + margin
        else:
            x = margin
            y = margin
        alpha = int(round(255 * self._performance_hud_opacity))
        painter.fillRect(QRect(x, y, box_w, box_h), QColor(17, 19, 24, alpha))
        ty = y + pad + row_h - 3
        for index, line in enumerate(lines):
            color = QColor("#ffb347") if line.warn else QColor("#e8ecf4")
            painter.setPen(color)
            painter.drawText(x + pad, ty, elided[index])
            ty += row_h

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self._update_display_rect()

    def _paint_guidance(self, painter: QPainter) -> None:
        if self._tracked_skeleton is not None:
            self._paint_skeleton(
                painter,
                self._tracked_skeleton,
                bone_color=QColor("#49d7ff"),
                joint_color=QColor("#a5efff"),
            )
        if self._correction_skeleton is not None:
            self._paint_skeleton(
                painter,
                self._correction_skeleton,
                bone_color=QColor("#ff4fd8"),
                joint_color=QColor("#ffb3ee"),
            )
        if self._detected_skeleton is not None:
            self._paint_skeleton(
                painter,
                self._detected_skeleton,
                bone_color=QColor("#ff9f43"),
                joint_color=QColor("#ffd09a"),
                joint_depths=self._fusion_joint_depths,
                depth_confidences=self._fusion_depth_confidences,
            )
        if self._fused_skeleton is not None:
            self._paint_skeleton(
                painter,
                self._fused_skeleton,
                bone_color=QColor("#67e480"),
                joint_color=QColor("#b8f7c3"),
            )
        self._paint_skeleton(
            painter,
            self._skeleton_guidance,
            bone_color=QColor("#f5c451"),
            joint_color=QColor("#ffe29a"),
        )

        for index, point in enumerate(self._points):
            position = self._from_normalized(point.x, point.y)
            color = QColor("#58d68d") if point.polarity == "positive" else QColor("#ff6376")
            painter.setPen(QPen(QColor("#111318"), 5))
            painter.drawEllipse(position, 7, 7)
            painter.setPen(QPen(color, 4))
            painter.drawEllipse(position, 7, 7)
            painter.drawLine(position.x() - 4, position.y(), position.x() + 4, position.y())
            if point.polarity == "positive":
                painter.drawLine(position.x(), position.y() - 4, position.x(), position.y() + 4)
            if self._drag_point_index == index:
                painter.setPen(QPen(QColor("#ffffff"), 2))
                painter.drawEllipse(position, 10, 10)

        if self._bounding_region is not None:
            box = self._bounding_region
            top_left = self._from_normalized(box.x, box.y)
            bottom_right = self._from_normalized(box.x + box.width, box.y + box.height)
            painter.setPen(QPen(QColor("#8ea8ff"), 2, Qt.PenStyle.DashLine))
            painter.drawRect(QRect(top_left, bottom_right).normalized())

    def _paint_skeleton(
        self,
        painter: QPainter,
        skeleton: SkeletonGuidance,
        *,
        bone_color: QColor,
        joint_color: QColor,
        joint_depths: dict[str, float] | None = None,
        depth_confidences: dict[str, float] | None = None,
    ) -> None:
        joints = {joint.id: joint for joint in skeleton.joints}
        painter.setPen(QPen(bone_color, 5, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        for bone in skeleton.bones:
            start = joints[bone.start_joint_id]
            end = joints[bone.end_joint_id]
            painter.drawLine(
                self._from_normalized(start.x, start.y),
                self._from_normalized(end.x, end.y),
            )
        for joint in skeleton.joints:
            position = self._from_normalized(joint.x, joint.y)
            painter.setPen(QPen(QColor("#111318"), 6))
            painter.drawEllipse(position, 6, 6)
            painter.setPen(QPen(joint_color, 3))
            painter.drawEllipse(position, 6, 6)
            if joint.label:
                painter.drawText(position + QPoint(9, -7), joint.label)
                depth = (joint_depths or {}).get(joint.label)
                confidence = (depth_confidences or {}).get(joint.label)
                if depth is not None or confidence is not None:
                    parts = []
                    if depth is not None:
                        parts.append(f"z {depth:.3f}")
                    if confidence is not None:
                        parts.append(f"dc {confidence:.2f}")
                    painter.drawText(position + QPoint(9, 9), " · ".join(parts))

    def _is_pan_press(self, event: QMouseEvent) -> bool:
        return event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton
            and bool(event.modifiers() & Qt.KeyboardModifier.AltModifier)
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._image is not None and self._is_pan_press(event):
            self._pan_anchor = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self._depth_pick_mode and event.button() == Qt.MouseButton.LeftButton:
            coords = self.widget_to_image_coordinates(event.position())
            self._last_click_shift = bool(
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            )
            if coords is not None:
                self.depth_seed_clicked.emit(coords[0], coords[1])
            return
        normalized = self._to_normalized(event.position().toPoint())
        if normalized is None:
            return
        x, y = normalized
        if event.button() == Qt.MouseButton.RightButton:
            if self._mode in (
                GuidanceMode.POSITIVE,
                GuidanceMode.NEGATIVE,
                GuidanceMode.MOVE_POINT,
                GuidanceMode.REMOVE_POINT,
            ):
                self.remove_nearest_point(x, y)
            elif self._mode == GuidanceMode.BOUNDING_REGION:
                self.remove_bounding_region()
            return
        if event.button() != Qt.MouseButton.LeftButton:
            return
        if self._mode == GuidanceMode.REMOVE_POINT:
            self.remove_nearest_point(x, y)
            return
        if self._mode == GuidanceMode.MOVE_POINT:
            nearest_index = self._nearest_point_index(x, y)
            if nearest_index is not None:
                self._drag_point_index = nearest_index
            return
        if self._mode in (GuidanceMode.POSITIVE, GuidanceMode.NEGATIVE):
            self._clear_guidance_stroke()
            nearest_index = self._nearest_point_index(x, y)
            if nearest_index is not None:
                self._drag_point_index = nearest_index
                return
            polarity: Literal["positive", "negative"] = (
                "positive" if self._mode == GuidanceMode.POSITIVE else "negative"
            )
            self._points.append(GuidancePoint(x=x, y=y, polarity=polarity))
            self._stroke_polarity = polarity
            self._stroke_origin = (x, y)
            self._stroke_last = (x, y)
            self._stroke_end = (x, y)
            self._stroke_points = 1
            self._emit_guidance()
            self.update()
        elif self._mode == GuidanceMode.SKELETON_CORRECTION:
            if self._correction_skeleton is None:
                return
            nearest = min(
                self._correction_skeleton.joints,
                key=lambda joint: (joint.x - x) ** 2 + (joint.y - y) ** 2,
                default=None,
            )
            if nearest is not None and (nearest.x - x) ** 2 + (nearest.y - y) ** 2 <= 0.035**2:
                self._drag_joint_id = nearest.id
        elif self._mode in (GuidanceMode.BOUNDING_REGION, GuidanceMode.SKELETON):
            self._drag_start = event.position().toPoint()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pan_anchor is not None:
            delta = event.position() - self._pan_anchor
            self._pan_anchor = event.position()
            self.pan_by(delta.x(), delta.y())
            return
        self._emit_pixel_hover(event.position())
        if self._stroke_polarity is not None:
            if event.buttons() & Qt.MouseButton.LeftButton:
                normalized = self._to_normalized(event.position().toPoint())
                if normalized is not None:
                    self._extend_guidance_stroke(normalized)
            return
        if self._drag_point_index is None:
            return super().mouseMoveEvent(event)
        normalized = self._to_normalized(event.position().toPoint())
        if normalized is None:
            return
        x, y = normalized
        point = self._points[self._drag_point_index]
        self._points[self._drag_point_index] = point.model_copy(update={"x": x, "y": y})
        self.update()

    def leaveEvent(self, event: QEvent) -> None:
        self._clear_pixel_hover()
        super().leaveEvent(event)

    def _emit_pixel_hover(self, position: QPointF) -> None:
        coords = self.widget_to_image_coordinates(position)
        if coords is None:
            self._clear_pixel_hover()
            return
        if coords == self._last_hover_pixel:
            return
        self._last_hover_pixel = coords
        self.pixel_hovered.emit(coords[0], coords[1])

    def _clear_pixel_hover(self) -> None:
        if self._last_hover_pixel is None:
            return
        self._last_hover_pixel = None
        self.pixel_hover_cleared.emit()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._pan_anchor is not None:
            self._pan_anchor = None
            self.unsetCursor()
            return
        if self._stroke_polarity is not None:
            normalized = self._to_normalized(event.position().toPoint())
            if normalized is not None:
                self._extend_guidance_stroke(normalized)
            self._finish_guidance_stroke()
            return
        if self._drag_point_index is not None:
            self._drag_point_index = None
            self._emit_guidance()
            self.update()
            return
        if self._mode == GuidanceMode.SKELETON_CORRECTION:
            normalized = self._to_normalized(event.position().toPoint())
            joint_id = self._drag_joint_id
            self._drag_joint_id = None
            if normalized is not None and joint_id is not None:
                self._move_correction_joint(joint_id, normalized)
            return
        if self._mode not in (GuidanceMode.BOUNDING_REGION, GuidanceMode.SKELETON):
            return
        if self._drag_start is None:
            return
        start = self._to_normalized(self._drag_start)
        end = self._to_normalized(event.position().toPoint())
        self._drag_start = None
        if start is None or end is None:
            return
        if self._mode == GuidanceMode.SKELETON:
            self._add_skeleton_bone(start, end)
            return
        x1, y1 = start
        x2, y2 = end
        x, y = min(x1, x2), min(y1, y2)
        width, height = abs(x2 - x1), abs(y2 - y1)
        if width < 0.005 or height < 0.005:
            return
        self._bounding_region = BoundingRegion(x=x, y=y, width=width, height=height)
        self._emit_guidance()
        self.update()

    def _clear_guidance_stroke(self) -> None:
        self._stroke_polarity = None
        self._stroke_origin = None
        self._stroke_last = None
        self._stroke_end = None
        self._stroke_points = 0

    def cancel_guidance_stroke(self) -> None:
        """Discard an in-progress stroke after its initial save was rejected."""
        self._clear_guidance_stroke()

    def _finish_guidance_stroke(self) -> None:
        origin = self._stroke_origin
        end = self._stroke_end
        last = self._stroke_last
        polarity = self._stroke_polarity
        if (
            origin is not None
            and end is not None
            and last is not None
            and polarity is not None
            and self._frame is not None
            and self._stroke_points < 64
        ):
            height, width = self._frame.shape[:2]
            gesture_px = ((end[0] - origin[0]) * width) ** 2 + ((end[1] - origin[1]) * height) ** 2
            tail_px = ((end[0] - last[0]) * width) ** 2 + ((end[1] - last[1]) * height) ** 2
            display_width = self._display_rect.width()
            display_height = self._display_rect.height()
            gesture_ui = (
                ((end[0] - origin[0]) * display_width) ** 2
                + ((end[1] - origin[1]) * display_height) ** 2
            )
            tail_ui = (
                ((end[0] - last[0]) * display_width) ** 2
                + ((end[1] - last[1]) * display_height) ** 2
            )
            # A short deliberate drag still needs its endpoint; tiny pointer
            # jitter during a click should not create a second prompt, even
            # when one screen pixel maps to many pixels of a 4K source.
            if (
                gesture_px >= 4.0**2
                and tail_px >= 4.0**2
                and gesture_ui >= 3.0**2
                and tail_ui >= 2.0**2
            ):
                self._points.append(GuidancePoint(x=end[0], y=end[1], polarity=polarity))
                self._stroke_points += 1
        changed = self._stroke_points > 1
        self._clear_guidance_stroke()
        if changed:
            self._emit_guidance()
            self.update()

    def _extend_guidance_stroke(self, end: tuple[float, float]) -> None:
        start = self._stroke_last
        polarity = self._stroke_polarity
        if polarity is not None:
            self._stroke_end = end
        if start is None or polarity is None or self._stroke_points >= 64 or self._frame is None:
            return
        height, width = self._frame.shape[:2]
        dx = (end[0] - start[0]) * width
        dy = (end[1] - start[1]) * height
        distance = (dx * dx + dy * dy) ** 0.5
        # Keep one full-frame diagonal within the per-stroke prompt budget.
        spacing = max(8.0, (width * width + height * height) ** 0.5 / 64.0)
        steps = min(64 - self._stroke_points, int(distance // spacing))
        for step in range(1, steps + 1):
            fraction = step * spacing / distance
            x = start[0] + (end[0] - start[0]) * fraction
            y = start[1] + (end[1] - start[1]) * fraction
            self._points.append(GuidancePoint(x=x, y=y, polarity=polarity))
        if steps:
            last_fraction = steps * spacing / distance
            self._stroke_last = (
                start[0] + (end[0] - start[0]) * last_fraction,
                start[1] + (end[1] - start[1]) * last_fraction,
            )
            self._stroke_points += steps
            self.update()

    def _nearest_point_index(self, x: float, y: float, *, radius: float = 0.035) -> int | None:
        if not self._points:
            return None
        nearest_index = min(
            range(len(self._points)),
            key=lambda index: (self._points[index].x - x) ** 2 + (self._points[index].y - y) ** 2,
        )
        point = self._points[nearest_index]
        if (point.x - x) ** 2 + (point.y - y) ** 2 > radius**2:
            return None
        return nearest_index

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if self._mode != GuidanceMode.SKELETON:
            return super().mouseDoubleClickEvent(event)
        normalized = self._to_normalized(event.position().toPoint())
        if normalized is None:
            return
        x, y = normalized
        nearest = min(
            self._skeleton_guidance.joints,
            key=lambda joint: (joint.x - x) ** 2 + (joint.y - y) ** 2,
            default=None,
        )
        if nearest is None or (nearest.x - x) ** 2 + (nearest.y - y) ** 2 > 0.035**2:
            return
        self.skeleton_joint_label_requested.emit(nearest.id, nearest.label)
        event.accept()

    def set_skeleton_joint_label(self, joint_id: UUID, label: str | None) -> bool:
        if all(joint.id != joint_id for joint in self._skeleton_guidance.joints):
            return False
        try:
            joints = [
                joint.model_copy(update={"label": label}) if joint.id == joint_id else joint
                for joint in self._skeleton_guidance.joints
            ]
            updated = SkeletonGuidance(
                joints=joints,
                bones=self._skeleton_guidance.bones,
            )
        except ValueError:
            return False
        self._skeleton_guidance = updated
        self._emit_guidance()
        self.update()
        return True

    def _move_correction_joint(
        self,
        joint_id: UUID,
        position: tuple[float, float],
    ) -> None:
        if self._correction_skeleton is None:
            return
        joints = [
            joint.model_copy(update={"x": position[0], "y": position[1]})
            if joint.id == joint_id
            else joint
            for joint in self._correction_skeleton.joints
        ]
        if all(joint.id != joint_id for joint in self._correction_skeleton.joints):
            return
        self._correction_skeleton = self._correction_skeleton.model_copy(update={"joints": joints})
        self.skeleton_correction_changed.emit(self.correction_skeleton)
        self.update()

    def _add_skeleton_bone(self, start: tuple[float, float], end: tuple[float, float]) -> None:
        if (start[0] - end[0]) ** 2 + (start[1] - end[1]) ** 2 < 0.0001:
            return
        joints = list(self._skeleton_guidance.joints)
        bones = list(self._skeleton_guidance.bones)

        def snapped(position: tuple[float, float]) -> SkeletonJoint:
            nearest = min(
                joints,
                key=lambda joint: (joint.x - position[0]) ** 2 + (joint.y - position[1]) ** 2,
                default=None,
            )
            if nearest is not None:
                distance = (nearest.x - position[0]) ** 2 + (nearest.y - position[1]) ** 2
                if distance <= 0.025**2:
                    return nearest
            joint = SkeletonJoint(x=position[0], y=position[1])
            joints.append(joint)
            return joint

        start_joint = snapped(start)
        end_joint = snapped(end)
        if start_joint.id == end_joint.id:
            return
        connection = frozenset((start_joint.id, end_joint.id))
        if any(frozenset((bone.start_joint_id, bone.end_joint_id)) == connection for bone in bones):
            return
        bones.append(SkeletonBone(start_joint_id=start_joint.id, end_joint_id=end_joint.id))
        self._skeleton_guidance = SkeletonGuidance(joints=joints, bones=bones)
        self._emit_guidance()
        self.update()

    def _emit_guidance(self) -> None:
        self.guidance_changed.emit(
            self.points,
            self._bounding_region,
            self.skeleton_guidance,
        )

    def _to_normalized(self, point: QPoint) -> tuple[float, float] | None:
        if self._display_rect.isEmpty() or not self._display_rect.contains(point):
            return None
        x = (point.x() - self._display_rect.left()) / self._display_rect.width()
        y = (point.y() - self._display_rect.top()) / self._display_rect.height()
        return min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)

    def _from_normalized(self, x: float, y: float) -> QPoint:
        return QPoint(
            self._display_rect.left() + round(x * self._display_rect.width()),
            self._display_rect.top() + round(y * self._display_rect.height()),
        )
