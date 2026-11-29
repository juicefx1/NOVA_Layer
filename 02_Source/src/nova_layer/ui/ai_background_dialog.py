"""Explicit cloud submission, asynchronous preview, and candidate-only persistence."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QImage, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
)

from nova_layer.adapters.persistence.safe_paths import resolve_within_root
from nova_layer.app.ai_background import (
    BackgroundEngine,
    BackgroundError,
    BackgroundResult,
    MiniMaxBackgroundEngine,
    composite_background,
    read_rgba,
)
from nova_layer.app.render_color_metadata import load_render_color_metadata

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from nova_layer.app.project_controller import ProjectController


class AIBackgroundDialog(QDialog):
    def __init__(
        self,
        controller: ProjectController,
        parent: QWidget | None = None,
        *,
        engine_factory: Callable[[str], BackgroundEngine] = MiniMaxBackgroundEngine,
    ) -> None:
        super().__init__(parent)
        self.controller = controller
        self.engine_factory = engine_factory
        self.context = controller.ai_background_context()
        self.foreground: np.ndarray | None = None
        # Shadows QDialog.result(); the name is part of the dialog's tested interface.
        self.result: BackgroundResult | None = None  # type: ignore[assignment]
        self.views: dict[str, np.ndarray] = {}
        self.frame_number = 0
        self.submitted_prompt = ""
        self.jobs = controller.create_auxiliary_jobs()
        self.jobs.completed.connect(self._completed)
        self.jobs.failed.connect(lambda _name, message: self._finished(message))
        self.jobs.cancelled.connect(
            lambda _: self._finished(
                "Result discarded. MiniMax may still charge for the submitted generation."
            )
        )
        self.setWindowTitle("AI Background · MiniMax-H3-Image")
        self.resize(850, 800)
        layout = QVBoxLayout(self)
        layout.addWidget(
            QLabel(
                "Single-frame sRGB preview · AI background: ~1 megapixel, resized to the frame.\n"
                "Review generated plates for leftover subjects and edge contamination."
            )
        )
        form = QFormLayout()
        self.sources = QComboBox()
        shot = controller.active_shot
        if shot is None:
            raise ValueError("Open a shot before generating an AI background.")
        layer = shot.smart_layers[0]
        for preview in layer.extraction_previews:
            if shot.range_start <= preview.frame_number <= shot.range_end:
                self.sources.addItem(f"Preview · frame {preview.frame_number}", preview)
        for render in layer.renders:
            root = controller.package_path
            if root is None:
                continue
            metadata = load_render_color_metadata(root, render)
            if (not metadata or metadata.get("color_policy") != "preview"
                    or metadata.get("premultiplied") is not False
                    or metadata.get("scene_linear") is not False):
                continue
            for preview in render.frames:
                if shot.range_start <= preview.frame_number <= shot.range_end:
                    self.sources.addItem(
                        f"Render v{render.version:04d} · frame {preview.frame_number}", preview
                    )
        form.addRow("Source RGBA", self.sources)
        self.key = QLineEdit()
        self.key.setEchoMode(QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("Session-only API key, or MINIMAX_API_KEY environment variable")
        form.addRow("MiniMax API key", self.key)
        self.prompt = QPlainTextEdit()
        self.prompt.setPlaceholderText(
            "Describe the empty background: location, lighting, atmosphere…"
        )
        self.prompt.setMaximumHeight(90)
        form.addRow("Background", self.prompt)
        layout.addLayout(form)
        self.consent = QCheckBox(
            "Send this full RGB frame (including the subject) and prompt to MiniMax; paid API call."
        )
        layout.addWidget(self.consent)
        self.generate_button = QPushButton("Generate background candidate")
        self.generate_button.clicked.connect(self.generate)
        layout.addWidget(self.generate_button)
        self.cancel_button = QPushButton("Discard pending result (does not cancel server billing)")
        self.cancel_button.clicked.connect(self.jobs.cancel)
        self.cancel_button.setEnabled(False)
        layout.addWidget(self.cancel_button)
        self.view = QComboBox()
        self.view.addItems(["Original RGB", "Generated background", "Composite"])
        self.view.currentTextChanged.connect(self.show_view)
        layout.addWidget(self.view)
        self.preview = QLabel()
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview, 1)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.save_button = QPushButton("Save candidate to this layer")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self.save_candidate)
        layout.addWidget(self.save_button)
        self.history = QComboBox()
        layout.addWidget(self.history)
        self.history.currentIndexChanged.connect(self.load_history)
        self.sources.currentIndexChanged.connect(self.load_source)
        self.reload_history()
        self.load_source()

    def load_source(self, *_: Any) -> None:
        self.result = None
        self.foreground = None
        self.views = {}
        self.preview.clear()
        self.consent.setChecked(False)
        self.save_button.setEnabled(False)
        source = self.sources.currentData()
        if source is None:
            self.generate_button.setEnabled(False)
            self.status.setText(
                "Run Background Removal preview or render a frame first, then reopen."
            )
            return
        try:
            root = self.controller.package_path
            shot = self.controller.active_shot
            if root is None or shot is None:
                raise BackgroundError("Open a saved project and shot first.")
            path = resolve_within_root(root, source.image_reference)
            self.foreground = read_rgba(path)
            self.frame_number = source.frame_number
            if self.foreground.shape[:2] != (shot.media.height, shot.media.width):
                raise BackgroundError("Source RGBA dimensions do not match this shot.")
            self.views["Original RGB"] = self.foreground[:, :, :3]
            self.generate_button.setEnabled(True)
            self.status.setText("Ready. No image is sent until Generate is pressed with consent.")
            self.view.setCurrentIndex(0)
            self.show_view()
        except (OSError, ValueError) as exc:
            self.foreground = None
            self.generate_button.setEnabled(False)
            self.status.setText(str(exc))

    def generate(self) -> None:
        if self.jobs.is_running or self.foreground is None:
            return
        if self.context != self.controller.ai_background_context():
            self.status.setText("Project changed. Close and reopen AI Background.")
            return
        if not self.consent.isChecked():
            self.status.setText("Confirm the frame upload and paid API call first.")
            return
        prompt = self.prompt.toPlainText().strip()
        if not prompt or len(prompt) > 31000:
            self.status.setText("Enter a background description under 31,000 characters.")
            return
        try:
            engine = self.engine_factory(self.key.text() or os.environ.get("MINIMAX_API_KEY", ""))
        except BackgroundError as exc:
            self.status.setText(str(exc))
            return
        reference = self.foreground[:, :, :3].copy()
        self.submitted_prompt = prompt
        self.result = None
        self.views = {"Original RGB": reference}
        self.show_view()
        self.save_button.setEnabled(False)
        self._set_busy(True)
        self.status.setText(
            "Generating… may take several minutes. No automatic retries. Keep this window open."
        )
        started = self.jobs.start(
            "ai_background", lambda cancel, _report: engine.generate(reference, prompt, cancel)
        )
        if not started:
            self._finished("This processing session is closing. Reopen AI Background.")

    def _set_busy(self, busy: bool) -> None:
        for widget in (self.sources, self.key, self.prompt, self.consent, self.history):
            widget.setEnabled(not busy)
        self.generate_button.setEnabled(not busy and self.foreground is not None)
        self.cancel_button.setEnabled(busy)

    def _completed(self, job: Any) -> None:
        self._set_busy(False)
        if self.foreground is None:
            self._finished("The source frame is no longer loaded; result was not attached.")
            return
        if self.context != self.controller.ai_background_context():
            self._finished("Project changed during generation; result was not attached.")
            return
        try:
            composite = composite_background(self.foreground, job.value.rgb)
        except (ValueError, AttributeError) as exc:
            self._finished(str(exc))
            return
        self.result = job.value
        self.views["Generated background"] = self.result.rgb
        self.views["Composite"] = composite
        self.view.setCurrentText("Composite")
        self.show_view()
        self.save_button.setEnabled(True)
        self.status.setText(
            "Review Original / Background / Composite. Saving records an unapproved candidate."
        )
        self.consent.setChecked(False)

    def _finished(self, message: str) -> None:
        self._set_busy(False)
        self.result = None
        self.save_button.setEnabled(False)
        self.consent.setChecked(False)
        self.status.setText(message)

    def show_view(self, *_: Any) -> None:
        array = self.views.get(self.view.currentText())
        if array is None:
            self.preview.setText("No result for this view.")
            return
        image = Image.fromarray(array)
        image.thumbnail((780, 360))
        rgb = np.asarray(image).copy()
        h, w = rgb.shape[:2]
        qimage = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(qimage))

    def save_candidate(self) -> None:
        if self.result is None or self.foreground is None or self.jobs.is_running:
            return
        if self.controller.save_ai_background_candidate(
            context=self.context,
            frame_number=self.frame_number,
            foreground=self.foreground,
            result=self.result,
            prompt=self.submitted_prompt,
        ):
            self.context = self.controller.ai_background_context()
            self.result = None
            self.save_button.setEnabled(False)
            self.reload_history()
            self.status.setText(
                "Candidate saved. Original matte and production renders are unchanged."
            )

    def reload_history(self) -> None:
        self.history.blockSignals(True)
        self.history.clear()
        self.history.addItem("Saved background candidates…", None)
        shot = self.controller.active_shot
        records = shot.smart_layers[0].ai_backgrounds if shot is not None else []
        for index, record in enumerate(records):
            self.history.addItem(f"Candidate {index + 1} · frame {record.frame_number}", record)
        self.history.blockSignals(False)

    def load_history(self, *_: Any) -> None:
        record = self.history.currentData()
        if record is None:
            return
        self.result = None
        self.save_button.setEnabled(False)
        self.views = {}
        try:
            root = self.controller.package_path
            if root is None:
                raise ValueError("Open a saved project first.")
            for label, relative in (
                ("Original RGB", record.foreground_reference),
                ("Generated background", record.background_reference),
                ("Composite", record.composite_reference),
            ):
                path = resolve_within_root(root, relative)
                with Image.open(path) as image:
                    if image.width * image.height > 20_000_000:
                        raise ValueError("Candidate exceeds the preview pixel limit.")
                    self.views[label] = np.asarray(image.convert("RGB")).copy()
            self.status.setText(f"Saved candidate · {record.model} · {record.prompt}")
        except (OSError, ValueError) as exc:
            self.views = {}
            self.status.setText(str(exc))
        self.show_view()

    def reject(self) -> None:
        if self.jobs.is_running:
            self.status.setText(
                "Wait for the request to finish. Discard does not stop server billing."
            )
            return
        self.controller.release_auxiliary_jobs(self.jobs)
        self.key.clear()
        super().reject()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.jobs.is_running:
            event.ignore()
            self.status.setText("Wait for the request to finish before closing.")
            return
        self.controller.release_auxiliary_jobs(self.jobs)
        self.key.clear()
        super().closeEvent(event)
