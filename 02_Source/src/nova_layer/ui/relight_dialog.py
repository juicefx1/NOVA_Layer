"""Single-frame pass import and local diffuse lighting preview."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from nova_layer.adapters.persistence.safe_paths import assert_path_outside_root, resolve_within_root
from nova_layer.app.alpha_extraction import composite_alpha_preview
from nova_layer.app.relighting import PassArrays, load_passes, relight_preview

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

    from nova_layer.app.project_controller import ProjectController


class RelightDialog(QDialog):
    def __init__(self, controller: ProjectController, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.controller = controller
        self.arrays: PassArrays | None = None
        self.result_rgba: NDArray[np.uint8] | None = None
        self.setWindowTitle("VFX Passes · Diffuse Relight Preview")
        self.resize(800, 650)
        layout = QVBoxLayout(self)
        note = QLabel("Single frame · 8-bit PNG · sRGB Base Color · OpenGL Normal\n"
                      "Diffuse preview only: no shadows, specular, HDRI or AI inference.")
        layout.addWidget(note)
        self.records = QComboBox()
        layout.addWidget(self.records)
        form = QFormLayout()
        self.frame = QSpinBox()
        shot = controller.active_shot
        if shot is None:
            raise ValueError("Open a shot before importing relight passes.")
        self.frame.setRange(shot.range_start, shot.range_end)
        self.frame.setValue(shot.master_frame)
        form.addRow("Import frame (0-based)", self.frame)
        self.controls: dict[str, QDoubleSpinBox] = {}
        for name, low, high, value in (("azimuth", -180, 180, 0),
                                       ("elevation", -90, 90, 0),
                                       ("intensity", 0, 4, 1), ("ambient", 0, 1, 0.15)):
            control = QDoubleSpinBox()
            control.setRange(low, high)
            control.setValue(value)
            control.setSingleStep(0.1 if high <= 4 else 5)
            control.valueChanged.connect(self.refresh_preview)
            self.controls[name] = control
            form.addRow(name.title(), control)
        layout.addLayout(form)
        self.import_button = QPushButton("Import Base Color + Normal + Alpha…")
        self.import_button.clicked.connect(self.import_passes)
        layout.addWidget(self.import_button)
        self.preview = QLabel("Import a matching set of passes to preview.")
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.preview, 1)
        self.export_button = QPushButton("Export preview PNG…")
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export_preview)
        layout.addWidget(self.export_button)
        self.records.currentIndexChanged.connect(self.load_record)
        self.reload_records()

    def reload_records(self) -> None:
        self.records.blockSignals(True)
        self.records.clear()
        shot = self.controller.active_shot
        passes = shot.smart_layers[0].relight_passes if shot is not None else []
        for index, record in enumerate(passes):
            self.records.addItem(f"Frame {record.frame_number} · pass set {index + 1}", record)
        self.records.blockSignals(False)
        self.records.setCurrentIndex(self.records.count() - 1)
        self.load_record()

    def import_passes(self) -> None:
        paths: list[Path] = []
        for role in ("Base Color (sRGB)", "Normal (OpenGL)", "Alpha (grayscale)"):
            path, _ = QFileDialog.getOpenFileName(self, f"Select {role}", "", "PNG (*.png)")
            if not path:
                return
            paths.append(Path(path))
        if self.controller.import_relight_passes(
            self.frame.value(), (paths[0], paths[1], paths[2])
        ):
            self.reload_records()

    def load_record(self, *_: Any) -> None:
        self.arrays = None
        self.result_rgba = None
        self.export_button.setEnabled(False)
        record = self.records.currentData()
        if record is None:
            return
        try:
            root = self.controller.package_path
            if root is None:
                raise ValueError("Save the project before loading relight passes.")
            base, normal, alpha = load_passes(
                resolve_within_root(root, record.base_color),
                resolve_within_root(root, record.normal),
                resolve_within_root(root, record.alpha),
            )
            # Bound interactive work; export is explicitly this preview resolution.
            height, width = base.shape[:2]
            scale = min(1.0, 960 / max(width, height))
            size = (max(1, round(width * scale)), max(1, round(height * scale)))

            def shrink(array: NDArray[np.uint8]) -> NDArray[np.uint8]:
                return np.asarray(Image.fromarray(array).resize(size))

            self.arrays = (shrink(base), shrink(normal), shrink(alpha))
            self.refresh_preview()
        except (OSError, ValueError) as exc:
            self.preview.setText(str(exc))

    def refresh_preview(self, *_: Any) -> None:
        if self.arrays is None:
            return
        self.result_rgba = relight_preview(
            *self.arrays,
            azimuth=self.controls["azimuth"].value(),
            elevation=self.controls["elevation"].value(),
            intensity=self.controls["intensity"].value(),
            ambient=self.controls["ambient"].value(),
        )
        rgb = composite_alpha_preview(self.result_rgba)
        h, w = rgb.shape[:2]
        image = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format.Format_RGB888).copy()
        self.preview.setPixmap(QPixmap.fromImage(image).scaled(
            740, 380, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))
        self.export_button.setEnabled(True)

    def export_preview(self) -> None:
        if self.result_rgba is None:
            return
        path, _ = QFileDialog.getSaveFileName(self, "Export diffuse preview (max 960px)",
                                              "relight_preview.png", "PNG (*.png)")
        if path:
            try:
                root = self.controller.package_path
                if root is not None:
                    assert_path_outside_root(root, Path(path))
                Image.fromarray(self.result_rgba).save(path, format="PNG")
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Preview export failed", str(exc))
