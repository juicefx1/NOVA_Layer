"""Artist controls for the existing non-destructive alpha extraction recipe."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nova_layer.domain.models import AlphaExtractionRecipe


class AlphaEdgeSettingsDialog(QDialog):
    def __init__(self, recipe: AlphaExtractionRecipe, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Matte Edge Settings")
        self.setObjectName("alphaEdgeSettingsDialog")
        self._original = recipe

        layout = QVBoxLayout(self)
        note = QLabel(
            "These settings affect Color and Neural matting previews and future renders. "
            "Existing renders remain unchanged. Preview before processing the clip."
        )
        note.setWordWrap(True)
        layout.addWidget(note)

        form = QFormLayout()
        self.unknown_radius = QSpinBox()
        self.unknown_radius.setObjectName("mattingUnknownRadius")
        self.unknown_radius.setRange(0, 64)
        self.unknown_radius.setValue(recipe.matting_unknown_radius)
        self.unknown_radius.setToolTip(
            "Width in pixels around the confirmed mask boundary to refine."
        )
        form.addRow("Edge region (px)", self.unknown_radius)

        self.refinement_strength = QDoubleSpinBox()
        self.refinement_strength.setObjectName("mattingRefinementStrength")
        self.refinement_strength.setRange(0.0, 1.0)
        self.refinement_strength.setDecimals(2)
        self.refinement_strength.setSingleStep(0.05)
        self.refinement_strength.setValue(recipe.matting_refinement_strength)
        self._strength_changed = False
        self.refinement_strength.valueChanged.connect(self._mark_strength_changed)
        self.refinement_strength.setToolTip(
            "In the edge region, 0 keeps the binary mask; 1 uses full estimated alpha."
        )
        form.addRow("Refinement strength", self.refinement_strength)

        self.preserve_known = QCheckBox("Keep definite foreground/background unchanged")
        self.preserve_known.setObjectName("mattingPreserveKnown")
        self.preserve_known.setChecked(recipe.matting_preserve_known_regions)
        form.addRow("Known regions", self.preserve_known)

        self.estimate_foreground = QCheckBox("Remove background colour from edges")
        self.estimate_foreground.setObjectName("mattingEstimateForeground")
        self.estimate_foreground.setChecked(recipe.foreground_color == "estimated")
        self.estimate_foreground.setToolTip(
            "Re-estimate the subject's colour in semi-transparent edge pixels so the old "
            "background does not show as a halo over a new background. Opaque pixels keep "
            "their exact source values."
        )
        form.addRow("Edge colour", self.estimate_foreground)

        self.temporal_smoothing = QComboBox()
        self.temporal_smoothing.setObjectName("mattingTemporalSmoothing")
        for label, value in (
            ("Off", "off"), ("Standard", "standard"), ("Strong", "strong"),
        ):
            self.temporal_smoothing.addItem(label, value)
        self.temporal_smoothing.setCurrentIndex(
            self.temporal_smoothing.findData(recipe.temporal_smoothing)
        )
        self.temporal_smoothing.setToolTip(
            "Reduce matte flicker in clip renders: each frame's alpha is blended with its "
            "neighbours, moved along optical flow. Only small, reliable differences are "
            "blended; real changes are kept. Single-frame previews are not affected. "
            "Review moving edges in comp. Requires OpenCV."
        )
        form.addRow("Temporal smoothing", self.temporal_smoothing)
        layout.addLayout(form)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def selected_recipe(self) -> AlphaExtractionRecipe:
        values = self._original.model_dump()
        values.update(
            matting_unknown_radius=self.unknown_radius.value(),
            matting_refinement_strength=(
                self.refinement_strength.value()
                if self._strength_changed
                else self._original.matting_refinement_strength
            ),
            matting_preserve_known_regions=self.preserve_known.isChecked(),
            foreground_color=(
                "estimated" if self.estimate_foreground.isChecked() else "source"
            ),
            temporal_smoothing=str(self.temporal_smoothing.currentData()),
        )
        return AlphaExtractionRecipe.model_validate(values)

    def _mark_strength_changed(self, _value: float) -> None:
        self._strength_changed = True
