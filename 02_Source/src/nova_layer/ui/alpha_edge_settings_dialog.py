"""Artist controls for the existing non-destructive alpha extraction recipe."""

from __future__ import annotations

from PySide6.QtCore import Qt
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

from nova_layer.app.alpha_presets import PRESETS, apply_alpha_preset, hr_matting_model_installed
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.research.licensing import RESEARCH_MODELS, research_models_enabled


class AlphaEdgeSettingsDialog(QDialog):
    def __init__(
        self,
        recipe: AlphaExtractionRecipe,
        parent: QWidget | None = None,
        *,
        hr_model: bool | None = None,
    ) -> None:
        super().__init__(parent)
        self._hr_model = hr_matting_model_installed() if hr_model is None else hr_model
        self.setWindowTitle("Matte Edge Settings")
        self.setObjectName("alphaEdgeSettingsDialog")
        self._original = recipe

        layout = QVBoxLayout(self)
        note = QLabel(
            "These settings affect BiRefNet, Neural and Color matting previews and future renders. "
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

        # Non-commercial research priors: listed only when the user opted in (or the
        # recipe already uses one, so it is never silently dropped on save).
        self.research_prior: QComboBox | None = None
        if research_models_enabled() or recipe.research_prior != "off":
            self.research_prior = QComboBox()
            self.research_prior.setObjectName("mattingResearchPrior")
            self.research_prior.addItem("Off", "off")
            for model_id, model in RESEARCH_MODELS.items():
                self.research_prior.addItem(f"{model.name} (research only)", model_id)
                self.research_prior.setItemData(
                    self.research_prior.count() - 1,
                    f"{model.licence}. Runtime: {model.runtime}.",
                    Qt.ItemDataRole.ToolTipRole,
                )
            self.research_prior.setCurrentIndex(
                self.research_prior.findData(recipe.research_prior)
            )
            self.research_prior.setToolTip(
                "Fuse an object-tracking research matte with NOVA's edge matte in clip "
                "renders: removes lookalike background the edge model bleeds into and "
                "keeps hair fringe. NON-COMMERCIAL licences; the render records it."
            )
            form.addRow("Research prior", self.research_prior)

        self.preset = QComboBox()
        self.preset.setObjectName("mattingPreset")
        self.preset.addItem("Custom", "")
        for preset in PRESETS:
            self.preset.addItem(preset.label, preset.key)
            self.preset.setItemData(self.preset.count() - 1, preset.description,
                                    Qt.ItemDataRole.ToolTipRole)
        self.preset.setToolTip(
            "Fill in recommended settings for this kind of shot (you can still adjust them). "
            + ("BiRefNet HR model detected." if self._hr_model
               else "BiRefNet HR model not installed: lite-safe edge colour settings.")
        )
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self._applying_preset = False
        self.unknown_radius.valueChanged.connect(self._mark_custom)
        self.refinement_strength.valueChanged.connect(self._mark_custom)
        self.preserve_known.toggled.connect(self._mark_custom)
        self.estimate_foreground.toggled.connect(self._mark_custom)
        self.temporal_smoothing.currentIndexChanged.connect(self._mark_custom)
        form.insertRow(0, "Preset", self.preset)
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
        if self.research_prior is not None:
            values["research_prior"] = str(self.research_prior.currentData())
        return AlphaExtractionRecipe.model_validate(values)

    def _apply_preset(self, _index: int) -> None:
        key = str(self.preset.currentData() or "")
        if not key:
            return
        recipe = apply_alpha_preset(self.selected_recipe(), key, hr_model=self._hr_model)
        self._applying_preset = True
        try:
            self.unknown_radius.setValue(recipe.matting_unknown_radius)
            self.refinement_strength.setValue(recipe.matting_refinement_strength)
            self._strength_changed = True  # setValue emits nothing if already equal
            self.preserve_known.setChecked(recipe.matting_preserve_known_regions)
            self.estimate_foreground.setChecked(recipe.foreground_color == "estimated")
            self.temporal_smoothing.setCurrentIndex(
                self.temporal_smoothing.findData(recipe.temporal_smoothing)
            )
        finally:
            self._applying_preset = False

    def _mark_custom(self, *_args: object) -> None:
        if not self._applying_preset and self.preset.currentIndex() != 0:
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)
            self.preset.blockSignals(False)

    def _mark_strength_changed(self, _value: float) -> None:
        self._strength_changed = True
