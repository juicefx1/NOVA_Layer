"""Artist controls for the existing non-destructive alpha extraction recipe."""

from __future__ import annotations

import os
from collections.abc import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from nova_layer.app.alpha_presets import PRESETS, apply_alpha_preset, hr_matting_model_installed
from nova_layer.app.inference_runtime import (
    COMFYUI_FAST_ENV,
    LABELS,
    MATTING_RUNTIME_CHOICES,
    MattingRuntimeChoice,
    current_matting_runtime,
)
from nova_layer.app.shot_analysis import ShotReport, apply_recommendations
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.research.licensing import RESEARCH_MODELS, research_models_enabled


class AlphaEdgeSettingsDialog(QDialog):
    def __init__(
        self,
        recipe: AlphaExtractionRecipe,
        parent: QWidget | None = None,
        *,
        hr_model: bool | None = None,
        runtime_probe: Callable[[dict[str, str]], tuple[str, str]] | None = None,
        shot_analyzer: Callable[[], ShotReport] | None = None,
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

        self.input_resample = QComboBox()
        self.input_resample.setObjectName("mattingInputResample")
        self.input_resample.addItem("Bilinear (steadier)", "bilinear")
        self.input_resample.addItem("Bicubic (sharper edges)", "bicubic")
        self.input_resample.setCurrentIndex(
            self.input_resample.findData(recipe.matting_input_resample)
        )
        self.input_resample.setEnabled(recipe.mode == "birefnet_onnx")
        self.input_resample.setToolTip(
            "BiRefNet only: how the subject crop is resized for the model. Bicubic gave lower "
            "edge error on 6 of 7 keyed test clips (short hair -5%) but 2-5% more flicker on "
            "blue/green-screen clips. Analyze shot recommends one."
        )
        form.addRow("Input resize", self.input_resample)

        self.subjects = QComboBox()
        self.subjects.setObjectName("mattingSubjects")
        self.subjects.addItem("Together (one subject)", "together")
        self.subjects.addItem("Each person separately (crowds)", "per_person")
        self.subjects.setCurrentIndex(self.subjects.findData(recipe.matting_subjects))
        self.subjects.setToolTip(
            "For a selection of several people: splits it into people (SAM 3 person "
            "detection in ComfyUI), tracks and mattes each one and merges the mattes. On a crowd "
            "plate this lowered edge error against vendor roto by 13-26%. Slower (one matting "
            "pass per person per frame) and needs ComfyUI with a SAM 3 checkpoint. Applies to "
            "renders; single-frame previews matte the selection together."
        )
        form.addRow("Subjects", self.subjects)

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
        self.input_resample.currentIndexChanged.connect(self._mark_custom)
        form.insertRow(0, "Preset", self.preset)
        self._add_runtime_rows(form, runtime_probe)
        layout.addLayout(form)
        self._add_analysis_rows(layout, shot_analyzer)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_runtime_rows(
        self, form: QFormLayout, probe: Callable[[dict[str, str]], tuple[str, str]] | None
    ) -> None:
        """Per-computer inference choice for BiRefNet (saved outside the project)."""
        self._probe = probe or _probe_comfyui
        current = current_matting_runtime()
        self._initial_runtime = current
        self.runtime = QComboBox()
        self.runtime.setObjectName("mattingRuntime")
        for choice in MATTING_RUNTIME_CHOICES:
            self.runtime.addItem(LABELS[choice], choice)
        self.runtime.setToolTip(
            "Where BiRefNet runs on this computer. ComfyUI fast uses a running ComfyUI "
            "(Apple GPU) with NOVA's helper nodes and gives the same matte as This computer, "
            "about 4x faster. Saved for this computer, not in the project; renders record it."
        )
        self.runtime_status = QLabel()
        self.runtime_status.setObjectName("mattingRuntimeStatus")
        self.runtime_status.setWordWrap(True)
        self.runtime_check = QPushButton("Check")
        self.runtime_check.setObjectName("mattingRuntimeCheck")
        self.runtime_check.clicked.connect(self._check_runtime)
        if current == "comfyui_custom":
            self.runtime.setEnabled(False)
            self.runtime_status.setText(
                "Set by NOVA_COMFYUI_* environment variables; unset them to choose here."
            )
        else:
            self.runtime.setCurrentIndex(self.runtime.findData(current))
        self.runtime.currentIndexChanged.connect(lambda _i: self.runtime_status.clear())
        row = QHBoxLayout()
        row.addWidget(self.runtime, 1)
        row.addWidget(self.runtime_check)
        form.addRow("Inference (this computer)", row)
        form.addRow("", self.runtime_status)

    def _add_analysis_rows(
        self, layout: QVBoxLayout, analyzer: Callable[[], ShotReport] | None
    ) -> None:
        """Analyze shot → recommendations with reasons; Apply fills the controls above."""
        self._analyzer = analyzer
        self._report: ShotReport | None = None
        row = QHBoxLayout()
        self.analyze_button = QPushButton("Analyze shot")
        self.analyze_button.setObjectName("mattingAnalyzeShot")
        self.analyze_button.setToolTip(
            "Measure screen colour, edge detail and motion on a few frames of this shot and "
            "recommend settings, with the test result each recommendation rests on."
        )
        self.analyze_button.setEnabled(analyzer is not None)
        self.analyze_button.clicked.connect(self._analyze)
        self.apply_recommendations_button = QPushButton("Apply recommendations")
        self.apply_recommendations_button.setObjectName("mattingApplyRecommendations")
        self.apply_recommendations_button.setEnabled(False)
        self.apply_recommendations_button.clicked.connect(self._apply_report)
        row.addWidget(self.analyze_button)
        row.addWidget(self.apply_recommendations_button)
        row.addStretch(1)
        layout.addLayout(row)
        self.analysis_text = QLabel()
        self.analysis_text.setObjectName("mattingAnalysisText")
        self.analysis_text.setWordWrap(True)
        self.analysis_text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.analysis_text)

    def _analyze(self) -> None:
        if self._analyzer is None:
            return
        try:
            report = self._analyzer()
        except (ValueError, RuntimeError, OSError) as exc:
            self._report = None
            self.apply_recommendations_button.setEnabled(False)
            self.analysis_text.setText(f"Analysis failed: {exc}")
            return
        self._report = report
        lines = []
        if report.scene:
            lines.append("Shot: " + "; ".join(report.scene) + ".")
        for rec in report.recommendations:
            label = {
                "edge_region": "Edge region (px)", "temporal_smoothing": "Temporal smoothing",
                "edge_colour": "Edge colour", "matting_input_resample": "Input resize",
                "inference": "Inference",
            }.get(rec.setting, rec.setting)
            lines.append(f"{label}: {rec.value} - {rec.reason} [{rec.evidence}]")
        lines.append(f"({report.rules_version}; recommendations only, nothing changed yet)")
        self.analysis_text.setText("\n".join(lines))
        self.apply_recommendations_button.setEnabled(True)

    def _apply_report(self) -> None:
        if self._report is None:
            return
        recipe = apply_recommendations(self.selected_recipe(), self._report,
                                       hr_model=self._hr_model)
        self._applying_preset = True
        try:
            self.unknown_radius.setValue(recipe.matting_unknown_radius)
            self.refinement_strength.setValue(recipe.matting_refinement_strength)
            self._strength_changed = True
            self.preserve_known.setChecked(recipe.matting_preserve_known_regions)
            self.estimate_foreground.setChecked(recipe.foreground_color == "estimated")
            self.temporal_smoothing.setCurrentIndex(
                self.temporal_smoothing.findData(recipe.temporal_smoothing)
            )
            self.input_resample.setCurrentIndex(
                self.input_resample.findData(recipe.matting_input_resample)
            )
            self.preset.blockSignals(True)
            self.preset.setCurrentIndex(0)  # recommendations are per setting: "Custom"
            self.preset.blockSignals(False)
        finally:
            self._applying_preset = False
        self.analysis_text.setText(
            self.analysis_text.text().replace(
                "recommendations only, nothing changed yet", "applied above; Save to keep"
            )
        )

    def selected_runtime(self) -> MattingRuntimeChoice | None:
        """The changed inference choice, or None when unchanged or set by the environment."""
        if not self.runtime.isEnabled():
            return None
        choice = str(self.runtime.currentData())
        if choice == self._initial_runtime or choice not in MATTING_RUNTIME_CHOICES:
            return None
        return "comfyui_fast" if choice == "comfyui_fast" else "onnx"

    def _check_runtime(self) -> None:
        if str(self.runtime.currentData()) != "comfyui_fast":
            self.runtime_status.setText("Runs inside NOVA; nothing to check.")
            return
        environ = dict(os.environ)
        environ.update(COMFYUI_FAST_ENV)
        status, message = self._probe(environ)
        prefix = "Ready: " if status == "available" else "Not ready: "
        self.runtime_status.setText(prefix + message)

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
            matting_input_resample=str(self.input_resample.currentData()),
            matting_subjects=str(self.subjects.currentData()),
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


def _probe_comfyui(environ: dict[str, str]) -> tuple[str, str]:
    from nova_layer.object_workflow.adapters.comfyui_birefnet import probe_comfyui_birefnet

    return probe_comfyui_birefnet(environ=environ)
