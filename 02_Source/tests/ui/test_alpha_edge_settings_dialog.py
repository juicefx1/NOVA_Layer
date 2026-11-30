import numpy as np
from PySide6.QtWidgets import QDialog
from test_workspace_selection_tools import _png_sequence, _workspace

from nova_layer.app.alpha_extraction import recipe_options
from nova_layer.app.video_extraction_service import FrameExtractionInput
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.ui.alpha_edge_settings_dialog import AlphaEdgeSettingsDialog


def test_dialog_keeps_mode_and_builds_validated_recipe(qtbot):
    original = AlphaExtractionRecipe(
        mode="color_affinity", matting_unknown_radius=8,
        matting_refinement_strength=0.75, matting_preserve_known_regions=True,
    )
    dialog = AlphaEdgeSettingsDialog(original)
    qtbot.addWidget(dialog)
    dialog.unknown_radius.setValue(20)
    dialog.refinement_strength.setValue(0.35)
    dialog.preserve_known.setChecked(False)

    selected = dialog.selected_recipe()
    assert selected.mode == "color_affinity"
    assert selected.matting_unknown_radius == 20
    assert selected.matting_refinement_strength == 0.35
    assert not selected.matting_preserve_known_regions
    assert original.matting_unknown_radius == 8


def test_dialog_toggles_edge_colour_estimation(qtbot):
    original = AlphaExtractionRecipe(mode="neural_onnx")
    dialog = AlphaEdgeSettingsDialog(original)
    qtbot.addWidget(dialog)
    assert not dialog.estimate_foreground.isChecked()
    dialog.estimate_foreground.setChecked(True)
    selected = dialog.selected_recipe()
    assert selected.foreground_color == "estimated"
    assert selected.mode == "neural_onnx"
    reopened = AlphaEdgeSettingsDialog(selected)
    qtbot.addWidget(reopened)
    assert reopened.estimate_foreground.isChecked()


def test_dialog_sets_temporal_smoothing(qtbot):
    original = AlphaExtractionRecipe(mode="birefnet_onnx")
    dialog = AlphaEdgeSettingsDialog(original)
    qtbot.addWidget(dialog)
    assert dialog.temporal_smoothing.currentData() == "off"
    dialog.temporal_smoothing.setCurrentIndex(dialog.temporal_smoothing.findData("strong"))
    selected = dialog.selected_recipe()
    assert selected.temporal_smoothing == "strong"
    assert selected.mode == "birefnet_onnx"
    reopened = AlphaEdgeSettingsDialog(selected)
    qtbot.addWidget(reopened)
    assert reopened.temporal_smoothing.currentData() == "strong"


def test_preset_fills_recommended_settings_and_keeps_mode(qtbot):
    original = AlphaExtractionRecipe(mode="birefnet_onnx", matting_refinement_strength=0.4)
    dialog = AlphaEdgeSettingsDialog(original, hr_model=True)
    qtbot.addWidget(dialog)
    assert dialog.preset.currentData() == ""
    dialog.preset.setCurrentIndex(dialog.preset.findData("flying_hair"))
    selected = dialog.selected_recipe()
    assert selected.mode == "birefnet_onnx"
    assert selected.matting_unknown_radius == 48
    assert selected.matting_refinement_strength == 1.0
    assert selected.foreground_color == "estimated"
    assert selected.temporal_smoothing == "standard"
    assert dialog.preset.currentData() == "flying_hair"
    dialog.preset.setCurrentIndex(dialog.preset.findData("motion"))
    assert dialog.selected_recipe().matting_unknown_radius == 8
    assert dialog.selected_recipe().temporal_smoothing == "standard"
    assert dialog.preset.currentData() == "motion"
    dialog.unknown_radius.setValue(30)  # manual edit returns the preset to Custom
    assert dialog.preset.currentData() == ""
    assert dialog.selected_recipe().matting_unknown_radius == 30


def test_screen_preset_without_hr_model_keeps_source_colour(qtbot):
    dialog = AlphaEdgeSettingsDialog(AlphaExtractionRecipe(mode="birefnet_onnx"), hr_model=False)
    qtbot.addWidget(dialog)
    dialog.preset.setCurrentIndex(dialog.preset.findData("screen"))
    assert dialog.selected_recipe().foreground_color == "source"


def test_dialog_does_not_round_untouched_recipe_strength(qtbot):
    original = AlphaExtractionRecipe(
        mode="color_affinity", matting_refinement_strength=0.333333
    )
    dialog = AlphaEdgeSettingsDialog(original)
    qtbot.addWidget(dialog)
    assert dialog.refinement_strength.value() == 0.33
    assert dialog.selected_recipe() == original


def test_advanced_matte_edge_settings_save_and_reopen(tmp_path, qtbot, monkeypatch):
    window = _workspace(tmp_path, qtbot)
    controller = window.controller
    try:
        assert controller.import_media(_png_sequence(tmp_path))
        assert controller.update_artist_guidance([], None)
        combo = window.alpha_extraction_mode
        combo.setCurrentIndex(combo.findData("color_affinity"))
        window._sync_advanced_menu()
        assert window._alpha_edge_settings_action.isEnabled()

        def edit_and_accept(dialog):
            dialog.unknown_radius.setValue(18)
            dialog.refinement_strength.setValue(0.4)
            dialog.preserve_known.setChecked(False)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(AlphaEdgeSettingsDialog, "exec", edit_and_accept)
        window._alpha_edge_settings_action.trigger()
        assert controller.alpha_extraction_recipe.matting_unknown_radius == 18
        assert controller.alpha_extraction_recipe.matting_refinement_strength == 0.4
        assert not controller.alpha_extraction_recipe.matting_preserve_known_regions
        assert "saved" in window.statusBar().currentMessage()

        package_path = controller.package_path
        assert controller.open_project(package_path)
        assert controller.alpha_extraction_recipe.matting_unknown_radius == 18
        assert controller.alpha_extraction_recipe.matting_refinement_strength == 0.4
        assert not controller.alpha_extraction_recipe.matting_preserve_known_regions
    finally:
        assert controller.shutdown()


def test_matte_edge_settings_cancel_and_mask_refine_guard(tmp_path, qtbot, monkeypatch):
    window = _workspace(tmp_path, qtbot)
    controller = window.controller
    try:
        window._sync_advanced_menu()
        assert not window._alpha_edge_settings_action.isEnabled()
        combo = window.alpha_extraction_mode
        combo.setCurrentIndex(combo.findData("color_affinity"))
        original = controller.alpha_extraction_recipe

        def edit_and_cancel(dialog):
            dialog.unknown_radius.setValue(33)
            return QDialog.DialogCode.Rejected

        monkeypatch.setattr(AlphaEdgeSettingsDialog, "exec", edit_and_cancel)
        window._request_alpha_edge_settings()
        assert controller.alpha_extraction_recipe == original
    finally:
        assert controller.shutdown()


def test_ui_refinement_strength_reaches_extraction_engine(tmp_path, qtbot, monkeypatch):
    window = _workspace(tmp_path, qtbot)
    controller = window.controller
    try:
        combo = window.alpha_extraction_mode
        combo.setCurrentIndex(combo.findData("color_affinity"))

        def set_zero_strength(dialog):
            dialog.refinement_strength.setValue(0.0)
            return QDialog.DialogCode.Accepted

        monkeypatch.setattr(AlphaEdgeSettingsDialog, "exec", set_zero_strength)
        window._request_alpha_edge_settings()

        rgb = np.full((40, 40, 3), 35, np.uint8)
        rgb[9:31, 9:31] = 210
        mask = np.zeros((40, 40), np.uint8)
        mask[10:30, 10:30] = 255
        result = controller._background_removal().extract_frame(
            FrameExtractionInput(0, rgb, mask),
            provider_options=recipe_options(controller.alpha_extraction_recipe),
        )
        np.testing.assert_array_equal(result.rgba[:, :, 3], mask)
    finally:
        assert controller.shutdown()


def test_research_prior_hidden_unless_opted_in(qtbot, monkeypatch) -> None:
    monkeypatch.delenv("NOVA_ENABLE_RESEARCH_MODELS", raising=False)
    dialog = AlphaEdgeSettingsDialog(AlphaExtractionRecipe(mode="birefnet_onnx"), hr_model=True)
    qtbot.addWidget(dialog)
    assert dialog.research_prior is None
    assert dialog.selected_recipe().research_prior == "off"


def test_research_prior_selectable_when_opted_in(qtbot, monkeypatch) -> None:
    monkeypatch.setenv("NOVA_ENABLE_RESEARCH_MODELS", "1")
    dialog = AlphaEdgeSettingsDialog(AlphaExtractionRecipe(mode="birefnet_onnx"), hr_model=True)
    qtbot.addWidget(dialog)
    assert dialog.research_prior is not None
    assert "research only" in dialog.research_prior.itemText(1)
    dialog.research_prior.setCurrentIndex(dialog.research_prior.findData("matanyone2"))
    assert dialog.selected_recipe().research_prior == "matanyone2"


def test_existing_research_prior_is_kept_without_opt_in(qtbot, monkeypatch) -> None:
    monkeypatch.delenv("NOVA_ENABLE_RESEARCH_MODELS", raising=False)
    recipe = AlphaExtractionRecipe(mode="birefnet_onnx", research_prior="zim")
    dialog = AlphaEdgeSettingsDialog(recipe, hr_model=True)
    qtbot.addWidget(dialog)
    assert dialog.selected_recipe().research_prior == "zim"


def test_dialog_inference_choice_and_check(qtbot, monkeypatch):
    for key in ("NOVA_BIREFNET_RUNTIME", "NOVA_COMFYUI_BIREFNET_SIZE",
                "NOVA_COMFYUI_MASK_BITS", "NOVA_COMFYUI_BIREFNET_RESAMPLE"):
        monkeypatch.delenv(key, raising=False)
    seen: list[dict[str, str]] = []

    def probe(environ):
        seen.append(environ)
        return "available", "BiRefNet via ComfyUI ready (m on mps)"

    dialog = AlphaEdgeSettingsDialog(
        AlphaExtractionRecipe(mode="birefnet_onnx"), runtime_probe=probe
    )
    qtbot.addWidget(dialog)
    assert dialog.runtime.currentData() == "onnx"
    assert dialog.selected_runtime() is None  # unchanged
    dialog.runtime.setCurrentIndex(dialog.runtime.findData("comfyui_fast"))
    dialog.runtime_check.click()
    assert seen and seen[0]["NOVA_COMFYUI_BIREFNET_RESAMPLE"] == "nova"
    assert dialog.runtime_status.text().startswith("Ready: ")
    assert dialog.selected_runtime() == "comfyui_fast"


def test_dialog_inference_locked_when_set_by_environment(qtbot, monkeypatch):
    monkeypatch.setenv("NOVA_BIREFNET_RUNTIME", "comfyui")
    monkeypatch.setenv("NOVA_COMFYUI_BIREFNET_SIZE", "1024")
    dialog = AlphaEdgeSettingsDialog(AlphaExtractionRecipe(mode="birefnet_onnx"))
    qtbot.addWidget(dialog)
    assert not dialog.runtime.isEnabled()
    assert dialog.selected_runtime() is None
    assert "environment" in dialog.runtime_status.text()


def test_controller_switches_and_saves_runtime(qtbot, monkeypatch, tmp_path):
    import os

    from nova_layer.app import inference_runtime
    from nova_layer.app.project_controller import ProjectController

    for key in inference_runtime.COMFYUI_FAST_ENV:
        monkeypatch.delenv(key, raising=False)
    settings = tmp_path / "settings.json"
    monkeypatch.setattr(inference_runtime, "settings_path", lambda: settings)
    controller = ProjectController()
    assert controller.set_matting_runtime("comfyui_fast")
    assert os.environ["NOVA_BIREFNET_RUNTIME"] == "comfyui"
    assert inference_runtime.saved_matting_runtime(settings) == "comfyui_fast"
    assert controller.set_matting_runtime("onnx")
    assert "NOVA_BIREFNET_RUNTIME" not in os.environ
    assert inference_runtime.saved_matting_runtime(settings) == "onnx"


def test_dialog_analyze_shot_recommends_and_applies(qtbot):
    from nova_layer.app.shot_analysis import ShotFeatures, recommend

    features = ShotFeatures(
        screen="none", screen_coverage=0.01, subject_fraction=0.2, crop_to_model_scale=1.2,
        edge_detail=3.4, motion_shift=0.008, motion_iou=0.97, frames=6,
    )
    dialog = AlphaEdgeSettingsDialog(
        AlphaExtractionRecipe(mode="birefnet_onnx"), shot_analyzer=lambda: recommend(features)
    )
    qtbot.addWidget(dialog)
    assert not dialog.apply_recommendations_button.isEnabled()
    dialog.analyze_button.click()
    assert "Input resize: bicubic" in dialog.analysis_text.text()
    assert dialog.selected_recipe().matting_input_resample == "bilinear"  # not applied yet
    dialog.apply_recommendations_button.click()
    selected = dialog.selected_recipe()
    assert selected.matting_input_resample == "bicubic"
    assert selected.matting_unknown_radius == 8
    assert dialog.preset.currentData() == ""  # Custom
    assert "Save to keep" in dialog.analysis_text.text()


def test_dialog_analyze_shot_reports_failure(qtbot):
    def failing():
        raise ValueError("Accept or propagate a subject mask first")

    dialog = AlphaEdgeSettingsDialog(
        AlphaExtractionRecipe(mode="birefnet_onnx"), shot_analyzer=failing
    )
    qtbot.addWidget(dialog)
    dialog.analyze_button.click()
    assert dialog.analysis_text.text().startswith("Analysis failed")
    assert not dialog.apply_recommendations_button.isEnabled()


def test_dialog_sets_per_person_subjects(qtbot):
    original = AlphaExtractionRecipe(mode="birefnet_onnx")
    dialog = AlphaEdgeSettingsDialog(original)
    qtbot.addWidget(dialog)
    assert dialog.subjects.currentData() == "together"
    dialog.subjects.setCurrentIndex(dialog.subjects.findData("per_person"))
    selected = dialog.selected_recipe()
    assert selected.matting_subjects == "per_person"
    assert selected.mode == "birefnet_onnx"
    reopened = AlphaEdgeSettingsDialog(selected)
    qtbot.addWidget(reopened)
    assert reopened.subjects.currentData() == "per_person"
