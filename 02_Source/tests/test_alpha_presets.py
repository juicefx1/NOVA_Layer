from __future__ import annotations

import pytest

from nova_layer.app import alpha_presets
from nova_layer.app.alpha_presets import PRESET_KEYS, apply_alpha_preset
from nova_layer.domain.models import AlphaExtractionRecipe


def test_presets_keep_mode_and_set_edge_settings() -> None:
    base = AlphaExtractionRecipe(mode="birefnet_onnx", matting_refinement_strength=0.4)
    hair = apply_alpha_preset(base, "hair", hr_model=False)
    assert hair.mode == "birefnet_onnx"
    assert hair.matting_unknown_radius == 8  # narrow since the 2026-11-29 preset validation
    assert hair.matting_refinement_strength == 1.0
    assert hair.foreground_color == "estimated"
    assert hair.temporal_smoothing == "off"


@pytest.mark.parametrize(("hr_model", "expected"), [(True, "estimated"), (False, "source")])
def test_screen_and_motion_edge_colour_depend_on_model(hr_model: bool, expected: str) -> None:
    base = AlphaExtractionRecipe(mode="birefnet_onnx")
    assert apply_alpha_preset(base, "screen", hr_model=hr_model).foreground_color == expected
    screen = apply_alpha_preset(base, "screen", hr_model=hr_model)
    assert screen.matting_unknown_radius == 48
    motion = apply_alpha_preset(base, "motion", hr_model=hr_model)
    assert motion.foreground_color == expected
    assert motion.matting_unknown_radius == 8  # narrow since the 2026-11-29 motion benchmarks
    flying = apply_alpha_preset(base, "flying_hair", hr_model=hr_model)
    assert flying.foreground_color == expected
    assert flying.matting_unknown_radius == 48
    assert flying.temporal_smoothing == "standard"
    assert motion.temporal_smoothing == "standard"


def test_default_preset_restores_defaults_and_unknown_is_rejected() -> None:
    custom = AlphaExtractionRecipe(
        mode="neural_onnx", matting_unknown_radius=40, foreground_color="estimated",
        temporal_smoothing="strong",
    )
    reset = apply_alpha_preset(custom, "default", hr_model=True)
    assert reset == AlphaExtractionRecipe(mode="neural_onnx")
    assert set(PRESET_KEYS) == {"hair", "screen", "motion", "flying_hair", "default"}
    with pytest.raises(ValueError):
        apply_alpha_preset(custom, "cinematic", hr_model=True)


def test_hr_detection_uses_resolved_model_name(monkeypatch, tmp_path) -> None:
    from nova_layer.object_workflow.adapters import birefnet_matting

    for name in (birefnet_matting.HR_MODEL_FILENAME, birefnet_matting.HR2K_MODEL_FILENAME):
        monkeypatch.setattr(birefnet_matting, "resolve_birefnet_model",
                            lambda name=name: tmp_path / name)
        assert alpha_presets.hr_matting_model_installed()
    monkeypatch.setattr(birefnet_matting, "resolve_birefnet_model", lambda: tmp_path / "x.onnx")
    assert not alpha_presets.hr_matting_model_installed()
    monkeypatch.setattr(birefnet_matting, "resolve_birefnet_model", lambda: None)
    assert not alpha_presets.hr_matting_model_installed()
