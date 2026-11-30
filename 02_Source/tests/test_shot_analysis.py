"""Shot analysis features and recommendation rules (Qt-free, synthetic shots)."""

from __future__ import annotations

import numpy as np
import pytest

from nova_layer.app.shot_analysis import (
    RULES_VERSION,
    analyze_shot,
    apply_recommendations,
    recommend,
)
from nova_layer.domain.models import AlphaExtractionRecipe

H, W = 360, 480


def _disc(cx: float, cy: float, radius: float = 80.0) -> np.ndarray:
    yy, xx = np.mgrid[0:H, 0:W]
    return (xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2


def _frame(background: np.ndarray, mask: np.ndarray, hairy: bool = False) -> np.ndarray:
    rgb = background.copy()
    rgb[mask] = (150, 120, 105)  # skin-ish, opaque subject
    if hairy:  # thin dark strands crossing the boundary
        rng = np.random.default_rng(1)
        ys, xs = np.nonzero(mask ^ np.roll(mask, 1, axis=1))
        for y, x in zip(ys[::3], xs[::3], strict=False):
            length = int(rng.integers(6, 14))
            rgb[y, max(0, x - length): x + length] = (30, 25, 20)
    return rgb


def _screen(color: tuple[int, int, int]) -> np.ndarray:
    return np.full((H, W, 3), color, np.uint8)


def _natural() -> np.ndarray:
    rng = np.random.default_rng(0)
    base = rng.integers(90, 140, size=(H // 8, W // 8, 3)).astype(np.uint8)
    return np.kron(base, np.ones((8, 8, 1), np.uint8))  # blocky, neutral texture


def test_blue_screen_shot_gets_screen_preset_and_bilinear():
    mask = _disc(240, 180)
    samples = [(_frame(_screen((40, 90, 160)), mask), mask)] * 2
    features = analyze_shot(samples)
    assert features.screen == "blue" and features.screen_coverage > 0.9
    report = recommend(features)
    assert report.recommendation("edge_region").value == "8"
    assert report.recommendation("edge_colour").value == "estimated"
    assert report.recommendation("matting_input_resample").value == "bilinear"
    assert "steadier" in report.recommendation("edge_region").reason
    assert report.rules_version == RULES_VERSION
    assert any("blue screen" in item for item in report.scene)


def test_green_screen_is_detected():
    mask = _disc(240, 180)
    features = analyze_shot([(_frame(_screen((60, 170, 70)), mask), mask)])
    assert features.screen == "green"


def test_steady_subject_on_natural_background_gets_narrow_region_and_bicubic():
    mask = _disc(240, 180)
    frame = _frame(_natural(), mask, hairy=True)
    features = analyze_shot([(frame, mask), (frame, mask)])
    assert features.screen == "none"
    assert features.motion_shift == 0.0 and features.motion_iou == 1.0
    report = recommend(features)
    assert report.recommendation("edge_region").value == "8"
    assert report.recommendation("temporal_smoothing").value == "off"
    assert report.recommendation("edge_colour") is None
    assert report.recommendation("matting_input_resample").value == "bicubic"
    assert "fine edge detail" in report.scene


def test_fast_rigid_motion_keeps_narrow_region_with_smoothing():
    first, second = _disc(160, 180), _disc(260, 180)
    background = _natural()
    features = analyze_shot([
        (_frame(background, first), first), (_frame(background, second), second),
    ])
    assert features.motion_iou < 0.85
    assert features.deformation < 0.01  # same shape, only moved
    report = recommend(features)
    assert report.recommendation("edge_region").value == "8"
    assert "rigid motion" in report.recommendation("edge_region").reason
    assert report.recommendation("temporal_smoothing").value == "standard"
    assert report.recommendation("matting_input_resample").value == "bilinear"


def test_shape_change_keeps_narrow_region_and_offers_the_wide_one():
    # shot_rules_v6: 8 px everywhere; shape change only adds smoothing and a note about 48 px.
    yy, xx = np.mgrid[0:H, 0:W]
    round_mask = _disc(240, 180)
    stretched = ((xx - 240) / 120.0) ** 2 + ((yy - 180) / 60.0) ** 2 <= 1.0
    background = _natural()
    features = analyze_shot([
        (_frame(background, round_mask), round_mask),
        (_frame(background, stretched), stretched),
    ])
    assert features.deformation > 0.035
    report = recommend(features)
    assert report.recommendation("edge_region").value == "8"
    assert "Flying hair" in report.recommendation("edge_region").reason
    assert report.recommendation("temporal_smoothing").value == "standard"
    assert any("shape changes" in item for item in report.scene)
    assert report.rules_version == "shot_rules_v6"


def test_inference_recommendation_only_when_known():
    mask = _disc(240, 180)
    features = analyze_shot([(_frame(_natural(), mask), mask)])
    assert recommend(features).recommendation("inference") is None
    ready = recommend(features, comfyui_fast_available=True)
    assert ready.recommendation("inference").value == "comfyui_fast"


def test_apply_recommendations_changes_only_edge_settings():
    mask = _disc(240, 180)
    report = recommend(analyze_shot([(_frame(_screen((40, 90, 160)), mask), mask)]))
    birefnet = AlphaExtractionRecipe(
        mode="birefnet_onnx", matting_input_resample="bicubic", matting_unknown_radius=48
    )
    applied = apply_recommendations(birefnet, report, hr_model=True)
    assert applied.mode == "birefnet_onnx"
    assert applied.matting_unknown_radius == 8
    assert applied.foreground_color == "estimated"
    assert applied.matting_input_resample == "bilinear"
    lite = apply_recommendations(birefnet, report, hr_model=False)
    assert lite.foreground_color == "source"
    colour = apply_recommendations(
        AlphaExtractionRecipe(mode="color_affinity"), report, hr_model=True
    )
    assert colour.matting_input_resample == "bilinear"  # untouched default


def test_analysis_needs_a_mask():
    with pytest.raises(ValueError):
        analyze_shot([])
    empty = np.zeros((H, W), bool)
    with pytest.raises(ValueError):
        analyze_shot([(_natural(), empty)])


def test_motion_is_measured_only_between_consecutive_frames():
    first, later = _disc(160, 180), _disc(260, 180)
    background = _natural()
    samples = [(_frame(background, first), first), (_frame(background, later), later)]
    gap = analyze_shot(samples, frame_numbers=[10, 20])
    assert gap.motion_shift == 0.0 and gap.deformation == 0.0 and gap.motion_iou == 1.0
    neighbours = analyze_shot(samples, frame_numbers=[10, 11])
    assert neighbours.motion_iou < 0.85
    with pytest.raises(ValueError):
        analyze_shot(samples, frame_numbers=[10])
