"""Temporal smoothing inside the headless clip service (one-frame-delayed staging)."""

from __future__ import annotations

from threading import Event
from typing import Any

import numpy as np
import pytest

from nova_layer import temporal_smoothing
from nova_layer.app.alpha_clip_service import AlphaClipRequest, extract_alpha_clip
from nova_layer.app.alpha_extraction import recipe_options
from nova_layer.app.video_extraction_service import (
    FrameExtractionInput,
    FrameExtractionOutput,
    VideoExtractionError,
)
from nova_layer.domain.models import AlphaExtractionRecipe
from nova_layer.temporal_stability import TemporalStabilityError

H, W = 12, 16


def zero_flow(curr: np.ndarray, other: np.ndarray) -> np.ndarray:
    return np.zeros((*curr.shape, 2), dtype=np.float32)


@pytest.fixture(autouse=True)
def _offline_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(temporal_smoothing.FLOW_METHODS, "dis", lambda: zero_flow)


class FlickerExtractor:
    """Alpha 0.5 +/- 0.04 alternating per frame; RGB fixed at (200, 10, 20)."""

    def extract_frame(
        self, item: FrameExtractionInput, *, should_cancel: Any = None,
        provider_options: dict[str, Any] | None = None,
    ) -> FrameExtractionOutput:
        rgba = np.zeros((H, W, 4), np.uint8)
        rgba[..., :3] = (200, 10, 20)
        rgba[..., 3] = 138 if item.frame_number % 2 else 117
        return FrameExtractionOutput(
            item.frame_number, rgba,
            {"algorithm": "test", "provider_id": "test.flicker", "provider_version": "1"},
        )


def run(setting: str, frames: int = 6) -> tuple[Any, dict[int, np.ndarray], list[int]]:
    staged: dict[int, np.ndarray] = {}
    order: list[int] = []

    def stage(output: FrameExtractionOutput) -> str:
        staged[output.frame_number] = output.rgba.copy()
        order.append(output.frame_number)
        return f"frame_{output.frame_number:06d}.png"

    recipe = AlphaExtractionRecipe(mode="color_affinity", temporal_smoothing=setting)
    request = AlphaClipRequest(
        10, 10 + frames - 1, tuple((10 + i, f"mask{i}") for i in range(frames)), recipe,
    )
    result = extract_alpha_clip(
        request, FlickerExtractor(),
        read_frame=lambda _: np.full((H, W, 3), 128, np.uint8),
        read_mask=lambda _: np.full((H, W), 255, np.uint8),
        stage_frame=stage,
        should_cancel=Event().is_set,
        report_progress=lambda *_: None,
    )
    return result, staged, order


def flicker(staged: dict[int, np.ndarray]) -> float:
    alphas = [staged[n][..., 3].astype(float) for n in sorted(staged)]
    return float(np.mean([np.abs(b - a).mean() for a, b in zip(alphas, alphas[1:], strict=False)]))


def test_off_is_unchanged() -> None:
    result, staged, order = run("off")
    assert order == list(range(10, 16))
    assert "temporal_smoothing" not in result.diagnostics
    assert result.alpha_extraction.recipe.temporal_smoothing == "off"
    assert {int(staged[n][0, 0, 3]) for n in staged} == {117, 138}


@pytest.mark.parametrize("setting", ["standard", "strong"])
def test_smoothing_reduces_flicker_and_keeps_order_rgb_and_provenance(setting: str) -> None:
    _, raw, _ = run("off")
    result, staged, order = run(setting)
    assert order == list(range(10, 16))
    assert [f.frame_number for f in result.frames] == list(range(10, 16))
    assert [f.mask_reference for f in result.frames] == [f"mask{i}" for i in range(6)]
    assert flicker(staged) < 0.7 * flicker(raw)
    assert all((staged[n][..., :3] == (200, 10, 20)).all() for n in staged)
    assert result.alpha_extraction.recipe.temporal_smoothing == setting
    report = result.diagnostics["temporal_smoothing"]
    assert report["preset"] == setting and report["frames"] == 6
    assert report["max_change"] < 0.05


def test_single_frame_clip_is_staged() -> None:
    result, staged, _ = run("strong", frames=1)
    assert list(staged) == [10]
    assert int(staged[10][0, 0, 3]) == 117


def test_missing_flow_backend_fails_before_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable() -> Any:
        raise TemporalStabilityError("Optical flow needs OpenCV")

    monkeypatch.setitem(temporal_smoothing.FLOW_METHODS, "dis", unavailable)
    with pytest.raises(VideoExtractionError) as error:
        run("standard")
    assert error.value.code == "TEMPORAL_SMOOTHING_UNAVAILABLE"


def test_provider_options_do_not_carry_temporal_setting() -> None:
    recipe = AlphaExtractionRecipe(mode="color_affinity", temporal_smoothing="strong")
    options = recipe_options(recipe)
    assert "temporal_smoothing" not in options["extraction_settings"]
