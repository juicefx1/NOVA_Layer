from pathlib import Path

import numpy as np
import pytest

from nova_layer.adapters.capabilities.sam2_image import (
    Sam2ImageSegmentationCapability,
    Sam2UnavailableError,
)
from nova_layer.domain.models import BoundingRegion, GuidancePoint
from nova_layer.ports.capabilities import SegmentationCandidateSet


class RecordingPredictor:
    def __init__(self) -> None:
        self.image: np.ndarray | None = None
        self.arguments: dict[str, object] = {}
        self.set_image_calls = 0

    def set_image(self, image: np.ndarray) -> None:
        self.image = image
        self.set_image_calls += 1

    def predict(self, **kwargs: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.arguments = kwargs
        masks = np.zeros((3, 8, 10), dtype=np.bool_)
        masks[0, 0, 0] = True
        masks[1, 2:6, 3:8] = True
        masks[2, 7, 9] = True
        return masks, np.asarray([0.2, 0.9, 0.4], dtype=np.float32), np.zeros((3, 1))


class MalformedPredictor(RecordingPredictor):
    def __init__(self, prediction: object) -> None:
        super().__init__()
        self.prediction = prediction

    def predict(self, **kwargs: object) -> object:
        self.arguments = kwargs
        return self.prediction


def test_sam2_adapter_maps_normalized_guidance_and_selects_best_mask() -> None:
    predictor = RecordingPredictor()
    adapter = Sam2ImageSegmentationCapability(Path("unused.pt"), predictor=predictor, device="mps")

    result = adapter.predict(
        frame_number=12,
        image=np.zeros((8, 10, 3), dtype=np.uint8),
        width=10,
        height=8,
        points=[
            GuidancePoint(x=0.5, y=0.25, polarity="positive"),
            GuidancePoint(x=0.2, y=0.75, polarity="negative"),
        ],
        bounding_region=BoundingRegion(x=0.1, y=0.25, width=0.6, height=0.5),
    )

    np.testing.assert_array_equal(
        predictor.arguments["point_coords"], np.asarray([[5.0, 2.0], [2.0, 6.0]])
    )
    np.testing.assert_array_equal(predictor.arguments["point_labels"], np.asarray([1, 0]))
    np.testing.assert_array_equal(predictor.arguments["box"], np.asarray([1.0, 2.0, 7.0, 6.0]))
    assert result.confidence == np.float32(0.9)
    assert result.mask.dtype == np.uint8
    assert result.mask.sum() == 20 * 255
    assert result.mask_reference == "masks/hypothesis_000012.png"
    assert result.provenance.model_identifier == "unused"
    assert result.provenance.settings["model_postprocessing"] is True
    assert result.provenance.settings["embedding_cache_hit"] is False


def test_sam2_adapter_returns_all_candidates_in_runtime_order() -> None:
    adapter = Sam2ImageSegmentationCapability(
        Path("unused.pt"), predictor=RecordingPredictor(), device="mps"
    )

    result = adapter.predict_candidates(
        frame_number=12,
        image=np.zeros((8, 10, 3), dtype=np.uint8),
        width=10,
        height=8,
        points=[GuidancePoint(x=0.5, y=0.25, polarity="positive")],
        bounding_region=None,
    )

    assert isinstance(result, SegmentationCandidateSet)
    assert tuple(candidate.runtime_index for candidate in result.candidates) == (0, 1, 2)
    assert tuple(candidate.confidence for candidate in result.candidates) == pytest.approx(
        (0.2, 0.9, 0.4)
    )
    assert tuple(int(candidate.mask.sum()) for candidate in result.candidates) == (
        255,
        20 * 255,
        255,
    )
    assert result.score_selected_index == 1
    assert result.score_selection_reason == "highest_model_score"
    assert result.score_selected_candidate is result.candidates[1]
    assert result.provenance.settings["embedding_cache_hit"] is False


def test_segmentation_candidate_set_rejects_empty_candidates() -> None:
    adapter = Sam2ImageSegmentationCapability(Path("unused.pt"), predictor=RecordingPredictor())

    with pytest.raises(ValueError, match="at least one candidate"):
        SegmentationCandidateSet(
            candidates=(),
            provenance=adapter.provenance,
            score_selected_index=0,
            score_selection_reason="highest_model_score",
        )


def test_sam2_adapter_reuses_embedding_only_for_identical_frame() -> None:
    predictor = RecordingPredictor()
    adapter = Sam2ImageSegmentationCapability(Path("unused.pt"), predictor=predictor)
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    arguments = {
        "frame_number": 4,
        "image": image,
        "width": 10,
        "height": 8,
        "points": [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        "bounding_region": None,
    }

    first = adapter.predict(**arguments)  # type: ignore[arg-type]
    second = adapter.predict(**arguments)  # type: ignore[arg-type]
    changed = image.copy()
    changed[0, 0] = 255
    adapter.predict(**(arguments | {"image": changed}))  # type: ignore[arg-type]

    assert first.provenance.settings["embedding_cache_hit"] is False
    assert second.provenance.settings["embedding_cache_hit"] is True
    assert predictor.set_image_calls == 2


def test_sam2_adapter_reports_missing_checkpoint() -> None:
    adapter = Sam2ImageSegmentationCapability(Path("missing.pt"))

    try:
        adapter.predict(
            frame_number=0,
            image=np.zeros((8, 10, 3), dtype=np.uint8),
            width=10,
            height=8,
            points=[GuidancePoint(x=0.5, y=0.5, polarity="positive")],
            bounding_region=None,
        )
    except Sam2UnavailableError as exc:
        assert "checkpoint not found" in str(exc)
    else:
        raise AssertionError("missing checkpoint should fail explicitly")


def test_sam2_adapter_can_disable_model_postprocessing() -> None:
    adapter = Sam2ImageSegmentationCapability(
        Path("unused.pt"),
        predictor=RecordingPredictor(),
        apply_postprocessing=False,
    )

    assert adapter.provenance.settings["model_postprocessing"] is False


@pytest.mark.parametrize(
    ("prediction", "message"),
    [
        (
            (
                np.zeros((0, 8, 10), dtype=np.bool_),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 1), dtype=np.float32),
            ),
            "no candidate masks",
        ),
        (
            (
                np.zeros((2, 8, 10), dtype=np.bool_),
                np.zeros((1,), dtype=np.float32),
                np.zeros((2, 1), dtype=np.float32),
            ),
            "length mismatch",
        ),
        (
            (
                np.zeros((1, 7, 10), dtype=np.bool_),
                np.zeros((1,), dtype=np.float32),
                np.zeros((1, 1), dtype=np.float32),
            ),
            "declared frame dimensions",
        ),
        (
            (
                np.zeros((1, 8, 10), dtype=np.bool_),
                np.asarray([np.nan], dtype=np.float32),
                np.zeros((1, 1), dtype=np.float32),
            ),
            "must all be finite",
        ),
        (
            (
                np.full((1, 8, 10), "not-a-mask", dtype=object),
                np.ones((1,), dtype=np.float32),
                np.zeros((1, 1), dtype=np.float32),
            ),
            "non-numeric candidate masks",
        ),
        ((np.zeros((1, 8, 10), dtype=np.bool_), np.ones((1,), dtype=np.float32)), "three-item"),
    ],
)
def test_sam2_adapter_rejects_malformed_runtime_output(prediction: object, message: str) -> None:
    adapter = Sam2ImageSegmentationCapability(
        Path("unused.pt"),
        predictor=MalformedPredictor(prediction),  # type: ignore[arg-type]
    )

    with pytest.raises(ValueError, match=message):
        adapter.predict_candidates(
            frame_number=0,
            image=np.zeros((8, 10, 3), dtype=np.uint8),
            width=10,
            height=8,
            points=[GuidancePoint(x=0.5, y=0.5, polarity="positive")],
            bounding_region=None,
        )
