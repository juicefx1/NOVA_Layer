import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from nova_layer import sam2_postprocessing_ab as ab
from nova_layer.domain.models import CapabilityProvenance
from nova_layer.ports.capabilities import (
    SegmentationCandidate,
    SegmentationCandidateSet,
    SegmentationResult,
)


class FakeSam2Adapter:
    def __init__(
        self,
        checkpoint: Path,
        *,
        model_config: str,
        device: str,
        apply_postprocessing: bool,
    ) -> None:
        self.apply_postprocessing = apply_postprocessing
        self._provenance = CapabilityProvenance(
            capability="interactive_segmentation",
            adapter="sam2.1_hiera_image",
            adapter_version="test-version",
            model_identifier=checkpoint.stem,
            device=device,
            settings={"model_postprocessing": apply_postprocessing},
        )

    @property
    def provenance(self) -> CapabilityProvenance:
        return self._provenance

    def predict(self, **kwargs: object) -> SegmentationResult:
        candidate_set = self.predict_candidates(**kwargs)
        selected = candidate_set.score_selected_candidate
        return SegmentationResult(
            mask_reference="unused.png",
            mask=selected.mask,
            confidence=selected.confidence,
            provenance=self.provenance,
        )

    def predict_candidates(self, **kwargs: object) -> SegmentationCandidateSet:
        image = kwargs["image"]
        assert isinstance(image, np.ndarray)
        xs = (0, 2, 3) if self.apply_postprocessing else (0, 1, 3)
        scores = (0.3, 0.9, 0.5) if self.apply_postprocessing else (0.2, 0.8, 0.4)
        candidates = []
        for index, (x, score) in enumerate(zip(xs, scores, strict=True)):
            mask = np.zeros(image.shape[:2], dtype=np.uint8)
            mask[1:3, x : x + 2] = 255
            candidates.append(
                SegmentationCandidate(
                    runtime_index=index,
                    mask=mask,
                    confidence=score,
                )
            )
        return SegmentationCandidateSet(
            candidates=tuple(candidates),
            provenance=self.provenance,
            score_selected_index=1,
            score_selection_reason="highest_model_score",
        )


def _inputs(tmp_path: Path) -> tuple[Path, Path]:
    source = tmp_path / "source.png"
    Image.fromarray(np.zeros((4, 5, 3), dtype=np.uint8)).save(source)
    checkpoint = tmp_path / "weights.pt"
    checkpoint.write_bytes(b"fake local weights")
    return source, checkpoint


def test_diagnostic_run_writes_artifacts_metrics_and_unique_directories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ab, "Sam2ImageSegmentationCapability", FakeSam2Adapter)
    source, checkpoint = _inputs(tmp_path)
    output = tmp_path / "runs"
    kwargs = {
        "source": source,
        "checkpoint": checkpoint,
        "output_dir": output,
        "frames": [0],
        "points": [(1.0, 2.0, "positive")],
        "box": (0.0, 0.0, 4.0, 3.0),
        "device": "cpu",
    }

    first = ab.run_comparison(**kwargs)  # type: ignore[arg-type]
    second = ab.run_comparison(**kwargs)  # type: ignore[arg-type]

    assert first != second
    assert not (first / "INCOMPLETE.txt").exists()
    report = json.loads((first / "comparison.json").read_text(encoding="utf-8"))
    assert report["schema_version"] == 2
    assert report["status"] == "complete"
    assert report["evaluation_scope"] == "diagnostic_only_no_human_ground_truth"
    assert "not accuracy" in report["metric_note"]
    assert report["model"]["checkpoint_sha256"].startswith("sha256:")
    assert report["source"]["sha256"].startswith("sha256:")
    assert report["parameters"]["frames"] == [0]
    assert report["parameters"]["points_pixels"] == [{"x": 1.0, "y": 2.0, "polarity": "positive"}]
    metrics = report["frames"][0]
    assert metrics["mask_agreement_iou"] == pytest.approx(1 / 3)
    assert metrics["off_area_pixels"] == metrics["on_area_pixels"] == 4
    assert metrics["changed_pixels"] == 4
    assert metrics["off_inference_seconds"] >= 0
    assert metrics["on_inference_seconds"] >= 0
    assert metrics["off_score_selected_index"] == 1
    assert metrics["on_score_selected_index"] == 1
    assert len(metrics["off_candidates"]) == 3
    assert len(metrics["on_candidates"]) == 3
    assert metrics["off_candidates"][1]["score_selected"] is True
    assert metrics["on_candidates"][1]["score_selected"] is True
    assert len(metrics["candidate_index_agreement"]) == 3
    for name in (
        "frame_000000_source.png",
        "frame_000000_off_mask.png",
        "frame_000000_on_mask.png",
        "frame_000000_off_candidate_00.png",
        "frame_000000_off_candidate_01.png",
        "frame_000000_off_candidate_02.png",
        "frame_000000_on_candidate_00.png",
        "frame_000000_on_candidate_01.png",
        "frame_000000_on_candidate_02.png",
        "contact_sheet.png",
        "candidate_contact_sheet.png",
    ):
        assert (first / name).is_file()
    with Image.open(first / "contact_sheet.png") as sheet:
        assert sheet.size == (15, 28)
    with Image.open(first / "candidate_contact_sheet.png") as sheet:
        assert sheet.size == (35, 36)


@pytest.mark.parametrize(
    ("frames", "points", "box", "message"),
    [
        ([1], [(1.0, 2.0, "positive")], None, "only supports"),
        ([0, 0], [(1.0, 2.0, "positive")], None, "unique"),
        ([0], [], None, "at least one"),
        ([0], [(5.0, 2.0, "positive")], None, "outside"),
        ([0], [], (0.0, 0.0, 5.0, 3.0), "must satisfy"),
    ],
)
def test_invalid_inputs_do_not_create_output(
    tmp_path: Path,
    frames: list[int],
    points: list[tuple[float, float, str]],
    box: tuple[float, float, float, float] | None,
    message: str,
) -> None:
    source, checkpoint = _inputs(tmp_path)
    output = tmp_path / "runs"
    with pytest.raises(ValueError, match=message):
        ab.run_comparison(
            source=source,
            checkpoint=checkpoint,
            output_dir=output,
            frames=frames,
            points=points,
            box=box,
        )
    assert not output.exists()


def test_incomplete_run_is_marked_if_prediction_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FailingAdapter(FakeSam2Adapter):
        def predict_candidates(self, **kwargs: object) -> SegmentationCandidateSet:
            if self.apply_postprocessing:
                raise RuntimeError("injected model failure")
            return super().predict_candidates(**kwargs)

    monkeypatch.setattr(ab, "Sam2ImageSegmentationCapability", FailingAdapter)
    source, checkpoint = _inputs(tmp_path)
    output = tmp_path / "runs"
    with pytest.raises(RuntimeError, match="injected model failure"):
        ab.run_comparison(
            source=source,
            checkpoint=checkpoint,
            output_dir=output,
            frames=[0],
            points=[(1.0, 2.0, "positive")],
            box=None,
        )
    runs = list(output.iterdir())
    assert len(runs) == 1
    assert (runs[0] / "INCOMPLETE.txt").is_file()
    assert not (runs[0] / "comparison.json").exists()


def test_video_uses_pyav_reader(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from nova_layer.adapters.media import pyav_reader

    source = tmp_path / "clip.mp4"
    source.write_bytes(b"input isn't decoded by this test")
    seen: list[int] = []

    def read_frame(self: object, path: Path, frame: int) -> np.ndarray:
        assert path == source
        seen.append(frame)
        return np.zeros((4, 5, 3), dtype=np.uint8)

    monkeypatch.setattr(pyav_reader.PyAvMediaReader, "read_frame", read_frame)
    assert ab._read_frame(source, 208).shape == (4, 5, 3)
    assert seen == [208]


def test_prompt_parser_rejects_nonfinite_and_malformed_coordinates() -> None:
    assert ab._point("2,3,negative") == (2.0, 3.0, "negative")
    assert ab._box("0,1,2,3") == (0.0, 1.0, 2.0, 3.0)
    with pytest.raises(Exception, match="finite"):
        ab._point("nan,3")
    with pytest.raises(Exception, match="box must"):
        ab._box("0,1,2")
