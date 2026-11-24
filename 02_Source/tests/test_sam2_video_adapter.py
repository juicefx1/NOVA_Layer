from pathlib import Path

import numpy as np

from nova_layer.adapters.capabilities.sam2_video import Sam2VideoPropagationCapability
from nova_layer.ports.capabilities import VideoFrame


class FakeTensor:
    def __init__(self, value: np.ndarray) -> None:
        self.value = value

    def cpu(self) -> "FakeTensor":
        return self

    def numpy(self) -> np.ndarray:
        return self.value


class FakeVideoPredictor:
    def __init__(self) -> None:
        self.master_index: int | None = None
        self.reverse_calls: list[bool] = []
        self.added_masks: dict[int, np.ndarray] = {}

    def init_state(self, video_path: str, **kwargs: object) -> object:
        assert len(list(Path(video_path).glob("*.jpg"))) == 5
        assert kwargs["offload_video_to_cpu"] is True
        return {}

    def add_new_mask(self, state: object, frame_idx: int, obj_id: int, mask: np.ndarray) -> object:
        del state, obj_id
        self.master_index = frame_idx
        self.added_masks[frame_idx] = mask.copy()
        assert mask.shape == (6, 8)
        return None

    def propagate_in_video(
        self, state: object, *, start_frame_idx: int, reverse: bool, **kwargs: object
    ) -> object:
        del state, kwargs
        assert start_frame_idx == 2
        self.reverse_calls.append(reverse)
        indices = range(2, -1, -1) if reverse else range(2, 5)
        for index in indices:
            logits = np.full((1, 1, 6, 8), 2.0 if index % 2 else -2.0, dtype=np.float32)
            yield index, [1], FakeTensor(logits)


class JumpingVideoPredictor(FakeVideoPredictor):
    def propagate_in_video(
        self, state: object, *, start_frame_idx: int, reverse: bool, **kwargs: object
    ) -> object:
        del state, kwargs
        assert start_frame_idx == 2
        indices = range(2, -1, -1) if reverse else range(2, 5)
        for index in indices:
            mask = np.zeros((6, 8), dtype=np.bool_)
            if index < 3:
                mask[1:4, 1:3] = True
            else:
                mask[1:4, 5:7] = True
            logits = np.where(mask, 8.0, -8.0).astype(np.float32)[None, None]
            yield index, [1], FakeTensor(logits)


def test_sam2_video_adapter_tracks_forward_and_backward_targets() -> None:
    predictor = FakeVideoPredictor()
    adapter = Sam2VideoPropagationCapability(Path("unused.pt"), predictor=predictor)
    frames = [
        VideoFrame(frame_number=number, image=np.zeros((6, 8, 3), dtype=np.uint8))
        for number in range(10, 15)
    ]

    results = adapter.propagate(
        master_frame=12,
        target_frames=[10, 14],
        reference_mask="master.png",
        reference_mask_data=np.full((6, 8), 255, dtype=np.uint8),
        frames=frames,
    )

    assert [item.frame_number for item in results] == [10, 11, 13, 14]
    assert [item.frame_number for item in results if item.is_validation_target] == [10, 14]
    assert predictor.master_index == 2
    assert predictor.reverse_calls == [False, True]
    assert all(item.provenance.device == "mps" for item in results)
    assert all(item.provenance.settings["model_postprocessing"] is True for item in results)


def test_sam2_video_adapter_can_disable_model_postprocessing() -> None:
    adapter = Sam2VideoPropagationCapability(
        Path("unused.pt"),
        predictor=FakeVideoPredictor(),
        apply_postprocessing=False,
    )

    assert adapter.provenance.settings["model_postprocessing"] is False


def test_sam2_video_adapter_conditions_on_multiple_correction_keyframes() -> None:
    predictor = FakeVideoPredictor()
    adapter = Sam2VideoPropagationCapability(Path("unused.pt"), predictor=predictor)
    frames = [
        VideoFrame(frame_number=number, image=np.zeros((6, 8, 3), dtype=np.uint8))
        for number in range(10, 15)
    ]
    correction = np.zeros((6, 8), dtype=np.uint8)
    correction[1:3, 2:5] = 255

    adapter.propagate_with_corrections(
        master_frame=12,
        target_frames=[10, 14],
        reference_mask="master.png",
        reference_mask_data=np.full((6, 8), 255, dtype=np.uint8),
        frames=frames,
        correction_masks={10: correction, 14: correction},
    )

    assert set(predictor.added_masks) == {0, 2, 4}
    assert np.array_equal(predictor.added_masks[0], correction > 0)
    assert np.array_equal(predictor.added_masks[4], correction > 0)
    assert predictor.reverse_calls == [False, True]


def test_sam2_video_adapter_marks_same_area_identity_jump_for_review() -> None:
    adapter = Sam2VideoPropagationCapability(
        Path("unused.pt"), predictor=JumpingVideoPredictor()
    )
    frames = [
        VideoFrame(frame_number=number, image=np.zeros((6, 8, 3), dtype=np.uint8))
        for number in range(10, 15)
    ]
    reference = np.zeros((6, 8), dtype=np.uint8)
    reference[1:4, 1:3] = 255

    results = adapter.propagate(
        master_frame=12, target_frames=[13], reference_mask="master.png",
        reference_mask_data=reference, frames=frames,
    )

    jumped = next(result for result in results if result.frame_number == 13)
    assert jumped.visible
    assert jumped.area_ratio == 1.0
    assert jumped.confidence <= 0.40
    assert jumped.provenance.settings["transition_mask_iou"] == 0.0


class MotionHookPredictor(FakeVideoPredictor):
    """Stands in for MotionAwareSam2VideoPredictor: records the attached selector."""

    def __init__(self) -> None:
        super().__init__()
        self.nova_motion_selector = None
        self.selectors: list[object] = []

    def propagate_in_video(
        self, state: object, *, start_frame_idx: int, reverse: bool, **kwargs: object
    ) -> object:
        del state, kwargs
        selector = self.nova_motion_selector
        assert selector is not None
        self.selectors.append(selector)
        indices = range(start_frame_idx, -1, -1) if reverse else range(start_frame_idx, 5)
        for index in indices:
            if index != start_frame_idx and not reverse and index == 4:
                # Simulate a tracked frame where motion overrides SAM's best score.
                selector._stable = selector.stable_frames_required
                selector.choose(
                    np.array([0.8, 0.82]),
                    [(0.0, 0.0, 1.0, 1.0), (0.9, 0.9, 1.0, 1.0)],
                )
            logits = np.full((1, 1, 6, 8), 2.0, dtype=np.float32)
            yield index, [1], FakeTensor(logits)


def _frames() -> list[VideoFrame]:
    return [
        VideoFrame(frame_number=number, image=np.zeros((6, 8, 3), dtype=np.uint8))
        for number in range(10, 15)
    ]


def test_motion_aware_selector_is_attached_per_direction_and_recorded(monkeypatch) -> None:
    monkeypatch.delenv("NOVA_SAM2_TRACKING_SELECTION", raising=False)
    predictor = MotionHookPredictor()
    adapter = Sam2VideoPropagationCapability(Path("unused.pt"), predictor=predictor)
    correction = np.zeros((6, 8), dtype=np.uint8)
    correction[1:3, 2:5] = 255

    results = adapter.propagate_with_corrections(
        master_frame=12,
        target_frames=[10, 14],
        reference_mask="master.png",
        reference_mask_data=np.full((6, 8), 255, dtype=np.uint8),
        frames=_frames(),
        correction_masks={13: correction},
    )

    assert len(predictor.selectors) == 2
    assert predictor.selectors[0] is not predictor.selectors[1]
    assert predictor.nova_motion_selector is None
    forward = predictor.selectors[0]
    # Anchored at reset, again when the Master frame is yielded, and at correction 13.
    assert forward.stats.resets == 3
    overrides = {r.frame_number: r.provenance.settings["motion_override"] for r in results}
    assert overrides == {10: False, 11: False, 13: False, 14: True}
    assert {r.provenance.settings["tracking_selection"] for r in results} == {
        "motion_aware_kalman_v1"
    }


def test_tracking_selection_can_be_disabled(monkeypatch) -> None:
    monkeypatch.setenv("NOVA_SAM2_TRACKING_SELECTION", "sam2")
    predictor = FakeVideoPredictor()
    adapter = Sam2VideoPropagationCapability(Path("unused.pt"), predictor=predictor)
    assert adapter.provenance.settings["tracking_selection"] == "sam2_best_predicted_iou"
    monkeypatch.setenv("NOVA_SAM2_TRACKING_SELECTION", "bogus")
    try:
        Sam2VideoPropagationCapability(Path("unused.pt"), predictor=predictor)
    except ValueError as error:
        assert "Tracking selection" in str(error)
    else:  # pragma: no cover
        raise AssertionError("invalid tracking selection accepted")
