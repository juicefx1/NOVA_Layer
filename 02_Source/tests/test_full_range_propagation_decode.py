"""Focused tests: full-range propagation + efficient clip range decode."""

from __future__ import annotations

from pathlib import Path
from uuid import uuid4

import numpy as np
import pytest

from nova_layer.adapters.capabilities.mock import MockPropagationCapability
from nova_layer.adapters.media.pyav_reader import PyAvMediaReader
from nova_layer.app.frame_decode_service import FrameDecodeService
from nova_layer.app.project_controller import ProjectController
from nova_layer.app.range_decode import decode_frame_range
from nova_layer.domain.models import (
    BoundingRegion,
    CapabilityProvenance,
    GuidancePoint,
    LifecycleState,
    MaturityState,
    SkeletonCorrection,
    SkeletonGuidance,
    SmartLayerRender,
    ValidationState,
)
from nova_layer.ports.capabilities import PropagationResult, VideoFrame
from nova_layer.ports.media import MediaInfo


class CountingMediaReader:
    """Fake reader that counts opens (each read_frame = one open)."""

    def __init__(self, frame_count: int = 8) -> None:
        self.frame_count = frame_count
        self.read_frame_calls = 0
        self.read_order: list[int] = []

    def inspect(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path.resolve(),
            fingerprint="sha256:count",
            frame_count=self.frame_count,
            frame_rate=24.0,
            width=64,
            height=48,
            time_base="1/12288",
            pixel_format="yuv420p",
        )

    def read_frame(self, path: Path, frame_number: int) -> np.ndarray:
        del path
        self.read_frame_calls += 1
        self.read_order.append(frame_number)
        return np.full((48, 64, 3), frame_number % 256, dtype=np.uint8)


class DuplicatePropagation:
    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: list[int],
        reference_mask: str,
        reference_mask_data: np.ndarray,
        frames: list[VideoFrame],
    ) -> list[PropagationResult]:
        del reference_mask, frames
        provenance = CapabilityProvenance(
            capability="temporal_propagation",
            adapter="duplicate_test",
            adapter_version="1.0",
        )
        results: list[PropagationResult] = []
        for frame in target_frames:
            if frame == master_frame:
                continue
            # First candidate (lower confidence) then preferred duplicate.
            results.append(
                PropagationResult(
                    frame_number=frame,
                    mask_reference=f"masks/dup_low_{frame:06d}.png",
                    mask=reference_mask_data.copy(),
                    confidence=0.5,
                    provenance=provenance,
                )
            )
            results.append(
                PropagationResult(
                    frame_number=frame,
                    mask_reference=f"masks/dup_high_{frame:06d}.png",
                    mask=(reference_mask_data.copy() // 2),
                    confidence=0.95,
                    provenance=provenance,
                )
            )
        return results


class SparsePropagation:
    """Intentionally omits intermediate frames (coverage incomplete)."""

    def propagate(
        self,
        *,
        master_frame: int,
        target_frames: list[int],
        reference_mask: str,
        reference_mask_data: np.ndarray,
        frames: list[VideoFrame],
    ) -> list[PropagationResult]:
        del master_frame, reference_mask, frames
        provenance = CapabilityProvenance(
            capability="temporal_propagation",
            adapter="sparse_test",
            adapter_version="1.0",
        )
        if not target_frames:
            return []
        ends = sorted({min(target_frames), max(target_frames)})
        return [
            PropagationResult(
                frame_number=frame,
                mask_reference=f"masks/sparse_{frame:06d}.png",
                mask=reference_mask_data.copy(),
                confidence=0.9,
                provenance=provenance,
            )
            for frame in ends
        ]


def _confirm_shot(
    controller: ProjectController, frame_count: int = 8, *, master_frame: int | None = None,
) -> None:
    shot = controller.active_shot
    assert shot is not None
    assert controller.update_shot_selection(
        0, frame_count - 1, frame_count // 2 if master_frame is None else master_frame,
    )
    controller.update_artist_guidance(
        [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()


def test_propagation_over_n_frames_produces_n_mask_sources(tmp_path: Path) -> None:
    n = 8
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=n))
    controller.create_project("Full Range Prop", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, n)

    validation_cards = controller.propagate_confirmed_identity()
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    sources = controller.smart_layer_frame_sources()

    assert len(sources) == n
    assert {frame for frame, _ in sources} == set(range(n))
    assert len(validation_cards) == 2  # Start + End only
    assert len(layer.temporal_observations) == n - 1
    diagnostics = controller.last_propagation_diagnostics
    assert diagnostics is not None
    assert diagnostics.complete
    assert diagnostics.requested_frames == tuple(i for i in range(n) if i != n // 2)
    assert diagnostics.missing_frames == ()
    assert diagnostics.materialized_file_count == n - 1
    package = tmp_path / "Full_Range_Prop.nova"
    for frame, reference in sources:
        assert (package / reference).is_file(), f"missing mask for frame {frame}"


def test_master_frame_accepted_mask_is_preserved(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    controller.create_project("Master Preserve", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, 6)
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    master_ref = layer.object_identity.confirmed_subject_reference
    assert master_ref is not None
    package = tmp_path / "Master_Preserve.nova"
    before = (package / master_ref).read_bytes()

    controller.propagate_confirmed_identity()

    assert layer.object_identity.confirmed_subject_reference == master_ref
    assert (package / master_ref).read_bytes() == before
    master = next(item for item in layer.frame_results if item.direction == "master")
    assert master.mask_reference == master_ref
    sources = dict(controller.smart_layer_frame_sources())
    assert sources[controller.active_shot.master_frame] == master_ref  # type: ignore[union-attr]


def test_duplicate_mask_candidates_collapse_deterministically(tmp_path: Path) -> None:
    controller = ProjectController(
        media_reader=CountingMediaReader(frame_count=5),
        propagation=DuplicatePropagation(),
    )
    controller.create_project("Dup Collapse", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, 5)

    controller.propagate_confirmed_identity()
    diagnostics = controller.last_propagation_diagnostics
    assert diagnostics is not None
    assert diagnostics.complete
    assert set(diagnostics.duplicate_frames) == {0, 1, 3, 4}
    sources = dict(controller.smart_layer_frame_sources())
    for frame, reference in sources.items():
        if frame == 2:
            continue
        assert reference.startswith(f"masks/frame_{frame:06d}_")
        observation = next(
            item for item in controller.active_shot.smart_layers[0].temporal_observations  # type: ignore[union-attr]
            if item.frame_number == frame
        )
        assert observation.mask_confidence == pytest.approx(0.95)


def test_missing_materialized_files_prevent_validation_completion(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=5))
    controller.create_project("Missing Files", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, 5)
    assert controller.propagate_confirmed_identity()
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    package = tmp_path / "Missing_Files.nova"
    # Delete an intermediate propagated mask after commit.
    victim = next(
        item
        for item in layer.temporal_observations
        if item.frame_number not in {0, 4}
    )
    assert victim.mask_reference is not None
    (package / victim.mask_reference).unlink()

    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    # Accept both endpoints; maturity must stay CONFIRMED because coverage files are incomplete.
    assert controller.set_validation_state(4, ValidationState.ACCEPTED)
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    coverage_ok, coverage_reason = controller._full_range_mask_coverage(
        controller.active_shot, layer  # type: ignore[arg-type]
    )
    assert not coverage_ok
    assert "missing" in coverage_reason.lower()
    readiness = controller.background_removal_clip_readiness()
    assert not readiness.ready


def test_mock_propagation_covers_complete_requested_range(tmp_path: Path) -> None:
    mock = MockPropagationCapability()
    mask = np.zeros((48, 64), dtype=np.uint8)
    mask[10:40, 10:50] = 255
    targets = list(range(0, 10))
    targets.remove(5)
    results = mock.propagate(
        master_frame=5,
        target_frames=targets,
        reference_mask="masks/master.png",
        reference_mask_data=mask,
        frames=[],
    )
    assert {item.frame_number for item in results} == set(targets)
    assert mock.provenance.settings.get("quality") == "Mock/Test Quality"
    assert mock.provenance.settings.get("mode") == "mock"


def test_readiness_ready_after_successful_full_range_propagation(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    controller.create_project("Ready After Prop", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, 6)
    assert not controller.background_removal_clip_readiness().ready

    assert controller.propagate_confirmed_identity()
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(5, ValidationState.ACCEPTED)
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED

    # Provider may still block if BR engine unavailable — coverage/maturity must pass.
    readiness = controller.background_removal_clip_readiness()
    if not readiness.ready:
        assert "Background Removal" in readiness.reason or "provider" in readiness.reason.lower()
        # Force-check coverage portion by ensuring no mask/coverage message.
        assert "Missing frame" not in readiness.reason
        assert "Mask file missing" not in readiness.reason
        assert (
            "validation" not in readiness.reason.lower()
            or "provider" in readiness.reason.lower()
        )
    else:
        assert readiness.ready


@pytest.mark.parametrize("fault", ["duplicate", "master_mismatch"])
def test_ambiguous_temporal_source_cannot_complete_validation(
    tmp_path: Path, fault: str,
) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    try:
        assert controller.create_project("Duplicate Source", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        _confirm_shot(controller, 6)
        assert controller.propagate_confirmed_identity()
        shot = controller.active_shot
        assert shot is not None and shot.smart_layers
        layer = shot.smart_layers[0]
        extra = layer.temporal_observations[0].model_copy(deep=True)
        if fault == "master_mismatch":
            extra.frame_number = shot.master_frame
        layer.temporal_observations.append(extra)

        coverage_ok, reason = controller._full_range_mask_coverage(shot, layer)
        assert not coverage_ok
        assert (
            "exactly one mask per frame" if fault == "duplicate"
            else "mask source differs from the accepted master result"
        ) in reason
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(5, ValidationState.ACCEPTED)
        assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    finally:
        assert controller.shutdown()


def test_stale_master_anchor_cannot_complete_validation(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    try:
        assert controller.create_project("Stale Anchor", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        _confirm_shot(controller, 6)
        assert controller.propagate_confirmed_identity()
        shot = controller.active_shot
        assert shot is not None and shot.smart_layers
        layer = shot.smart_layers[0]
        shot.master_frame = 2  # Simulate an out-of-band stale edit, bypassing Shot Settings.

        coverage_ok, reason = controller._full_range_mask_coverage(shot, layer)
        assert not coverage_ok and "current Start/Master/End" in reason
        assert controller.set_validation_state(0, ValidationState.ACCEPTED)
        assert controller.set_validation_state(5, ValidationState.ACCEPTED)
        assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    finally:
        assert controller.shutdown()


@pytest.mark.parametrize("frame_count, master_frame", [(1, 0), (2, 0), (2, 1)])
def test_short_shot_validates_with_shared_master_endpoint(
    tmp_path: Path, frame_count: int, master_frame: int,
) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=frame_count))
    try:
        assert controller.create_project("Short Shot", tmp_path)
        assert controller.import_media(tmp_path / "source.mov")
        _confirm_shot(controller, frame_count, master_frame=master_frame)
        shot = controller.active_shot
        assert shot is not None and shot.smart_layers
        layer = shot.smart_layers[0]
        if frame_count == 2:
            assert controller.propagate_confirmed_identity()
            assert controller.set_validation_state(1 - master_frame, ValidationState.ACCEPTED)
        else:
            assert controller.set_validation_state(0, ValidationState.ACCEPTED)

        assert layer.object_identity.maturity_state is MaturityState.VALIDATED
        assert controller._render_readiness(check_provider=False).ready
    finally:
        assert controller.shutdown()


def test_sparse_propagation_does_not_commit_incomplete_coverage(tmp_path: Path) -> None:
    controller = ProjectController(
        media_reader=CountingMediaReader(frame_count=6),
        propagation=SparsePropagation(),
    )
    controller.create_project("Sparse Prop", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, 6)
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)
    package = tmp_path / "Sparse_Prop.nova"
    masks_before = set((package / "masks").rglob("*.png"))
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    evidence_count_before = len(layer.evidence_history)

    results = controller.propagate_confirmed_identity()

    assert results == []
    diagnostics = controller.last_propagation_diagnostics
    assert diagnostics is not None
    assert not diagnostics.complete
    assert diagnostics.missing_frames
    assert layer.temporal_observations == []
    assert len(layer.evidence_history) == evidence_count_before
    assert set((package / "masks").rglob("*.png")) == masks_before
    assert any("full selected range" in message.lower() for message in errors)


def test_range_decode_opens_reader_once_per_job(tmp_path: Path) -> None:
    fixture = Path("/Users/juwon.lee/Desktop/NOVA_Layer/06_Test/fixtures/qa_video/qa_clip_4s.mp4")
    if not fixture.is_file():
        pytest.skip("QA clip fixture not available")
    reader = PyAvMediaReader()
    decoder = FrameDecodeService(reader, cache_size=4)
    info = reader.inspect(fixture)
    end = min(11, info.frame_count - 1)
    frames, stats = decode_frame_range(decoder, reader, fixture, 0, end)
    assert stats.decoder_opens == 1
    assert stats.decoded_frames == end + 1
    assert stats.cache_hits == 0
    assert stats.frame_order == tuple(range(0, end + 1))
    assert set(frames) == set(range(0, end + 1))


def test_frames_decoded_in_ascending_order(tmp_path: Path) -> None:
    reader = CountingMediaReader(frame_count=10)
    decoder = FrameDecodeService(reader, cache_size=2)
    frames, stats = decode_frame_range(decoder, reader, tmp_path / "clip.mov", 2, 7)
    assert list(frames) == sorted(frames)
    assert stats.frame_order == (2, 3, 4, 5, 6, 7)
    assert reader.read_order == [2, 3, 4, 5, 6, 7]


def test_cache_hits_avoid_redundant_decoding(tmp_path: Path) -> None:
    reader = CountingMediaReader(frame_count=10)
    decoder = FrameDecodeService(reader, cache_size=8)
    decode_frame_range(decoder, reader, tmp_path / "clip.mov", 0, 4)
    first_calls = reader.read_frame_calls
    frames, stats = decode_frame_range(decoder, reader, tmp_path / "clip.mov", 0, 4)
    assert stats.cache_hits == 5
    assert stats.decoded_frames == 0
    assert stats.decoder_opens == 0
    assert reader.read_frame_calls == first_calls
    assert set(frames) == {0, 1, 2, 3, 4}


def test_cancellation_creates_no_committed_render(qtbot: object, tmp_path: Path) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=6))
    controller.create_project("Cancel Render", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller, 6)
    assert controller.propagate_confirmed_identity()
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(5, ValidationState.ACCEPTED)
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED
    before = len(layer.renders)

    # If BR provider is unavailable, gate blocks before staging — still no render.
    readiness = controller.background_removal_clip_readiness()
    if not readiness.ready:
        assert controller.start_background_removal_clip() is False
        assert len(layer.renders) == before
        return

    cancel_requested = {"done": False}

    def _cancel_soon() -> None:
        if not cancel_requested["done"]:
            cancel_requested["done"] = True
            controller.cancel_processing()

    controller.processing_progress.connect(lambda *_args: _cancel_soon())
    with qtbot.waitSignal(controller.processing_cancelled, timeout=30_000):  # type: ignore[attr-defined]
        assert controller.start_background_removal_clip()
    assert len(layer.renders) == before
    package = tmp_path / "Cancel_Render.nova"
    staging = (
        list((package / "renders").glob(".staging_*"))
        if (package / "renders").exists()
        else []
    )
    assert staging == []


@pytest.mark.parametrize("asynchronous", [False, True])
def test_camera_cut_stops_before_propagation_provider(tmp_path, qtbot, asynchronous):
    class CutReader(CountingMediaReader):
        def read_frame(self, path, frame_number):
            image = np.tile(np.linspace(0, 255, 64), (48, 1)).astype(np.uint8)
            if frame_number >= 4:
                image = image[:, ::-1]
            return np.repeat(image[:, :, None], 3, axis=2)

    class MustNotPropagate:
        def propagate(self, **kwargs):
            pytest.fail("Cross-cut frames reached the propagation provider")

    controller = ProjectController(media_reader=CutReader(), propagation=MustNotPropagate())
    controller.create_project("Cut Guard", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller)
    errors = []
    controller.error_occurred.connect(errors.append)
    layer = controller.active_shot.smart_layers[0]
    before = layer.model_dump(mode="json")
    from types import SimpleNamespace
    controller.last_propagation_diagnostics = SimpleNamespace(complete=True)
    if asynchronous:
        assert controller.start_propagation()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)
    else:
        assert controller.propagate_confirmed_identity() == []
    assert controller.last_propagation_diagnostics is None
    assert any("between frames 3 and 4" in error for error in errors)
    assert layer.model_dump(mode="json") == before


def test_moving_master_to_new_shot_requires_new_generated_hypothesis(tmp_path, qapp):
    controller = ProjectController(media_reader=CountingMediaReader())
    controller.create_project("Master Change", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller)
    old = controller.active_shot.smart_layers[0]
    old_evidence = list(old.evidence_history)
    assert controller.update_shot_selection(5, 7, 6)
    layer = controller.active_shot.smart_layers[0]
    assert layer.object_identity.confirmed_subject_reference is None
    assert layer.artist_intent.master_frame == 6
    assert layer.frame_results == []
    assert layer.evidence_history == old_evidence
    assert old.object_identity.confirmed_subject_reference is not None  # deep copy
    assert controller.accept_hypothesis() is False
    assert controller.start_propagation() is False
    assert controller.propagate_confirmed_identity() == []
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.active_shot.smart_layers[0].frame_results[-1].frame_number == 6


def test_shortening_range_with_same_master_keeps_confirmed_identity(tmp_path, qapp):
    controller = ProjectController(media_reader=CountingMediaReader())
    controller.create_project("Same Master", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller)
    reference = controller.active_shot.smart_layers[0].object_identity.confirmed_subject_reference
    assert controller.update_shot_selection(0, 5, 4)
    identity = controller.active_shot.smart_layers[0].object_identity
    assert identity.confirmed_subject_reference == reference
    assert identity.maturity_state == MaturityState.CONFIRMED
    assert identity.lifecycle_state == LifecycleState.CONFIRMED


def test_range_change_drops_active_propagation_but_keeps_master_and_history(
    tmp_path: Path,
) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=8))
    controller.create_project("Range Reset", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller)
    assert controller.propagate_confirmed_identity()
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(7, ValidationState.ACCEPTED)
    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    evidence_before = list(layer.evidence_history)
    reference = layer.object_identity.confirmed_subject_reference
    layer.renders.append(
        SmartLayerRender(version=1, frame_start=0, frame_end=7, frames=[])
    )
    layer.render_version_counter = 1
    layer.skeleton_corrections.append(
        SkeletonCorrection(
            frame_number=3,
            skeleton=SkeletonGuidance(),
            evidence_id=uuid4(),
        )
    )
    assert layer.temporal_observations
    assert len(layer.frame_results) >= 3
    assert layer.object_identity.maturity_state == MaturityState.VALIDATED

    assert controller.update_shot_selection(0, 5, 4)

    layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert layer.object_identity.confirmed_subject_reference == reference
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    assert layer.object_identity.lifecycle_state == LifecycleState.CONFIRMED
    assert layer.evidence_history == evidence_before
    assert len(layer.renders) == 1
    assert layer.renders[0].frame_end == 7
    assert layer.temporal_observations == []
    assert layer.temporal_skeleton_observations == []
    assert layer.skeleton_corrections == []
    assert layer.skeleton_fusion_candidates == []
    assert layer.extraction_previews == []
    assert len(layer.frame_results) == 1
    master = layer.frame_results[0]
    assert master.direction == "master"
    assert master.frame_number == 4
    assert master.validation_state == ValidationState.ACCEPTED
    assert layer.reasoning_history[-1].decision == "shot_range_changed_requires_repropagation"
    assert controller.last_propagation_diagnostics is None
    assert not controller.background_removal_clip_readiness().ready
    assert controller.start_smart_layer_render() is False
    assert controller.start_background_removal_clip() is False
    cards = controller.propagate_confirmed_identity()
    assert cards
    assert controller.last_propagation_diagnostics is not None
    assert controller.last_propagation_diagnostics.complete


@pytest.mark.parametrize("asynchronous", [False, True])
def test_range_change_allows_repropagation_on_new_range(tmp_path, qtbot, asynchronous):
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=8))
    controller.create_project("Range Reprop", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller)
    assert controller.propagate_confirmed_identity()
    assert controller.update_shot_selection(1, 6, 4)
    layer = controller.active_shot.smart_layers[0]
    assert layer.temporal_observations == []
    assert layer.object_identity.maturity_state == MaturityState.CONFIRMED
    if asynchronous:
        assert controller.start_propagation()
        qtbot.waitUntil(lambda: not controller._jobs.is_running, timeout=5000)
    else:
        assert controller.propagate_confirmed_identity()
    layer = controller.active_shot.smart_layers[0]
    frames = {item.frame_number for item in layer.temporal_observations}
    assert frames == {1, 2, 3, 5, 6}
    diagnostics = controller.last_propagation_diagnostics
    assert diagnostics is not None
    assert diagnostics.complete


def test_correction_request_after_validation_revokes_active_previews(tmp_path: Path) -> None:
    controller = ProjectController(media_reader=CountingMediaReader(frame_count=8))
    controller.create_project("Revalidate", tmp_path)
    controller.import_media(tmp_path / "source.mov")
    _confirm_shot(controller)
    assert controller.propagate_confirmed_identity()
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)
    assert controller.set_validation_state(7, ValidationState.ACCEPTED)
    layer = controller.active_shot.smart_layers[0]
    assert layer.object_identity.maturity_state is MaturityState.VALIDATED
    assert layer.extraction_previews

    assert controller.set_validation_state(0, ValidationState.CORRECTION_REQUIRED)

    assert layer.object_identity.maturity_state is MaturityState.CONFIRMED
    assert layer.extraction_previews == []
    assert layer.reasoning_history[-1].previous_maturity is MaturityState.VALIDATED
    assert layer.reasoning_history[-1].resulting_maturity is MaturityState.CONFIRMED
