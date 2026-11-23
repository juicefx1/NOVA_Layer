from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest

import nova_layer.adapters.persistence.json_store as json_store_module
import nova_layer.app.project_controller as project_controller_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.adapters.persistence.json_store import (
    JsonProjectStore,
    ProjectStoreError,
    RecoveryJournalPolicy,
    RecoveryPublicationState,
)
from nova_layer.adapters.persistence.preview_store import (
    PngPreviewStore,
    PreviewStoreError,
)
from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease
from nova_layer.app.depth_guidance import DepthGuidanceProposal, guidance_point_key
from nova_layer.app.job_service import JobResult
from nova_layer.app.processing_frames import ProcessingColorPolicy
from nova_layer.app.project_controller import (
    ProjectController,
    PropagationJobOutput,
    SmartLayerRenderJobOutput,
)
from nova_layer.app.render_color_metadata import write_render_color_metadata
from nova_layer.domain.models import (
    BoundingRegion,
    CapabilityProvenance,
    ExtractionPreview,
    GuidancePoint,
    MediaLinkState,
    Project,
    ProjectColorSettings,
    Sequence,
    Shot,
    SkeletonBone,
    SkeletonGuidance,
    SkeletonJoint,
    SmartLayer,
    SmartLayerRender,
    ValidationState,
)
from nova_layer.ports.capabilities import PropagationResult, SegmentationResult
from nova_layer.ports.media import MediaInfo


def _replace_target_matches(
    target: str | os.PathLike[str],
    expected: Path,
    *,
    dst_dir_fd: int | None,
) -> bool:
    target_path = Path(target)
    return target_path == expected or (dst_dir_fd is not None and target_path.name == expected.name)


class StaticMediaReader:
    def __init__(self, frame_count: int = 3) -> None:
        self.frame_count = frame_count

    def inspect(self, path: Path) -> MediaInfo:
        return MediaInfo(
            path=path.resolve(),
            fingerprint="sha256:asset-transaction",
            frame_count=self.frame_count,
            frame_rate=24.0,
            width=12,
            height=8,
            time_base="1/24",
            pixel_format="rgb24",
        )

    def read_frame(self, path: Path, frame_number: int) -> np.ndarray:
        del path
        return np.full((8, 12, 3), frame_number, dtype=np.uint8)


class TaggedMediaReader(StaticMediaReader):
    def __init__(
        self,
        pixel_value: int,
        frame_count: int = 3,
        fingerprint: str = "sha256:asset-transaction",
    ) -> None:
        super().__init__(frame_count)
        self.pixel_value = pixel_value
        self.fingerprint = fingerprint

    def inspect(self, path: Path) -> MediaInfo:
        info = super().inspect(path)
        return MediaInfo(
            path=info.path,
            fingerprint=self.fingerprint,
            frame_count=info.frame_count,
            frame_rate=info.frame_rate,
            width=info.width,
            height=info.height,
            time_base=info.time_base,
            pixel_format=info.pixel_format,
        )

    def read_frame(self, path: Path, frame_number: int) -> np.ndarray:
        del path, frame_number
        return np.full((8, 12, 3), self.pixel_value, dtype=np.uint8)


class ChangingSegmentation:
    def __init__(self) -> None:
        self.fill = 31
        self.confidence = 0.9

    def predict(self, **kwargs: object) -> SegmentationResult:
        return SegmentationResult(
            # Persistence treats provider references as metadata, never as a
            # writable package destination.
            mask_reference="manifest.json",
            mask=np.full(
                (int(kwargs["height"]), int(kwargs["width"])),
                self.fill,
                dtype=np.uint8,
            ),
            confidence=self.confidence,
            provenance=CapabilityProvenance(
                capability="interactive_segmentation",
                adapter="changing-test",
                adapter_version="1",
            ),
        )


class FailSecondPreviewStore(PngPreviewStore):
    def __init__(self) -> None:
        self.calls = 0

    def save(self, package_path: Path, relative_path: str, rgba: np.ndarray) -> Path:
        self.calls += 1
        if self.calls == 2:
            raise PreviewStoreError("simulated second preview failure")
        return super().save(package_path, relative_path, rgba)


class RecordingProjectStore(JsonProjectStore):
    """Record the controller's pre-recovery durability contract."""

    def __init__(self) -> None:
        super().__init__()
        self.pre_recovery_sync_calls: list[tuple[str, ...] | None] = []

    def save(
        self,
        project: Project,
        package_path: Path,
        *,
        lease: ProjectPackageLease | None = None,
        pre_recovery_sync_paths: Iterable[str] | None = None,
        recovery_policy: RecoveryJournalPolicy = RecoveryJournalPolicy.REPLACE_LEGACY,
    ) -> Path:
        materialized_paths = (
            None if pre_recovery_sync_paths is None else tuple(pre_recovery_sync_paths)
        )
        self.pre_recovery_sync_calls.append(materialized_paths)
        return super().save(
            project,
            package_path,
            lease=lease,
            pre_recovery_sync_paths=materialized_paths,
            recovery_policy=recovery_policy,
        )


def configured_controller(
    tmp_path: Path,
    *,
    store: JsonProjectStore | None = None,
    segmentation: ChangingSegmentation | None = None,
    preview_store: PngPreviewStore | None = None,
    frame_count: int = 3,
) -> ProjectController:
    source_path = tmp_path / "source.mov"
    source_path.write_bytes(b"source")
    controller = ProjectController(
        store=store,
        media_reader=StaticMediaReader(frame_count),
        segmentation=segmentation,
        preview_store=preview_store,
    )
    assert controller.create_project("Asset Transaction", tmp_path) is not None
    assert controller.import_media(source_path) is not None
    assert (
        controller.update_artist_guidance(
            [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
            BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
        )
        is not None
    )
    return controller


def attach_render(controller: ProjectController) -> SmartLayerRender:
    package = controller.package_path
    shot = controller.active_shot
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    mask_reference = layer.frame_results[-1].mask_reference
    image_reference = "renders/v0001/frame_000000.png"
    image_path = package / image_reference
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"committed render")
    render = SmartLayerRender(
        version=1,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=image_reference,
                mask_reference=mask_reference,
            )
        ],
        checksums={image_reference: "test-checksum"},
    )
    layer.renders.append(render)
    layer.render_version_counter = 1
    assert controller.save_current_project()
    return render


def test_public_save_keeps_exact_boolean_contract(tmp_path: Path) -> None:
    empty = ProjectController()
    assert empty.save_current_project() is False

    controller = configured_controller(tmp_path)
    assert controller.save_current_project() is True


def test_internal_metadata_save_skips_source_package_full_sync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = RecordingProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    assert package is not None
    store.pre_recovery_sync_calls.clear()
    source_tree_syncs: list[Path] = []
    real_sync_directory_tree = json_store_module.sync_directory_tree

    def record_tree_sync(path: Path) -> None:
        resolved = path.resolve()
        if resolved == package:
            source_tree_syncs.append(resolved)
        real_sync_directory_tree(path)

    monkeypatch.setattr(json_store_module, "sync_directory_tree", record_tree_sync)

    outcome = controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))

    assert outcome
    assert store.pre_recovery_sync_calls == [()]
    assert source_tree_syncs == []


def test_hypothesis_syncs_only_its_generated_mask(tmp_path: Path) -> None:
    store = RecordingProjectStore()
    controller = configured_controller(tmp_path, store=store)
    store.pre_recovery_sync_calls.clear()

    hypothesis = controller.generate_hypothesis()

    assert hypothesis is not None
    assert store.pre_recovery_sync_calls == [(hypothesis.mask_reference,)]


def test_propagation_syncs_every_generated_mask(tmp_path: Path) -> None:
    store = RecordingProjectStore()
    controller = configured_controller(tmp_path, store=store)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    store.pre_recovery_sync_calls.clear()

    propagated = controller.propagate_confirmed_identity()

    assert propagated
    expected = {result.mask_reference for result in propagated}
    assert len(store.pre_recovery_sync_calls) == 1
    recorded = store.pre_recovery_sync_calls[0]
    assert recorded is not None
    assert len(recorded) == len(expected)
    assert set(recorded) == expected


def test_completed_validation_syncs_all_generated_preview_refs(tmp_path: Path) -> None:
    store = RecordingProjectStore()
    controller = configured_controller(tmp_path, store=store)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    shot = controller.active_shot
    assert shot is not None
    layer = shot.smart_layers[0]
    pending_frames = [
        result.frame_number
        for result in layer.frame_results
        if result.validation_state != ValidationState.ACCEPTED
    ]
    assert pending_frames
    for frame_number in pending_frames[:-1]:
        assert controller.set_validation_state(frame_number, ValidationState.ACCEPTED)
    store.pre_recovery_sync_calls.clear()

    assert controller.set_validation_state(pending_frames[-1], ValidationState.ACCEPTED)

    expected = tuple(preview.image_reference for preview in layer.extraction_previews)
    assert expected
    assert store.pre_recovery_sync_calls == [expected]


def test_render_commit_syncs_the_whole_version_directory(tmp_path: Path) -> None:
    store = RecordingProjectStore()
    controller = configured_controller(tmp_path, store=store)
    hypothesis = controller.generate_hypothesis()
    package = controller.package_path
    shot = controller.active_shot
    assert hypothesis is not None
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    staging = tmp_path / "durability-render-staging"
    staging_lease = ActiveDirectoryLease.create(staging)
    (staging / "frame_000000.png").write_bytes(b"render frame")
    output = SmartLayerRenderJobOutput(
        shot_id=shot.id,
        layer_id=layer.id,
        layer_version=layer.version,
        render_version=1,
        staging_path=staging,
        frames=(
            ExtractionPreview(
                frame_number=0,
                image_reference="frame_000000.png",
                mask_reference=hypothesis.mask_reference,
            ),
        ),
        staging_lease=staging_lease,
    )
    store.pre_recovery_sync_calls.clear()

    assert controller._commit_smart_layer_render(output)

    assert store.pre_recovery_sync_calls == [("renders/v0001",)]
    assert (package / "renders" / "v0001" / "color_policy.json").is_file()


def test_public_save_uses_full_source_sync_fallback(tmp_path: Path) -> None:
    store = RecordingProjectStore()
    controller = configured_controller(tmp_path, store=store)
    store.pre_recovery_sync_calls.clear()

    assert controller.save_current_project()

    assert store.pre_recovery_sync_calls == [None]


def test_project_switch_resets_or_recomputes_render_color_policy(tmp_path: Path) -> None:
    controller = configured_controller(tmp_path)
    assert controller.generate_hypothesis() is not None
    render = attach_render(controller)
    package = controller.package_path
    assert package is not None
    render_directory = package / Path(render.frames[0].image_reference).parent
    write_render_color_metadata(
        render_directory,
        {"color_policy": ProcessingColorPolicy.PREVIEW.value},
    )

    controller._last_render_color_policy = ProcessingColorPolicy.SOURCE.value
    assert controller.open_project(package) is not None
    assert controller.last_render_color_policy == ProcessingColorPolicy.PREVIEW.value

    controller._last_render_color_policy = ProcessingColorPolicy.SOURCE.value
    assert controller.create_project("Empty Policy", tmp_path) is not None
    assert controller.last_render_color_policy is None


@pytest.mark.parametrize(
    ("failure_stage", "expected_policy"),
    (
        (None, None),
        ("recovery", ProcessingColorPolicy.SOURCE.value),
        ("package", None),
    ),
)
def test_media_import_updates_render_color_policy_transactionally(
    failure_stage: str | None,
    expected_policy: str | None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    assert package is not None
    controller._last_render_color_policy = ProcessingColorPolicy.SOURCE.value
    candidate_path = tmp_path / "replacement.mov"
    candidate_path.write_bytes(b"replacement")
    if failure_stage is not None:
        failure_target = (
            store.recovery_path(package)
            if failure_stage == "recovery"
            else package.with_name(f"{package.name}.backup")
        )
        real_recovery_rename = json_store_module._rename_recovery_no_replace
        real_rename = json_store_module.rename_no_replace

        def fail_selected_commit(
            source: str | os.PathLike[str],
            target: str | os.PathLike[str],
            *,
            source_dir_fd: int | None = None,
            destination_dir_fd: int | None = None,
        ) -> None:
            if _replace_target_matches(
                target,
                failure_target,
                dst_dir_fd=destination_dir_fd,
            ):
                raise PermissionError(f"simulated {failure_stage} failure")
            if failure_stage == "recovery":
                real_recovery_rename(
                    source,
                    target,
                    source_dir_fd=source_dir_fd,
                    destination_dir_fd=destination_dir_fd,
                )
            else:
                real_rename(
                    source,
                    target,
                    source_dir_fd=source_dir_fd,
                    destination_dir_fd=destination_dir_fd,
                )

        if failure_stage == "recovery":
            monkeypatch.setattr(
                json_store_module,
                "_rename_recovery_no_replace",
                fail_selected_commit,
            )
        else:
            monkeypatch.setattr(
                json_store_module,
                "rename_no_replace",
                fail_selected_commit,
            )

    imported = controller.import_media(candidate_path)

    assert (imported is not None) == (failure_stage is None)
    assert controller.last_render_color_policy == expected_policy


def test_failed_manifest_save_preserves_committed_mask_and_recovery_asset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    controller = ProjectController(
        store=store,
        media_reader=StaticMediaReader(),
        segmentation=segmentation,
    )
    assert controller.create_project("Immutable Masks", tmp_path) is not None
    source_path = tmp_path / "source.mov"
    source_path.write_bytes(b"source")
    assert controller.import_media(source_path) is not None
    assert (
        controller.update_artist_guidance(
            [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
            BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
        )
        is not None
    )
    committed = controller.generate_hypothesis()
    assert committed is not None
    package = controller.package_path
    assert package is not None
    committed_manifest = (package / "manifest.json").read_bytes()
    committed_mask_path = package / committed.mask_reference
    committed_mask = committed_mask_path.read_bytes()

    segmentation.fill = 219
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert controller.generate_hypothesis() is None

    assert (package / "manifest.json").read_bytes() == committed_manifest
    assert committed_mask_path.read_bytes() == committed_mask
    committed_on_disk = store.load(package, lease=controller._package_lease)
    committed_layer = committed_on_disk.sequences[0].shots[0].smart_layers[0]
    assert committed_layer.frame_results[-1].mask_reference == committed.mask_reference

    active = controller.active_shot
    assert active is not None
    recovery_reference = active.smart_layers[0].frame_results[-1].mask_reference
    assert recovery_reference != committed.mask_reference
    assert recovery_reference.startswith("masks/hypothesis_")
    assert (package / recovery_reference).is_file()
    assert store.has_recovery(package)
    recovered = store.load_recovery(package, lease=controller._package_lease)
    recovered_layer = recovered.sequences[0].shots[0].smart_layers[0]
    assert recovered_layer.frame_results[-1].mask_reference == recovery_reference
    assert controller.project is not None
    assert controller.project.model_dump(mode="json") == recovered.model_dump(mode="json")

    assert controller.discard_recovery()
    assert not store.has_recovery(package)
    assert controller.project is not None
    assert controller.project.model_dump(mode="json") == committed_on_disk.model_dump(mode="json")
    assert (package / recovery_reference).is_file()


def test_restore_failure_keeps_selected_recovery_and_blocks_stale_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    qtbot: object,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    writer = configured_controller(tmp_path, store=store, segmentation=segmentation)
    assert writer.generate_hypothesis() is not None
    package = writer.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise OSError("simulated package commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_package_commit)
    segmentation.fill = 224
    assert writer.generate_hypothesis() is None
    recovered = store.load_recovery(package, lease=writer._package_lease)
    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)
    assert writer.shutdown()

    controller = ProjectController(store=store)
    assert controller.open_project(package) is not None
    committed_before = controller.project
    assert committed_before is not None
    assert committed_before.model_dump(mode="json") != recovered.model_dump(mode="json")

    def fail_restore_save(*_args: object, **_kwargs: object) -> Path:
        raise ProjectStoreError("simulated restore persistence failure")

    monkeypatch.setattr(store, "save", fail_restore_save)
    assert not controller.restore_recovery()
    assert controller.project is not None
    assert controller.project.model_dump(mode="json") == recovered.model_dump(mode="json")
    previous_settings = controller.project.color_settings
    notices: list[str] = []
    controller.recovery_available.connect(notices.append)
    blocked_outcome = controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))
    assert not blocked_outcome
    assert blocked_outcome.recovery_publication_state is RecoveryPublicationState.NONE
    assert not blocked_outcome.recovery_committed
    assert blocked_outcome.preexisting_recovery_detected
    assert blocked_outcome.recovery_notice_required
    assert controller.project.color_settings == previous_settings
    qtbot.waitUntil(lambda: len(notices) == 1, timeout=2000)  # type: ignore[attr-defined]
    assert notices == [str(store.recovery_path(package))]
    assert store.has_recovery(package)


def test_color_settings_save_preserves_recovery_created_after_precheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    recovery = store.recovery_path(package)
    manifest_before = (package / "manifest.json").read_bytes()
    settings_before = project.color_settings
    foreign_payload = b'{"owner":"external"}\n'
    foreign_identity: tuple[int, int] | None = None
    real_write = json_store_module._write_exclusive_text

    def publish_foreign_after_owned_temp(
        path: Path,
        text: str,
        *,
        parent_descriptor: int | None = None,
    ) -> None:
        nonlocal foreign_identity
        real_write(path, text, parent_descriptor=parent_descriptor)
        if path.name.startswith(f".{recovery.name}.") and path.name.endswith(".tmp"):
            real_write(
                recovery,
                foreign_payload.decode("utf-8"),
                parent_descriptor=parent_descriptor,
            )
            foreign_identity = (
                recovery.stat().st_dev,
                recovery.stat().st_ino,
            )

    monkeypatch.setattr(
        json_store_module,
        "_write_exclusive_text",
        publish_foreign_after_owned_temp,
    )

    outcome = controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))

    assert not outcome
    assert outcome.recovery_publication_state is RecoveryPublicationState.NONE
    assert not outcome.recovery_committed
    assert outcome.preexisting_recovery_detected
    assert controller.project is not None
    assert controller.project.color_settings == settings_before
    assert (package / "manifest.json").read_bytes() == manifest_before
    assert recovery.read_bytes() == foreign_payload
    assert foreign_identity == (recovery.stat().st_dev, recovery.stat().st_ino)
    assert not tuple(package.parent.glob(f".{recovery.name}.*.tmp"))


def test_restore_recovery_fails_closed_if_journal_content_changes_before_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    committed = controller.project
    assert package is not None
    assert committed is not None
    selected = committed.model_copy(deep=True)
    selected.name = "Selected recovery"
    replacement = committed.model_copy(deep=True)
    replacement.name = "External replacement"
    recovery = store.recovery_path(package)
    recovery.write_text(selected.model_dump_json(indent=2), encoding="utf-8")
    real_save = store.save

    def replace_before_resolution_save(
        project: Project,
        package_path: Path,
        **kwargs: object,
    ) -> Path:
        assert kwargs.get("recovery_policy") is RecoveryJournalPolicy.REUSE_MATCHING
        recovery.write_text(replacement.model_dump_json(indent=2), encoding="utf-8")
        return real_save(project, package_path, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(store, "save", replace_before_resolution_save)

    assert not controller.restore_recovery()

    assert controller.project is not None
    assert controller.project.name == selected.name
    assert store.load_recovery(package, lease=controller._package_lease).name == replacement.name
    assert store.load(package, lease=controller._package_lease).name == committed.name


def test_discard_barrier_failure_keeps_committed_choice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    controller = configured_controller(tmp_path, store=store, segmentation=segmentation)
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    assert package is not None
    committed = store.load(package, lease=controller._package_lease)
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise OSError("simulated package commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(json_store_module, "rename_no_replace", fail_package_commit)
    segmentation.fill = 225
    assert controller.generate_hypothesis() is None
    assert store.has_recovery(package)
    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)

    def fail_discard_barrier(_descriptor: int, _path: Path) -> None:
        raise OSError("simulated discard durability failure")

    monkeypatch.setattr(
        json_store_module,
        "directory_descriptor_durability_barrier",
        fail_discard_barrier,
    )
    assert not controller.discard_recovery()
    assert controller.project is not None
    assert controller.project.model_dump(mode="json") == committed.model_dump(mode="json")
    assert not store.has_recovery(package)


def test_failure_before_recovery_commit_restores_model_and_removes_new_asset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    controller = configured_controller(
        tmp_path,
        store=store,
        segmentation=segmentation,
    )
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    files_before = set((package / "masks").rglob("*.png"))
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    segmentation.fill = 219
    assert controller.generate_hypothesis() is None

    assert controller.project.model_dump(mode="json") == project_before
    assert set((package / "masks").rglob("*.png")) == files_before
    assert not recovery.exists()
    assert not recovery.with_name(f"{recovery.name}.tmp").exists()


def test_recovery_rename_error_after_visibility_retains_model_and_asset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    controller = configured_controller(
        tmp_path,
        store=store,
        segmentation=segmentation,
    )
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    assert package is not None
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def publish_then_fail(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise OSError("simulated visible recovery rename failure")

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        publish_then_fail,
    )
    segmentation.fill = 221

    assert controller.generate_hypothesis() is None

    shot = controller.active_shot
    assert shot is not None
    retained = shot.smart_layers[0].frame_results[-1]
    assert retained.confidence == pytest.approx(0.9)
    assert (package / retained.mask_reference).is_file()
    recovery_payload = json.loads(recovery.read_text(encoding="utf-8"))
    recovery_result = recovery_payload["sequences"][0]["shots"][0]["smart_layers"][0][
        "frame_results"
    ][-1]
    assert recovery_result["mask_reference"] == retained.mask_reference


def test_save_error_observer_sees_hypothesis_after_full_rollback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    controller = configured_controller(
        tmp_path,
        store=store,
        segmentation=segmentation,
    )
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    masks_before = set((package / "masks").glob("*.png"))
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    observed: list[tuple[dict[str, object], set[Path]]] = []
    controller.error_occurred.connect(
        lambda _message: observed.append(
            (
                controller.project.model_dump(mode="json"),  # type: ignore[union-attr]
                set((package / "masks").glob("*.png")),
            )
        )
    )
    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    segmentation.fill = 222

    assert controller.generate_hypothesis() is None
    assert observed == [(project_before, masks_before)]


def test_recovery_backed_failure_queues_one_resolution_notice(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    qtbot: object,
) -> None:
    store = JsonProjectStore()
    segmentation = ChangingSegmentation()
    controller = configured_controller(
        tmp_path,
        store=store,
        segmentation=segmentation,
    )
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    observer_saw_recovery: list[bool] = []
    notices: list[str] = []
    controller.error_occurred.connect(
        lambda _message: observer_saw_recovery.append(
            controller.project.model_dump(mode="json")  # type: ignore[union-attr]
            == store.load_recovery(
                package,
                lease=controller._package_lease,
            ).model_dump(mode="json")
        )
    )
    controller.recovery_available.connect(notices.append)
    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    segmentation.fill = 223

    assert controller.generate_hypothesis() is None
    assert observer_saw_recovery == [True]
    qtbot.waitUntil(lambda: len(notices) == 1, timeout=2000)  # type: ignore[attr-defined]
    assert notices == [str(store.recovery_path(package))]


def test_failure_before_recovery_commit_restores_hypothesis_acceptance(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    assert not controller.accept_hypothesis()

    assert controller.project.model_dump(mode="json") == project_before
    assert not recovery.exists()


def test_failure_before_recovery_commit_restores_media_import(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = ProjectController(store=store, media_reader=StaticMediaReader())
    assert controller.create_project("Import Transaction", tmp_path) is not None
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    assert controller.import_media(tmp_path / "source.mov") is None

    assert controller.project.model_dump(mode="json") == project_before
    assert controller.active_shot is None
    assert not recovery.exists()


def test_failed_media_import_restores_reader_and_decoder_binding(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    original_reader = StaticMediaReader()
    candidate_reader = StaticMediaReader()

    def reader_for_path(path: Path, **kwargs: object) -> StaticMediaReader:
        del kwargs
        return candidate_reader if path.name == "candidate.mov" else original_reader

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    controller = ProjectController(store=store)
    assert controller.create_project("Reader Transaction", tmp_path) is not None
    assert controller.import_media(tmp_path / "original.mov") is not None
    assert controller._media_reader is original_reader

    package = controller.package_path
    assert package is not None
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    assert controller.import_media(tmp_path / "candidate.mov") is None

    assert controller.active_shot is not None
    assert controller.active_shot.media.source_path == str((tmp_path / "original.mov").resolve())
    assert controller._media_reader is original_reader
    assert controller._frame_decoder.reader is original_reader


def test_discard_recovery_rebinds_committed_media_reader(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    original_reader = StaticMediaReader()
    candidate_reader = StaticMediaReader()

    def reader_for_path(path: Path, **kwargs: object) -> StaticMediaReader:
        del kwargs
        return candidate_reader if path.name == "candidate.mov" else original_reader

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    (tmp_path / "original.mov").write_bytes(b"original")
    (tmp_path / "candidate.mov").write_bytes(b"candidate")
    controller = ProjectController(store=store)
    assert controller.create_project("Discard Reader", tmp_path) is not None
    assert controller.import_media(tmp_path / "original.mov") is not None
    package = controller.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert controller.import_media(tmp_path / "candidate.mov") is None
    assert controller._media_reader is candidate_reader
    assert store.has_recovery(package)

    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)
    assert controller.discard_recovery()
    assert controller.active_shot is not None
    assert controller.active_shot.media.source_path == str((tmp_path / "original.mov").resolve())
    assert controller._media_reader is original_reader
    assert controller._frame_decoder.reader is original_reader


def test_discard_recovery_requests_committed_master_frame(
    qtbot: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    original_reader = TaggedMediaReader(17)
    candidate_reader = TaggedMediaReader(203)
    original_path = tmp_path / "original.mov"
    candidate_path = tmp_path / "candidate.mov"
    original_path.write_bytes(b"original")
    candidate_path.write_bytes(b"candidate")

    def reader_for_path(path: Path, **kwargs: object) -> TaggedMediaReader:
        del kwargs
        return candidate_reader if path.name == candidate_path.name else original_reader

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    controller = ProjectController(store=store)
    assert controller.create_project("Discard Frame", tmp_path) is not None
    with qtbot.waitSignal(controller.frame_ready):  # type: ignore[attr-defined]
        assert controller.import_media(original_path) is not None
    package = controller.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert controller.import_media(candidate_path) is None
    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)

    with qtbot.waitSignal(controller.frame_ready) as blocker:  # type: ignore[attr-defined]
        assert controller.discard_recovery()

    frame_number, frame = blocker.args
    assert frame_number == 1
    assert int(frame[0, 0, 0]) == 17


def test_restore_recovery_requests_recovered_master_frame(
    qtbot: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    original_reader = TaggedMediaReader(17)
    candidate_reader = TaggedMediaReader(203)
    original_path = tmp_path / "original.mov"
    candidate_path = tmp_path / "candidate.mov"
    original_path.write_bytes(b"original")
    candidate_path.write_bytes(b"candidate")

    def reader_for_path(path: Path, **kwargs: object) -> TaggedMediaReader:
        del kwargs
        return candidate_reader if path.name == candidate_path.name else original_reader

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    controller = ProjectController(store=store)
    assert controller.create_project("Restore Frame", tmp_path) is not None
    with qtbot.waitSignal(controller.frame_ready):  # type: ignore[attr-defined]
        assert controller.import_media(original_path) is not None
    package = controller.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert controller.import_media(candidate_path) is None
    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)

    with qtbot.waitSignal(controller.frame_ready) as blocker:  # type: ignore[attr-defined]
        assert controller.restore_recovery()

    frame_number, frame = blocker.args
    assert frame_number == 1
    assert int(frame[0, 0, 0]) == 203


@pytest.mark.parametrize(
    ("resolution", "expected_pixel"),
    (("restore_recovery", 203), ("discard_recovery", 17)),
)
def test_open_project_recovery_resolution_keeps_final_decoder_request(
    resolution: str,
    expected_pixel: int,
    qtbot: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    original_path = tmp_path / "original.mov"
    candidate_path = tmp_path / "candidate.mov"
    original_path.write_bytes(b"original")
    candidate_path.write_bytes(b"candidate")
    factory_calls: list[Path] = []

    def reader_for_path(path: Path, **kwargs: object) -> TaggedMediaReader:
        del kwargs
        resolved = path.resolve()
        factory_calls.append(resolved)
        return TaggedMediaReader(203 if path.name == candidate_path.name else 17)

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    writer = ProjectController(store=store)
    assert writer.create_project("Open Recovery Frame", tmp_path) is not None
    with qtbot.waitSignal(writer.frame_ready):  # type: ignore[attr-defined]
        assert writer.import_media(original_path) is not None
    package = writer.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert writer.import_media(candidate_path) is None
    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)
    assert writer.shutdown()

    reopened = ProjectController(store=store)
    factory_calls.clear()

    def resolve_recovery(_journal_path: str) -> None:
        assert getattr(reopened, resolution)()

    reopened.recovery_available.connect(resolve_recovery)
    with qtbot.waitSignal(reopened.frame_ready) as blocker:  # type: ignore[attr-defined]
        opened = reopened.open_project(package)

    assert opened is reopened.project
    expected_path = candidate_path if resolution == "restore_recovery" else original_path
    assert factory_calls == [expected_path.resolve()]
    frame_number, frame = blocker.args
    assert frame_number == 1
    assert int(frame[0, 0, 0]) == expected_pixel


@pytest.mark.parametrize(
    ("invalid_state", "expected_state"),
    (("missing", MediaLinkState.MISSING), ("changed", MediaLinkState.CHANGED)),
)
def test_discard_recovery_revalidates_committed_media_before_request(
    invalid_state: str,
    expected_state: MediaLinkState,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    original_path = tmp_path / "original.mov"
    candidate_path = tmp_path / "candidate.mov"
    original_path.write_bytes(b"original")
    candidate_path.write_bytes(b"candidate")
    readers = {
        original_path.name: TaggedMediaReader(17),
        candidate_path.name: TaggedMediaReader(203),
    }

    def reader_for_path(path: Path, **kwargs: object) -> TaggedMediaReader:
        del kwargs
        return readers[path.name]

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    controller = ProjectController(store=store)
    assert controller.create_project("Discard Validation", tmp_path) is not None
    assert controller.import_media(original_path) is not None
    package = controller.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert controller.import_media(candidate_path) is None
    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)
    if invalid_state == "missing":
        original_path.unlink()
    else:
        readers[original_path.name] = TaggedMediaReader(
            17,
            fingerprint="sha256:changed",
        )

    requested: list[int] = []

    def record_request(
        frame_number: int,
        *,
        clear_depth_region: bool = True,
    ) -> bool:
        del clear_depth_region
        requested.append(frame_number)
        return True

    controller.request_frame = record_request  # type: ignore[method-assign]
    states: list[str] = []
    controller.media_link_state_changed.connect(lambda state, _message: states.append(state))

    assert controller.discard_recovery()

    assert controller.active_shot is not None
    assert controller.active_shot.media.link_state == expected_state
    assert states[-1] == expected_state.value
    assert not requested


def test_open_project_requests_master_zero_without_timeline_change(
    qtbot: object,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source_path = tmp_path / "single-frame.mov"
    source_path.write_bytes(b"single")
    writer = ProjectController(media_reader=TaggedMediaReader(61, frame_count=1))
    assert writer.create_project("Master Zero", tmp_path) is not None
    with qtbot.waitSignal(writer.frame_ready):  # type: ignore[attr-defined]
        assert writer.import_media(source_path) is not None
    package = writer.package_path
    assert package is not None
    assert writer.shutdown()

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(lambda _path, **_kwargs: TaggedMediaReader(61, frame_count=1)),
    )
    reopened = ProjectController()
    with qtbot.waitSignal(reopened.frame_ready) as blocker:  # type: ignore[attr-defined]
        assert reopened.open_project(package) is not None

    frame_number, frame = blocker.args
    assert frame_number == 0
    assert int(frame[0, 0, 0]) == 61


def test_media_decoder_construction_failure_leaves_previous_runtime_active(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original_reader = StaticMediaReader()
    candidate_reader = StaticMediaReader()

    def reader_for_path(path: Path, **kwargs: object) -> StaticMediaReader:
        del kwargs
        return candidate_reader if path.name == "candidate.mov" else original_reader

    monkeypatch.setattr(
        project_controller_module.MediaReaderFactory,
        "create",
        staticmethod(reader_for_path),
    )
    controller = ProjectController()
    assert controller.create_project("Decoder Transaction", tmp_path) is not None
    assert controller.import_media(tmp_path / "original.mov") is not None
    previous_decoder = controller._frame_decoder
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)

    class FailingFrameDecoder:
        def __init__(self, *args: object, **kwargs: object) -> None:
            del args, kwargs
            raise RuntimeError("simulated decoder construction failure")

    monkeypatch.setattr(
        project_controller_module,
        "FrameDecodeService",
        FailingFrameDecoder,
    )

    assert controller.import_media(tmp_path / "candidate.mov") is None
    assert controller._media_reader is original_reader
    assert controller._frame_decoder is previous_decoder
    assert controller._frame_decoder.reader is original_reader
    assert errors == ["simulated decoder construction failure"]


def test_failed_guidance_save_restores_depth_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    shot = controller.active_shot
    package = controller.package_path
    assert shot is not None
    assert package is not None
    original_intent = shot.smart_layers[0].artist_intent.model_copy(deep=True)
    depth_point = original_intent.points[0]
    proposal = DepthGuidanceProposal(
        frame_number=shot.master_frame,
        positive_points=(depth_point,),
        negative_points=(),
        bounding_region=original_intent.bounding_region,
        source_region_coverage=0.25,
    )
    original_keys = {guidance_point_key(depth_point)}
    controller._depth_guidance_keys = set(original_keys)
    controller._depth_bbox_owned = True
    controller._last_depth_guidance = proposal
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    manual_point = GuidancePoint(x=0.1, y=0.1, polarity="positive")
    assert controller.update_artist_guidance([manual_point], None) is None

    assert controller.active_shot is not None
    assert controller.active_shot.smart_layers[0].artist_intent == original_intent
    assert controller.depth_guidance_point_keys == frozenset(original_keys)
    assert controller.depth_bbox_owned
    assert controller.last_depth_guidance is proposal


def test_depth_ephemeral_reset_never_mutates_or_saves_artist_guidance(
    tmp_path: Path,
) -> None:
    controller = configured_controller(tmp_path)
    shot = controller.active_shot
    package = controller.package_path
    assert shot is not None
    assert package is not None
    point = shot.smart_layers[0].artist_intent.points[0]
    controller._depth_guidance_keys = {guidance_point_key(point)}
    controller._depth_bbox_owned = True
    project_before = controller.project.model_dump(mode="json")  # type: ignore[union-attr]
    manifest_before = (package / "manifest.json").read_bytes()

    controller._reset_depth_ephemeral()

    assert controller.project.model_dump(mode="json") == project_before  # type: ignore[union-attr]
    assert (package / "manifest.json").read_bytes() == manifest_before
    assert not controller.depth_guidance_point_keys
    assert not controller.depth_bbox_owned


def test_master_change_resets_depth_session_but_range_change_preserves_it(
    tmp_path: Path,
) -> None:
    controller = configured_controller(tmp_path)
    shot = controller.active_shot
    assert shot is not None
    intent = shot.smart_layers[0].artist_intent
    point = intent.points[0]
    proposal = DepthGuidanceProposal(
        frame_number=shot.master_frame,
        positive_points=(point,),
        negative_points=(),
        bounding_region=intent.bounding_region,
        source_region_coverage=0.25,
    )
    depth_frame = object()
    depth_region = object()
    controller._last_depth_frame = depth_frame  # type: ignore[assignment]
    controller._last_depth_region = depth_region  # type: ignore[assignment]
    controller._depth_guidance_keys = {guidance_point_key(point)}
    controller._depth_bbox_owned = True
    controller._last_depth_guidance = proposal
    cleared: list[bool] = []
    controller.depth_guidance_cleared.connect(lambda: cleared.append(True))

    # Range-only edits keep the same master-bound Depth Assist session.
    assert controller.update_shot_selection(0, 1, shot.master_frame)
    assert controller.last_depth_frame is depth_frame
    assert controller.last_depth_region is depth_region
    assert controller.last_depth_guidance is proposal
    assert controller.depth_guidance_point_keys == frozenset({guidance_point_key(point)})
    assert controller.depth_bbox_owned
    assert cleared == []

    # Changing the master preserves Artist Guidance but promotes any
    # Depth-owned items to manual guidance by clearing session provenance.
    assert controller.update_shot_selection(0, 1, 0)
    assert controller.last_depth_frame is None
    assert controller.last_depth_region is None
    assert controller.last_depth_guidance is None
    assert not controller.depth_guidance_point_keys
    assert not controller.depth_bbox_owned
    assert cleared == [True]
    updated = controller.active_shot
    assert updated is not None
    assert updated.smart_layers[0].artist_intent.points == [point]
    assert updated.smart_layers[0].artist_intent.bounding_region == intent.bounding_region


def test_failed_propagation_save_marks_diagnostics_uncommitted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    package = controller.package_path
    assert package is not None
    masks_before = set((package / "masks").glob("*.png"))
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )
    provenance = CapabilityProvenance(
        capability="temporal_propagation",
        adapter="save-failure-test",
        adapter_version="1",
    )
    results = tuple(
        PropagationResult(
            frame_number=frame_number,
            mask_reference="provider-owned.png",
            mask=np.full((8, 12), frame_number + 1, dtype=np.uint8),
            confidence=0.9,
            provenance=provenance,
        )
        for frame_number in (0, 2)
    )
    finished: list[str] = []
    failed: list[tuple[str, str]] = []
    controller.processing_finished.connect(finished.append)
    controller.processing_failed.connect(lambda name, message: failed.append((name, message)))
    controller._processing_snapshot = controller._processing_context()
    controller._job_completed(
        JobResult(
            "bidirectional_propagation",
            PropagationJobOutput(
                mask_results=results,
                skeleton_results=(),
                requested_frames=(0, 2),
            ),
        )
    )

    diagnostics = controller.last_propagation_diagnostics
    assert diagnostics is not None
    assert not diagnostics.complete
    assert diagnostics.materialized_file_count == 0
    assert set((package / "masks").glob("*.png")) == masks_before
    assert not finished
    assert len(failed) == 1
    assert failed[0][0] == "bidirectional_propagation"


def test_color_settings_transaction_exposes_recovery_commit(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    outcome = controller.update_project_color_settings(ProjectColorSettings(backend="ocio"))

    assert not outcome
    assert outcome.recovery_committed
    assert outcome.recovery_publication_state is RecoveryPublicationState.DURABILITY_CONFIRMED
    assert controller.project.color_settings == ProjectColorSettings(backend="ocio")
    recovered = store.load_recovery(package, lease=controller._package_lease)
    assert recovered.color_settings == controller.project.color_settings


def test_partial_preview_failure_restores_validation_and_removes_new_assets(
    tmp_path: Path,
) -> None:
    preview_store = FailSecondPreviewStore()
    controller = ProjectController(
        media_reader=StaticMediaReader(),
        preview_store=preview_store,
    )
    assert controller.create_project("Preview Transaction", tmp_path) is not None
    assert controller.import_media(tmp_path / "source.mov") is not None
    assert (
        controller.update_artist_guidance(
            [GuidancePoint(x=0.5, y=0.5, polarity="positive")],
            BoundingRegion(x=0.2, y=0.2, width=0.5, height=0.5),
        )
        is not None
    )
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    assert controller.set_validation_state(0, ValidationState.ACCEPTED)

    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    files_before = set((package / "previews").rglob("*.png"))

    assert not controller.set_validation_state(2, ValidationState.ACCEPTED)

    assert controller.project.model_dump(mode="json") == project_before
    assert set((package / "previews").rglob("*.png")) == files_before
    assert not list((package / "previews").rglob(".*.tmp"))


def test_hypothesis_domain_failure_restores_layer_and_removes_new_asset(
    tmp_path: Path,
) -> None:
    segmentation = ChangingSegmentation()
    controller = configured_controller(tmp_path, segmentation=segmentation)
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    files_before = set((package / "masks").rglob("*.png"))

    segmentation.confidence = 1.5
    assert controller.generate_hypothesis() is None

    assert controller.project.model_dump(mode="json") == project_before
    assert set((package / "masks").rglob("*.png")) == files_before
    assert not list((package / "masks").rglob(".*.tmp"))


def test_propagation_transition_failure_restores_layer_and_removes_new_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = configured_controller(tmp_path)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    files_before = set((package / "masks").rglob("*.png"))

    def fail_transition(layer: SmartLayer, **kwargs: object) -> None:
        del kwargs
        layer.version = 999
        raise ValueError("simulated propagation transition failure")

    monkeypatch.setattr(
        project_controller_module,
        "set_identity_lifecycle_from_observations",
        fail_transition,
    )
    assert controller.propagate_confirmed_identity() == []

    assert controller.project.model_dump(mode="json") == project_before
    assert set((package / "masks").rglob("*.png")) == files_before
    assert not list((package / "masks").rglob(".*.tmp"))


def test_propagation_post_write_exception_removes_new_asset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = configured_controller(tmp_path)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    package = controller.package_path
    shot = controller.active_shot
    assert package is not None
    assert shot is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    files_before = set((package / "masks").rglob("*.png"))
    provenance = CapabilityProvenance(
        capability="temporal_propagation",
        adapter="transaction-test",
        adapter_version="1",
    )
    results = [
        PropagationResult(
            frame_number=frame_number,
            mask_reference="provider-owned.png",
            mask=np.full((8, 12), frame_number + 1, dtype=np.uint8),
            confidence=0.9,
            provenance=provenance,
            is_validation_target=False,
        )
        for frame_number in (0, 2)
    ]

    def fail_replace(instance: object, **changes: object) -> object:
        del instance, changes
        raise RuntimeError("simulated post-write normalization failure")

    monkeypatch.setattr(project_controller_module, "replace", fail_replace)
    with pytest.raises(RuntimeError, match="post-write normalization"):
        controller._commit_propagation(results, requested_frames=[0, 2])

    assert controller.project.model_dump(mode="json") == project_before
    assert set((package / "masks").rglob("*.png")) == files_before
    assert not list((package / "masks").rglob(".*.tmp"))
    assert controller.last_propagation_diagnostics is not None
    assert not controller.last_propagation_diagnostics.complete


def test_correction_transition_failure_restores_layer_and_removes_new_asset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    controller = configured_controller(tmp_path)
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    package = controller.package_path
    assert package is not None
    assert controller.project is not None
    project_before = controller.project.model_dump(mode="json")
    files_before = set((package / "masks").rglob("*.png"))

    def fail_transition(layer: SmartLayer, **kwargs: object) -> None:
        del kwargs
        layer.version = 999
        raise ValueError("simulated correction transition failure")

    monkeypatch.setattr(
        project_controller_module,
        "apply_frame_correction_transition",
        fail_transition,
    )
    corrected = controller.apply_frame_correction(
        0,
        [GuidancePoint(x=0.45, y=0.45, polarity="positive")],
        None,
    )
    assert corrected is None

    assert controller.project.model_dump(mode="json") == project_before
    assert set((package / "masks").rglob("*.png")) == files_before
    assert not list((package / "masks").rglob(".*.tmp"))


def test_non_master_fusion_accept_uses_one_atomic_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = ProjectController(store=store, media_reader=StaticMediaReader())
    assert controller.create_project("Atomic Fusion", tmp_path) is not None
    shot = controller.import_media(tmp_path / "source.mov")
    assert shot is not None
    shoulder = SkeletonJoint(x=0.4, y=0.3, label="left_shoulder")
    wrist = SkeletonJoint(x=0.6, y=0.65, label="left_wrist")
    artist = SkeletonGuidance(
        joints=[shoulder, wrist],
        bones=[SkeletonBone(start_joint_id=shoulder.id, end_joint_id=wrist.id)],
    )
    assert controller.update_artist_guidance([], None, artist) is not None
    assert controller.generate_hypothesis() is not None
    assert controller.accept_hypothesis()
    assert controller.propagate_confirmed_identity()
    detected = SkeletonGuidance(
        joints=[
            SkeletonJoint(x=0.42, y=0.32, label="left_shoulder"),
            SkeletonJoint(x=0.63, y=0.68, label="left_wrist"),
        ]
    )
    candidate = controller.propose_skeleton_fusion(
        frame_number=0,
        detected_skeleton=detected,
        joint_confidences={"left_shoulder": 0.9, "left_wrist": 0.85},
        depth_confidences=None,
        provenance=CapabilityProvenance(
            capability="skeleton_detection",
            adapter="atomic-fusion-test",
            adapter_version="1",
        ),
    )
    assert candidate is not None
    package = controller.package_path
    assert package is not None
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace
    recovery_commits = 0

    def fail_second_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal recovery_commits
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            recovery_commits += 1
            if recovery_commits == 2:
                raise PermissionError("a second save would make review non-atomic")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_second_recovery_commit,
    )

    assert controller.review_skeleton_fusion(candidate.id, accept=True)
    assert recovery_commits == 1
    committed_layer = (
        store.load(
            package,
            lease=controller._package_lease,
        )
        .sequences[0]
        .shots[0]
        .smart_layers[0]
    )
    assert committed_layer.skeleton_fusion_candidates[0].status == "accepted"
    assert [item.frame_number for item in committed_layer.skeleton_corrections] == [0]


def test_recovery_backed_render_protection_is_not_rolled_back(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    assert controller.generate_hypothesis() is not None
    render = attach_render(controller)
    package = controller.package_path
    assert package is not None
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert not controller.set_render_protected(render.version, True)

    assert render.protected
    assert (
        not store.load(
            package,
            lease=controller._package_lease,
        )
        .sequences[0]
        .shots[0]
        .smart_layers[0]
        .renders[0]
        .protected
    )
    assert (
        store.load_recovery(
            package,
            lease=controller._package_lease,
        )
        .sequences[0]
        .shots[0]
        .smart_layers[0]
        .renders[0]
        .protected
    )


def test_recovery_backed_render_commit_preserves_new_render_assets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    hypothesis = controller.generate_hypothesis()
    assert hypothesis is not None
    package = controller.package_path
    shot = controller.active_shot
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    staging = tmp_path / "render-staging"
    staging_lease = ActiveDirectoryLease.create(staging)
    (staging / "frame_000000.png").write_bytes(b"new render frame")
    output = SmartLayerRenderJobOutput(
        shot_id=shot.id,
        layer_id=layer.id,
        layer_version=layer.version,
        render_version=1,
        staging_path=staging,
        frames=(
            ExtractionPreview(
                frame_number=0,
                image_reference="frame_000000.png",
                mask_reference=hypothesis.mask_reference,
            ),
        ),
        staging_lease=staging_lease,
    )
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    controller._commit_smart_layer_render(output)

    final_path = package / "renders" / "v0001"
    assert final_path.is_dir()
    assert not (final_path / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert not staging.exists()
    assert len(layer.renders) == 1
    assert (
        not store.load(
            package,
            lease=controller._package_lease,
        )
        .sequences[0]
        .shots[0]
        .smart_layers[0]
        .renders
    )
    recovered = store.load_recovery(package, lease=controller._package_lease)
    assert len(recovered.sequences[0].shots[0].smart_layers[0].renders) == 1
    assert controller.project is not None
    assert controller.project.model_dump(mode="json") == recovered.model_dump(mode="json")
    assert controller.last_render_color_policy == "preview"

    monkeypatch.setattr(json_store_module, "rename_no_replace", real_rename)
    assert controller.discard_recovery()
    committed_layer = controller.active_shot.smart_layers[0]  # type: ignore[union-attr]
    assert not committed_layer.renders
    assert controller.last_render_color_policy is None
    assert controller._next_render_version(committed_layer) == 2

    # Any lexical vNNNN entry reserves its number, even if it is an orphaned
    # file rather than a valid render directory.
    (package / "renders" / "v0002").write_bytes(b"reserved")
    assert controller._next_render_version(committed_layer) == 3


def test_render_commit_refuses_unleased_staging_without_deleting_it(tmp_path: Path) -> None:
    controller = configured_controller(tmp_path)
    assert controller.generate_hypothesis() is not None
    shot = controller.active_shot
    assert shot is not None
    layer = shot.smart_layers[0]
    staging = tmp_path / "unverified-render-staging"
    staging.mkdir()
    sentinel = staging / "frame_000000.png"
    sentinel.write_bytes(b"preserve unverified data")
    errors: list[str] = []
    controller.error_occurred.connect(errors.append)
    output = SmartLayerRenderJobOutput(
        shot_id=shot.id,
        layer_id=layer.id,
        layer_version=layer.version,
        render_version=1,
        staging_path=staging,
        frames=(),
    )

    assert not controller._commit_smart_layer_render(output)

    assert sentinel.read_bytes() == b"preserve unverified data"
    assert any("ownership could not be verified" in message for message in errors)


def test_render_save_failure_before_recovery_commit_removes_owned_final(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    hypothesis = controller.generate_hypothesis()
    assert hypothesis is not None
    package = controller.package_path
    shot = controller.active_shot
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    staging = tmp_path / "leased-render-staging"
    staging_lease = ActiveDirectoryLease.create(staging)
    (staging / "frame_000000.png").write_bytes(b"uncommitted render")
    output = SmartLayerRenderJobOutput(
        shot_id=shot.id,
        layer_id=layer.id,
        layer_version=layer.version,
        render_version=1,
        staging_path=staging,
        frames=(
            ExtractionPreview(
                frame_number=0,
                image_reference="frame_000000.png",
                mask_reference=hypothesis.mask_reference,
            ),
        ),
        staging_lease=staging_lease,
    )
    recovery = store.recovery_path(package)
    real_rename = json_store_module._rename_recovery_no_replace

    def fail_recovery_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if _replace_target_matches(target, recovery, dst_dir_fd=destination_dir_fd):
            raise PermissionError("simulated recovery commit failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "_rename_recovery_no_replace",
        fail_recovery_commit,
    )

    assert not controller._commit_smart_layer_render(output)

    assert not (package / "renders" / "v0001").exists()
    assert not layer.renders
    assert not staging_lease.active


def test_recovery_backed_render_deletion_keeps_committed_asset_available(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    assert controller.generate_hypothesis() is not None
    render = attach_render(controller)
    package = controller.package_path
    assert package is not None
    render_path = package / Path(render.frames[0].image_reference).parent
    backup = package.with_name(f"{package.name}.backup")
    real_rename = json_store_module.rename_no_replace

    def fail_before_package_commit(
        source: str | os.PathLike[str],
        target: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        if Path(target).name == backup.name:
            raise PermissionError("simulated pre-commit save failure")
        real_rename(
            source,
            target,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        json_store_module,
        "rename_no_replace",
        fail_before_package_commit,
    )
    assert not controller.delete_smart_layer_render(render.version)

    shot = controller.active_shot
    assert shot is not None
    assert not shot.smart_layers[0].renders
    assert render_path.is_dir()
    assert (
        len(
            store.load(
                package,
                lease=controller._package_lease,
            )
            .sequences[0]
            .shots[0]
            .smart_layers[0]
            .renders
        )
        == 1
    )
    assert (
        not store.load_recovery(
            package,
            lease=controller._package_lease,
        )
        .sequences[0]
        .shots[0]
        .smart_layers[0]
        .renders
    )


def test_render_finalization_failure_removes_owned_final_directory(tmp_path: Path) -> None:
    controller = configured_controller(tmp_path)
    assert controller.generate_hypothesis() is not None
    package = controller.package_path
    shot = controller.active_shot
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    staging = tmp_path / "empty-render-staging"
    staging_lease = ActiveDirectoryLease.create(staging)
    output = SmartLayerRenderJobOutput(
        shot_id=shot.id,
        layer_id=layer.id,
        layer_version=layer.version,
        render_version=1,
        staging_path=staging,
        frames=(),
        staging_lease=staging_lease,
    )
    errors: list[str] = []
    finished: list[str] = []
    failed: list[tuple[str, str]] = []
    controller.error_occurred.connect(errors.append)
    controller.processing_finished.connect(finished.append)
    controller.processing_failed.connect(lambda name, message: failed.append((name, message)))
    controller._processing_snapshot = controller._processing_context()

    controller._job_completed(JobResult("smart_layer_render", output))

    assert not staging.exists()
    assert not (package / "renders" / "v0001").exists()
    assert not layer.renders
    assert any("no frame assets" in message for message in errors)
    assert not finished
    assert len(failed) == 1
    assert failed[0][0] == "smart_layer_render"


def test_render_staging_cleanup_requires_exact_name_inactive_lock_and_no_recovery(
    tmp_path: Path,
) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    project = controller.project
    assert package is not None
    assert project is not None
    renders = package / "renders"
    inactive = renders / f".staging_v0001_{'a' * 32}"
    active = renders / f".staging_bg_v0002_{'b' * 32}"
    near_miss = renders / f".staging_v2_{'c' * 32}"
    inactive_lease = ActiveDirectoryLease.create(inactive)
    active_lease = ActiveDirectoryLease.create(active)
    near_lease = ActiveDirectoryLease.create(near_miss)
    inactive_lease.release(remove_marker=False)
    near_lease.release(remove_marker=False)

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert not inactive.exists()
    assert active.is_dir()
    assert near_miss.is_dir()

    active_lease.release(remove_marker=False)
    recovery = store.recovery_path(package)
    recovery.write_text("not valid json", encoding="utf-8")
    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )
    assert active.is_dir()

    recovery.unlink()
    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )
    assert not active.exists()
    assert near_miss.is_dir()


def test_render_staging_cleanup_preserves_manifest_reference_and_symlink(
    tmp_path: Path,
) -> None:
    controller = configured_controller(tmp_path)
    package = controller.package_path
    project = controller.project
    shot = controller.active_shot
    assert package is not None
    assert project is not None
    assert shot is not None
    renders = package / "renders"
    referenced = renders / f".staging_v0003_{'d' * 32}"
    referenced_lease = ActiveDirectoryLease.create(referenced)
    (referenced / "frame.png").write_bytes(b"recovery candidate")
    referenced_lease.release(remove_marker=False)
    shot.smart_layers[
        0
    ].object_identity.confirmed_subject_reference = f"renders/{referenced.name}/frame.png"
    outside = tmp_path / "outside-render"
    outside.mkdir()
    sentinel = outside / "sentinel.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    linked = renders / f".staging_v0004_{'e' * 32}"
    try:
        linked.symlink_to(outside, target_is_directory=True)
    except OSError:
        return

    controller._cleanup_orphaned_render_staging(
        package,
        project,
        minimum_age_seconds=0,
    )

    assert referenced.is_dir()
    assert linked.is_symlink()
    assert sentinel.read_text(encoding="utf-8") == "preserve"


def test_render_staging_reference_scan_includes_mapping_keys(tmp_path: Path) -> None:
    package = tmp_path / "KeyReference.nova"
    staging = package / "renders" / f".staging_v0006_{'f' * 32}"

    assert ProjectController._project_value_references_directory(
        {f"renders/{staging.name}/frame.png": "sha256-value"},
        package_path=package,
        directory=staging,
    )


def test_open_project_cleans_old_inactive_render_staging(tmp_path: Path) -> None:
    store = JsonProjectStore()
    controller = configured_controller(tmp_path, store=store)
    package = controller.package_path
    assert package is not None
    staging = package / "renders" / f".staging_v0005_{'f' * 32}"
    lease = ActiveDirectoryLease.create(staging)
    (staging / "frame.png").write_bytes(b"orphan")
    lease.release(remove_marker=False)
    for item in staging.rglob("*"):
        os.utime(item, (1, 1), follow_symlinks=False)
    os.utime(staging, (1, 1))
    assert controller.shutdown()
    reopened = ProjectController(store=store, media_reader=StaticMediaReader())

    assert reopened.open_project(package) is not None

    assert not staging.exists()
    assert reopened.shutdown()


def test_render_delete_rejects_another_versions_directory(tmp_path: Path) -> None:
    controller = configured_controller(tmp_path)
    hypothesis = controller.generate_hypothesis()
    package = controller.package_path
    shot = controller.active_shot
    assert hypothesis is not None
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    shared_reference = "renders/v0002/frame_000000.png"
    shared_path = package / shared_reference
    shared_path.parent.mkdir(parents=True)
    shared_path.write_bytes(b"protected render")
    malformed = SmartLayerRender(
        version=1,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=shared_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={shared_reference: "malformed"},
    )
    protected = SmartLayerRender(
        version=2,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=shared_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={shared_reference: "protected"},
        protected=True,
    )
    layer.renders = [malformed, protected]

    assert not controller.delete_smart_layer_render(1)
    assert shared_path.read_bytes() == b"protected render"
    assert layer.renders == [malformed, protected]


def test_render_delete_rejects_nested_assets_owned_by_another_render(
    tmp_path: Path,
) -> None:
    controller = configured_controller(tmp_path)
    hypothesis = controller.generate_hypothesis()
    package = controller.package_path
    shot = controller.active_shot
    assert hypothesis is not None
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    direct_reference = "renders/v0001/frame_000000.png"
    nested_reference = "renders/v0001/nested/frame_000000.png"
    direct_path = package / direct_reference
    nested_path = package / nested_reference
    nested_path.parent.mkdir(parents=True)
    direct_path.write_bytes(b"render one")
    nested_path.write_bytes(b"protected nested asset")
    render_one = SmartLayerRender(
        version=1,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=direct_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={direct_reference: "one"},
    )
    protected = SmartLayerRender(
        version=2,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=nested_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={nested_reference: "nested"},
        protected=True,
    )
    layer.renders = [render_one, protected]

    assert not controller.delete_smart_layer_render(1)
    assert direct_path.read_bytes() == b"render one"
    assert nested_path.read_bytes() == b"protected nested asset"
    assert layer.renders == [render_one, protected]


def test_render_delete_rejects_symlink_alias_used_by_another_render(
    tmp_path: Path,
) -> None:
    controller = configured_controller(tmp_path)
    hypothesis = controller.generate_hypothesis()
    package = controller.package_path
    shot = controller.active_shot
    assert hypothesis is not None
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    direct_reference = "renders/v0001/frame_000000.png"
    alias_reference = "renders/v0001/shared/frame_000000.png"
    direct_path = package / direct_reference
    target_path = package / "renders/v0002/frame_000000.png"
    direct_path.parent.mkdir(parents=True)
    target_path.parent.mkdir(parents=True)
    direct_path.write_bytes(b"render one")
    target_path.write_bytes(b"protected target")
    (package / "renders/v0001/shared").symlink_to(
        Path("../v0002"),
        target_is_directory=True,
    )
    render_one = SmartLayerRender(
        version=1,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=direct_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={direct_reference: "one"},
    )
    protected = SmartLayerRender(
        version=2,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=alias_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={alias_reference: "protected"},
        protected=True,
    )
    layer.renders = [render_one, protected]

    assert not controller.delete_smart_layer_render(1)
    assert direct_path.read_bytes() == b"render one"
    assert target_path.read_bytes() == b"protected target"
    assert (package / "renders/v0001/shared").is_symlink()
    assert layer.renders == [render_one, protected]


def test_render_delete_rejects_reference_from_another_shot(tmp_path: Path) -> None:
    controller = configured_controller(tmp_path)
    hypothesis = controller.generate_hypothesis()
    package = controller.package_path
    project = controller.project
    shot = controller.active_shot
    assert hypothesis is not None
    assert package is not None
    assert project is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    direct_reference = "renders/v0001/frame_000000.png"
    nested_reference = "renders/v0001/other-shot/frame_000000.png"
    direct_path = package / direct_reference
    nested_path = package / nested_reference
    nested_path.parent.mkdir(parents=True)
    direct_path.write_bytes(b"active shot")
    nested_path.write_bytes(b"other shot")
    render_one = SmartLayerRender(
        version=1,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=direct_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={direct_reference: "active"},
    )
    other_render = SmartLayerRender(
        version=7,
        source_layer_version=1,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=nested_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={nested_reference: "other"},
        protected=True,
    )
    layer.renders = [render_one]
    other_layer = SmartLayer(
        artist_intent=layer.artist_intent.model_copy(deep=True),
        renders=[other_render],
    )
    other_shot = Shot(
        name="Other Shot",
        media=shot.media.model_copy(deep=True),
        range_start=shot.range_start,
        range_end=shot.range_end,
        master_frame=shot.master_frame,
        smart_layers=[other_layer],
    )
    project.sequences.append(Sequence(name="Other Sequence", shots=[other_shot]))

    assert not controller.delete_smart_layer_render(1)
    assert direct_path.read_bytes() == b"active shot"
    assert nested_path.read_bytes() == b"other shot"
    assert layer.renders == [render_one]
    assert other_layer.renders == [other_render]


def test_render_delete_rejects_non_render_manifest_reference(tmp_path: Path) -> None:
    controller = configured_controller(tmp_path)
    hypothesis = controller.generate_hypothesis()
    package = controller.package_path
    shot = controller.active_shot
    assert hypothesis is not None
    assert package is not None
    assert shot is not None
    layer = shot.smart_layers[0]
    direct_reference = "renders/v0001/frame_000000.png"
    shared_reference = "renders/v0001/shared_mask.png"
    preview_reference = "previews/extraction.png"
    direct_path = package / direct_reference
    shared_path = package / shared_reference
    preview_path = package / preview_reference
    direct_path.parent.mkdir(parents=True)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    direct_path.write_bytes(b"render")
    shared_path.write_bytes(b"shared mask")
    preview_path.write_bytes(b"preview")
    render = SmartLayerRender(
        version=1,
        source_layer_version=layer.version,
        frame_start=0,
        frame_end=0,
        frames=[
            ExtractionPreview(
                frame_number=0,
                image_reference=direct_reference,
                mask_reference=hypothesis.mask_reference,
            )
        ],
        checksums={direct_reference: "render"},
    )
    layer.renders = [render]
    layer.extraction_previews = [
        ExtractionPreview(
            frame_number=0,
            image_reference=preview_reference,
            mask_reference=shared_reference,
        )
    ]

    assert not controller.delete_smart_layer_render(1)
    assert direct_path.read_bytes() == b"render"
    assert shared_path.read_bytes() == b"shared mask"
    assert layer.renders == [render]
