from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import pytest

import nova_layer.adapters.persistence.json_store as json_store_module
from nova_layer import host_session
from nova_layer.adapters.persistence.json_store import (
    JsonProjectStore,
    ProjectStoreError,
    RecoveryPublicationState,
)
from nova_layer.domain.models import (
    AlphaExtractionRecord,
    ArtistIntent,
    BoundingRegion,
    CapabilityProvenance,
    ExtractionPreview,
    FrameResult,
    GuidancePoint,
    MaturityState,
    MediaLinkState,
    MediaReference,
    Project,
    ReasoningDecision,
    Sequence,
    Shot,
    SmartLayer,
    SmartLayerRender,
    ValidationState,
)
from nova_layer.host.adapters import NukeHostAdapter
from nova_layer.host.session import HOST_API_VERSION, HeadlessHostSession, HostSessionError
from nova_layer.ports.media import MediaInfo


class FakeMediaReader:
    def __init__(
        self, fingerprint: str = "sha256:original", frame_count: int = 100,
        width: int = 1920,
    ) -> None:
        self.fingerprint = fingerprint
        self.frame_count = frame_count
        self.width = width

    def inspect(self, path: Path) -> MediaInfo:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Media file does not exist: {resolved}")
        return MediaInfo(
            path=resolved,
            fingerprint=self.fingerprint,
            frame_count=self.frame_count,
            frame_rate=24.0,
            width=self.width,
            height=1080,
            time_base="1/24",
            pixel_format="yuv420p",
        )

    def read_frame(self, path: Path, frame_number: int) -> np.ndarray:
        del path
        return np.zeros((1080, 1920, 3), dtype=np.uint8)


def _project(*, source_path: str | None = "/tmp/source.mov") -> Project:
    media = MediaReference(
        relative_path="media/source.mov",
        source_path=source_path,
        fingerprint="sha256:original",
        frame_count=100,
        frame_rate=24.0,
        width=1920,
        height=1080,
    )
    intent = ArtistIntent(
        master_frame=50,
        points=[GuidancePoint(x=0.5, y=0.5, polarity="positive")],
        bounding_region=BoundingRegion(x=0.2, y=0.2, width=0.4, height=0.5),
    )
    layer = SmartLayer(artist_intent=intent)
    shot = Shot(
        media=media,
        range_start=10,
        range_end=90,
        master_frame=50,
        smart_layers=[layer],
    )
    return Project(name="NOVA Test", sequences=[Sequence(shots=[shot])])


def _make_promotable(project: Project) -> None:
    layer = project.sequences[0].shots[0].smart_layers[0]
    provenance = CapabilityProvenance(
        capability="interactive_segmentation",
        adapter="test",
        adapter_version="1.0",
    )
    layer.object_identity.maturity_state = MaturityState.VALIDATED
    layer.frame_results = [
        FrameResult(
            frame_number=frame,
            direction=direction,
            mask_reference=f"masks/{frame}.png",
            confidence=0.9,
            validation_state=ValidationState.ACCEPTED,
            provenance=provenance,
        )
        for frame, direction in ((10, "backward"), (50, "master"), (90, "forward"))
    ]
    layer.renders = [
        SmartLayerRender(
            version=1,
            source_layer_version=layer.version,
            frame_start=10,
            frame_end=90,
            alpha_extraction=AlphaExtractionRecord(
                recipe=layer.alpha_extraction_recipe, algorithm="direct_mask_rgba_v1",
                provider_id="nova.compose_rgba", provider_version="1",
            ),
            frames=[
                ExtractionPreview(
                    frame_number=number,
                    image_reference=f"renders/v0001/frame_{number:06d}.png",
                    mask_reference=f"masks/{number}.png",
                )
                for number in range(10, 91)
            ],
            checksums={
                f"renders/v0001/frame_{number:06d}.png": sha256(
                    f"mock-render-{number}".encode()
                ).hexdigest()
                for number in range(10, 91)
            },
        )
    ]


def _write_mock_render_assets(package: Path, layer: SmartLayer) -> None:
    for frame in layer.renders[0].frames:
        target = package / frame.image_reference
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(f"mock-render-{frame.frame_number}".encode())


def test_single_file_vfx_nova_is_rejected_without_modification(tmp_path: Path) -> None:
    vfx_project = tmp_path / "legacy.nova"
    original = b'{"version": 1, "project_name": "legacy", "layer_count": 3}'
    vfx_project.write_bytes(original)
    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        with pytest.raises(HostSessionError, match="separate format"):
            session.open_project(vfx_project)
    assert vfx_project.read_bytes() == original
    assert [item.name for item in tmp_path.iterdir()] == ["legacy.nova"]


def test_headless_host_session_reports_status(tmp_path: Path) -> None:
    package = tmp_path / "demo.nova"
    media = tmp_path / "source.mov"
    media.write_bytes(b"source")
    JsonProjectStore().save(_project(source_path=str(media)), package)
    session = HeadlessHostSession(media_reader=FakeMediaReader())
    session.open_project(package)
    status = session.status()

    assert status["open"] is True
    assert status["host_api_version"] == HOST_API_VERSION
    assert status["project"]["name"] == "NOVA Test"
    assert status["shot"]["master_frame"] == 50
    assert status["media"]["link_state"] == MediaLinkState.LINKED.value
    assert status["production_ready"]["eligible"] is False


def test_headless_save_preserves_pending_recovery(tmp_path: Path) -> None:
    package = tmp_path / "pending-recovery.nova"
    media = tmp_path / "source.mov"
    media.write_bytes(b"source")
    store = JsonProjectStore()
    committed = _project(source_path=str(media))
    store.save(committed, package)
    recovered = committed.model_copy(deep=True)
    recovered.name = "Recovered edit"
    recovery_path = store.recovery_path(package)
    recovery_path.write_text(recovered.model_dump_json(indent=2), encoding="utf-8")
    recovery_before = recovery_path.read_bytes()

    with HeadlessHostSession(store=store, media_reader=FakeMediaReader()) as session:
        opened = session.open_project(package)
        opened.name = "Headless edit"

        with pytest.raises(HostSessionError, match="recovery journal is pending"):
            session.save()

        assert recovery_path.read_bytes() == recovery_before
        assert store.load_recovery(package, lease=session._package_lease).name == "Recovered edit"
        assert store.load(package, lease=session._package_lease).name == committed.name


def test_headless_relink_rolls_back_while_recovery_is_pending(tmp_path: Path) -> None:
    package = tmp_path / "pending-recovery-relink.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"source")
    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"replacement")
    store = JsonProjectStore()
    committed = _project(source_path=str(source))
    store.save(committed, package)
    recovery_path = store.recovery_path(package)
    recovery_path.write_text(committed.model_dump_json(indent=2), encoding="utf-8")
    recovery_before = recovery_path.read_bytes()

    with HeadlessHostSession(store=store, media_reader=FakeMediaReader()) as session:
        opened = session.open_project(package)
        before_relink = opened.model_copy(deep=True)
        session._media_reader = FakeMediaReader(fingerprint="sha256:replacement")

        with pytest.raises(HostSessionError, match="recovery journal is pending"):
            session.relink_media(replacement, accept_changed=True)

        assert session.project == before_relink
        assert recovery_path.read_bytes() == recovery_before


def test_headless_relink_preserves_recovery_created_after_precheck(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "racing-recovery-relink.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"source")
    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"replacement")
    store = JsonProjectStore()
    committed = _project(source_path=str(source))
    store.save(committed, package)
    recovery = store.recovery_path(package)
    manifest_before = (package / "manifest.json").read_bytes()
    foreign_payload = b'{"owner":"external-host"}\n'
    real_write = json_store_module._write_exclusive_text

    with HeadlessHostSession(store=store, media_reader=FakeMediaReader()) as session:
        opened = session.open_project(package)
        project_before_relink = opened.model_copy(deep=True)
        session._media_reader = FakeMediaReader(fingerprint="sha256:replacement")

        def publish_foreign_after_owned_temp(
            path: Path,
            text: str,
            *,
            parent_descriptor: int | None = None,
        ) -> None:
            real_write(path, text, parent_descriptor=parent_descriptor)
            if path.name.startswith(f".{recovery.name}.") and path.name.endswith(".tmp"):
                real_write(
                    recovery,
                    foreign_payload.decode("utf-8"),
                    parent_descriptor=parent_descriptor,
                )

        monkeypatch.setattr(
            json_store_module,
            "_write_exclusive_text",
            publish_foreign_after_owned_temp,
        )

        with pytest.raises(HostSessionError, match="Could not save project") as caught:
            session.relink_media(replacement, accept_changed=True)

        cause = caught.value.__cause__
        assert isinstance(cause, ProjectStoreError)
        assert cause.recovery_publication_state is RecoveryPublicationState.NONE
        assert not cause.recovery_committed
        assert session.project == project_before_relink
        assert (package / "manifest.json").read_bytes() == manifest_before
        assert recovery.read_bytes() == foreign_payload


def test_headless_host_session_relink_and_promote(tmp_path: Path) -> None:
    package = tmp_path / "demo.nova"
    project = _project(source_path=str(tmp_path / "missing.mov"))
    _make_promotable(project)
    JsonProjectStore().save(project, package)
    _write_mock_render_assets(package, project.sequences[0].shots[0].smart_layers[0])
    reader = FakeMediaReader()
    session = HeadlessHostSession(media_reader=reader)
    session.open_project(package)
    assert session.status()["media"]["link_state"] == MediaLinkState.MISSING.value

    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"fake")
    result = session.relink_media(replacement)
    assert result["link_state"] == MediaLinkState.LINKED.value
    assert result["accepted_changed_fingerprint"] is False
    assert result["requires_new_hypothesis"] is False
    assert session.status()["production_ready"]["eligible"] is True
    promoted = session.promote_production_ready()
    assert promoted["maturity_state"] == MaturityState.PRODUCTION_READY.value
    session.close()
    reloaded = HeadlessHostSession(media_reader=reader)
    reloaded.open_project(package)
    assert (
        reloaded.status()["smart_layer"]["maturity_state"] == MaturityState.PRODUCTION_READY.value
    )


def test_changed_media_relink_revokes_active_approval_and_keeps_render_history(
    tmp_path: Path,
) -> None:
    package = tmp_path / "changed-media.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"original")
    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"replacement")
    project = _project(source_path=str(source))
    _make_promotable(project)
    shot = project.sequences[0].shots[0]
    second = SmartLayer(artist_intent=ArtistIntent(master_frame=50))
    second.object_identity.maturity_state = MaturityState.VALIDATED
    second.object_identity.confirmed_subject_reference = "masks/other.png"
    second.renders.append(SmartLayerRender(version=1, frame_start=10, frame_end=90, frames=[]))
    shot.smart_layers.append(second)
    before = shot.smart_layers[0]
    original_render = before.renders[0].model_copy(deep=True)
    JsonProjectStore().save(project, package)

    with HeadlessHostSession(media_reader=FakeMediaReader("sha256:replacement")) as session:
        session.open_project(package)
        result = session.relink_media(replacement, accept_changed=True)
        assert result["requires_new_hypothesis"] is True
        layer = session.project.sequences[0].shots[0].smart_layers[0]
        assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
        assert layer.frame_results == []
        assert layer.renders == [original_render]
        assert layer.version == before.version + 1
        assert layer.reasoning_history[-1].decision is (
            ReasoningDecision.MEDIA_CHANGED_REQUIRES_NEW_HYPOTHESIS
        )
        second_after = session.project.sequences[0].shots[0].smart_layers[1]
        assert second_after.object_identity.maturity_state is MaturityState.HYPOTHESIS
        assert second_after.object_identity.confirmed_subject_reference is None
        assert len(second_after.renders) == 1
        assert second_after.version == second.version + 1
        assert not session.status()["production_ready"]["eligible"]
        with pytest.raises(HostSessionError, match="validated"):
            session.promote_production_ready()

    restored = JsonProjectStore().load(package)
    restored_layer = restored.sequences[0].shots[0].smart_layers[0]
    assert restored_layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
    assert restored_layer.renders == [original_render]
    assert restored.schema_version == "1.8"


def test_same_content_relink_preserves_active_approval(tmp_path: Path) -> None:
    package = tmp_path / "same-media.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"original")
    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"same content")
    project = _project(source_path=str(source))
    _make_promotable(project)
    JsonProjectStore().save(project, package)

    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(package)
        result = session.relink_media(replacement)
        assert result["requires_new_hypothesis"] is False
        layer = session.project.sequences[0].shots[0].smart_layers[0]
        assert layer.object_identity.maturity_state is MaturityState.VALIDATED
        assert len(layer.frame_results) == 3
        assert layer.version == 1
        assert layer.reasoning_history == []


def test_same_fingerprint_changed_geometry_requires_review_and_invalidates_approval(
    tmp_path: Path,
) -> None:
    package = tmp_path / "changed-geometry.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"original")
    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"replacement")
    project = _project(source_path=str(source))
    _make_promotable(project)
    original_render = project.sequences[0].shots[0].smart_layers[0].renders[0].model_copy(deep=True)
    JsonProjectStore().save(project, package)

    reader = FakeMediaReader(width=1280)
    with HeadlessHostSession(media_reader=reader) as session:
        session.open_project(package)
        assert session.validate_media_link()["link_state"] == MediaLinkState.CHANGED.value
        with pytest.raises(HostSessionError, match="accept_changed=true"):
            session.relink_media(replacement)
        result = session.relink_media(replacement, accept_changed=True)
        assert result["accepted_changed_fingerprint"] is False
        assert result["accepted_changed_metadata"] is True
        assert result["requires_new_hypothesis"] is True
        layer = session.project.sequences[0].shots[0].smart_layers[0]
        assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
        assert layer.frame_results == []
        assert layer.renders == [original_render]

    restored = JsonProjectStore().load(package)
    assert restored.sequences[0].shots[0].media.width == 1280
    assert restored.sequences[0].shots[0].smart_layers[0].renders == [original_render]


@pytest.mark.parametrize("damage", ["corrupt", "missing", "symlink_loop", "symlink_escape"])
def test_headless_promotion_rejects_damaged_render(
    tmp_path: Path, damage: str,
) -> None:
    package = tmp_path / "damaged.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"source")
    project = _project(source_path=str(source))
    _make_promotable(project)
    layer = project.sequences[0].shots[0].smart_layers[0]
    JsonProjectStore().save(project, package)
    _write_mock_render_assets(package, layer)
    target = package / layer.renders[0].frames[0].image_reference
    if damage == "corrupt":
        target.write_bytes(b"damaged")
    else:
        target.unlink()
        if damage == "symlink_loop":
            target.symlink_to(target.name)
        elif damage == "symlink_escape":
            target.symlink_to(source)

    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(package)
        readiness = session.status()["production_ready"]
        assert not readiness["eligible"]
        assert any("Render integrity verification failed" in item for item in readiness["blockers"])
        with pytest.raises(HostSessionError, match="integrity verification"):
            session.promote_production_ready()
        current = session.project.sequences[0].shots[0].smart_layers[0]
        assert current.object_identity.maturity_state is MaturityState.VALIDATED


def test_headless_status_and_promotion_reject_historical_render(tmp_path: Path) -> None:
    package = tmp_path / "historical.nova"
    media = tmp_path / "source.mov"
    media.write_bytes(b"source")
    project = _project(source_path=str(media))
    _make_promotable(project)
    layer = project.sequences[0].shots[0].smart_layers[0]
    layer.renders[0].frame_end = 89
    JsonProjectStore().save(project, package)

    with HeadlessHostSession(media_reader=FakeMediaReader()) as session:
        session.open_project(package)
        readiness = session.status()["production_ready"]
        assert not readiness["eligible"]
        assert any("No complete render matches" in reason for reason in readiness["blockers"])
        with pytest.raises(HostSessionError, match="No complete render matches"):
            session.promote_production_ready()
        current = session.project.sequences[0].shots[0].smart_layers[0]
        assert current.object_identity.maturity_state is MaturityState.VALIDATED


@pytest.mark.parametrize(
    ("publication_state", "should_retain"),
    [
        (RecoveryPublicationState.NONE, False),
        (RecoveryPublicationState.NAMESPACE_PUBLISHED, True),
    ],
)
def test_headless_relink_settles_model_after_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication_state: RecoveryPublicationState,
    should_retain: bool,
) -> None:
    package = tmp_path / "relink-save-failure.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"source")
    replacement = tmp_path / "replacement.mov"
    replacement.write_bytes(b"replacement")
    store = JsonProjectStore()
    project = _project(source_path=str(source))
    _make_promotable(project)
    store.save(project, package)

    with HeadlessHostSession(store=store, media_reader=FakeMediaReader()) as session:
        session.open_project(package)
        project_before_relink = session.project
        assert project_before_relink is not None
        project_before_relink = project_before_relink.model_copy(deep=True)
        session._media_reader = FakeMediaReader(fingerprint="sha256:replacement")

        def fail_save(*_args: object, **_kwargs: object) -> None:
            raise ProjectStoreError(
                "forced relink save failure",
                recovery_publication_state=publication_state,
            )

        monkeypatch.setattr(store, "save", fail_save)
        with pytest.raises(HostSessionError, match="forced relink save failure") as caught:
            session.relink_media(replacement, accept_changed=True)

        cause = caught.value.__cause__
        assert isinstance(cause, ProjectStoreError)
        assert cause.recovery_publication_state is publication_state
        assert cause.recovery_committed is should_retain
        current_project = session.project
        assert current_project is not None
        if should_retain:
            media = current_project.sequences[0].shots[0].media
            assert media.source_path == str(replacement.resolve())
            assert media.fingerprint == "sha256:replacement"
            assert media.link_state is MediaLinkState.LINKED
            layer = current_project.sequences[0].shots[0].smart_layers[0]
            assert layer.object_identity.maturity_state is MaturityState.HYPOTHESIS
            assert layer.frame_results == []
            assert len(layer.renders) == 1
            assert layer.reasoning_history[-1].decision is (
                ReasoningDecision.MEDIA_CHANGED_REQUIRES_NEW_HYPOTHESIS
            )
        else:
            assert current_project == project_before_relink


@pytest.mark.parametrize(
    ("publication_state", "should_retain"),
    [
        (RecoveryPublicationState.NONE, False),
        (RecoveryPublicationState.NAMESPACE_PUBLISHED, True),
    ],
)
def test_headless_promotion_settles_model_after_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    publication_state: RecoveryPublicationState,
    should_retain: bool,
) -> None:
    package = tmp_path / "promotion-save-failure.nova"
    source = tmp_path / "source.mov"
    source.write_bytes(b"source")
    project = _project(source_path=str(source))
    _make_promotable(project)
    store = JsonProjectStore()
    store.save(project, package)
    _write_mock_render_assets(package, project.sequences[0].shots[0].smart_layers[0])

    with HeadlessHostSession(store=store, media_reader=FakeMediaReader()) as session:
        session.open_project(package)
        project_before_promotion = session.project
        assert project_before_promotion is not None
        project_before_promotion = project_before_promotion.model_copy(deep=True)
        layer_before_promotion = project_before_promotion.sequences[0].shots[0].smart_layers[0]

        def fail_save(*_args: object, **_kwargs: object) -> None:
            raise ProjectStoreError(
                "forced promotion save failure",
                recovery_publication_state=publication_state,
            )

        monkeypatch.setattr(store, "save", fail_save)
        with pytest.raises(HostSessionError, match="forced promotion save failure") as caught:
            session.promote_production_ready()

        cause = caught.value.__cause__
        assert isinstance(cause, ProjectStoreError)
        assert cause.recovery_publication_state is publication_state
        assert cause.recovery_committed is should_retain
        current_project = session.project
        assert current_project is not None
        current_layer = current_project.sequences[0].shots[0].smart_layers[0]
        if should_retain:
            assert current_layer.object_identity.maturity_state is MaturityState.PRODUCTION_READY
            assert current_layer.version == layer_before_promotion.version + 1
            assert (
                len(current_layer.reasoning_history)
                == len(layer_before_promotion.reasoning_history) + 1
            )
        else:
            assert current_project == project_before_promotion


def test_headless_host_session_export_requires_render(tmp_path: Path) -> None:
    package = tmp_path / "demo.nova"
    JsonProjectStore().save(_project(), package)
    session = HeadlessHostSession(media_reader=FakeMediaReader())
    session.open_project(package)
    with pytest.raises(HostSessionError, match="export failed"):
        session.export_render(tmp_path / "out", format="png_sequence")


def test_nuke_adapter_menu_skeleton() -> None:
    menu = NukeHostAdapter().install_menu()
    assert menu["host"] == "nuke"
    assert any(action["command"] == "promote_production_ready" for action in menu["actions"])


def test_host_session_cli_status(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "demo.nova"
    media = tmp_path / "source.mov"
    media.write_bytes(b"source")
    JsonProjectStore().save(_project(source_path=str(media)), package)
    monkeypatch.setattr(
        "sys.argv",
        ["nova-host-session", str(package), "status"],
    )
    monkeypatch.setattr(
        "nova_layer.host_session.HeadlessHostSession",
        lambda: HeadlessHostSession(media_reader=FakeMediaReader()),
    )
    assert host_session.main() == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["project"]["name"] == "NOVA Test"
    assert payload["host_api_version"] == HOST_API_VERSION
