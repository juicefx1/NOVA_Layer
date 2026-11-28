import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from threading import Event
from uuid import uuid4

import numpy as np
import pytest
from PIL import Image
from test_host_frame_preview import SmallReader
from test_host_frame_preview import preview_session as preview_session
from test_host_render_preflight import package as package
from test_render_commit_validation import candidate as candidate
from test_render_operation import preparation as preparation
from test_render_readiness import ready_input as ready_input

from nova_layer.adapters.persistence.json_store import (
    ProjectStoreError,
    RecoveryPublicationState,
)
from nova_layer.domain.models import (
    AlphaExtractionRecipe,
    CapabilityProvenance,
    EvidenceRecord,
    LifecycleState,
    MaskCorrection,
    TemporalIdentityObservation,
    ValidationState,
)
from nova_layer.domain.state_transitions import (
    apply_frame_correction_transition,
    complete_validation,
    record_validation_decision,
)
from nova_layer.host.session import HeadlessHostSession, HostSessionError


@pytest.fixture
def clip_session(preview_session):
    session, path, shot_id, layer_id = preview_session
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    for observation in layer.temporal_observations:
        if observation.mask_reference is not None:
            observation.mask_reference = f"masks/{observation.mask_reference}"
    for frame in layer.frame_results:
        frame.mask_reference = f"masks/{frame.mask_reference}"
    layer.object_identity.confirmed_subject_reference = "masks/mask2.png"
    for number in range(2, 5):
        Image.new("L", (12, 8), number * 40).save(path / "masks" / f"mask{number}.png")
    session.save()
    return session, path, shot_id, layer_id


def test_render_clip_registers_reopenable_full_range(clip_session):
    session, path, shot_id, layer_id = clip_session
    report = session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert report["render_version"] == 1
    assert report["frame_count"] == 3 and report["published_to_project"]
    assert report["alpha_extraction"]["algorithm"] == "direct_mask_rgba_v1"
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    assert len(layer.renders) == 1 and layer.render_version_counter == 1
    render = layer.renders[0]
    assert len(render.checksums) == 3
    for number in range(2, 5):
        with Image.open(path / "renders" / "v0001" / f"frame_{number:06d}.png") as image:
            assert image.mode == "RGBA" and image.size == (12, 8)
            rgba = np.asarray(image)
            np.testing.assert_array_equal(rgba[:, :, :3], 120)
            np.testing.assert_array_equal(rgba[:, :, 3], number * 40)
    sidecar = json.loads((path / "renders" / "v0001" / "color_policy.json").read_text())
    assert sidecar["color_policy"] == "source_rgb8" and not sidecar["premultiplied"]
    assert not list((path / "renders").glob(".staging_*"))
    assert session.close()
    with HeadlessHostSession(media_reader=SmallReader()) as reopened:
        reopened.open_project(path)
        persisted = reopened.project.sequences[0].shots[0].smart_layers[0]
        assert len(persisted.renders) == 1
        assert persisted.renders[0].checksums == render.checksums


def test_render_clip_allocates_after_existing_output(clip_session):
    session, path, shot_id, layer_id = clip_session
    first = session.render_clip(shot_id=shot_id, layer_id=layer_id)
    second = session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert (first["render_version"], second["render_version"]) == (1, 2)
    assert (path / "renders" / "v0001" / "frame_000002.png").is_file()
    assert (path / "renders" / "v0002" / "frame_000004.png").is_file()


def test_operation_id_deduplicates_retry_and_checks_expected_revision(clip_session):
    session, path, shot_id, layer_id = clip_session
    operation_id = uuid4()
    base_revision = session.project_revision()
    first = session.render_clip(
        shot_id=shot_id, layer_id=layer_id, operation_id=operation_id,
        expected_project_revision=base_revision,
    )
    manifest = (path / "manifest.json").read_bytes()
    second = session.render_clip(
        shot_id=shot_id, layer_id=layer_id, operation_id=operation_id,
        expected_project_revision=base_revision,
    )
    assert not first["deduplicated"] and second["deduplicated"]
    assert first["render_version"] == second["render_version"] == 1
    assert (path / "manifest.json").read_bytes() == manifest
    assert len(session.list_renders(shot_id=shot_id, layer_id=layer_id)) == 1
    assert session.close()
    with HeadlessHostSession(media_reader=SmallReader()) as reopened:
        reopened.open_project(path)
        retried = reopened.render_clip(
            shot_id=shot_id, layer_id=layer_id, operation_id=operation_id,
            expected_project_revision=base_revision,
        )
        assert retried["deduplicated"] and retried["render_version"] == 1
        assert (path / "manifest.json").read_bytes() == manifest
    session.open_project(path)
    with pytest.raises(HostSessionError, match="expected base"):
        session.render_clip(
            shot_id=shot_id, layer_id=layer_id, operation_id=uuid4(),
            expected_project_revision=base_revision,
        )


def test_operation_id_rejects_changed_inputs_and_corrupt_prior_output(clip_session):
    session, path, shot_id, layer_id = clip_session
    operation_id = uuid4()
    session.render_clip(shot_id=shot_id, layer_id=layer_id, operation_id=operation_id)
    mask = path / "masks" / "mask3.png"
    Image.new("L", (12, 8), 203).save(mask)
    with pytest.raises(HostSessionError, match="different render inputs"):
        session.render_clip(shot_id=shot_id, layer_id=layer_id, operation_id=operation_id)
    Image.new("L", (12, 8), 120).save(mask)
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    layer.alpha_extraction_recipe = AlphaExtractionRecipe(mode="neural_onnx")
    with pytest.raises(HostSessionError, match="different render inputs"):
        session.render_clip(shot_id=shot_id, layer_id=layer_id, operation_id=operation_id)
    layer.alpha_extraction_recipe = AlphaExtractionRecipe()
    output = path / "renders" / "v0001" / "frame_000003.png"
    output.write_bytes(b"corrupt output")
    with pytest.raises(HostSessionError, match="integrity check"):
        session.render_clip(shot_id=shot_id, layer_id=layer_id, operation_id=operation_id)


def test_operation_retry_rejects_changed_source_metadata(clip_session):
    session, path, shot_id, layer_id = clip_session
    operation_id = uuid4()
    session.render_clip(shot_id=shot_id, layer_id=layer_id, operation_id=operation_id)
    before = (path / "manifest.json").read_bytes()
    session._media_reader.frame_count += 1

    with pytest.raises(HostSessionError, match="Source media changed"):
        session.render_clip(shot_id=shot_id, layer_id=layer_id, operation_id=operation_id)

    assert (path / "manifest.json").read_bytes() == before
    assert len(session.project.sequences[0].shots[0].smart_layers[0].renders) == 1


def test_render_clip_runs_local_color_matting(clip_session):
    session, path, shot_id, layer_id = clip_session
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    layer.alpha_extraction_recipe = AlphaExtractionRecipe(mode="color_affinity")
    for number in range(2, 5):
        Image.new("L", (12, 8), 255).save(path / "masks" / f"mask{number}.png")
    report = session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert report["alpha_extraction"]["provider_id"] == "local.matting"
    assert len(layer.renders[0].frames) == 3


def test_corrected_anchor_requires_review_then_rerenders_only_new_mask(clip_session):
    session, path, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    # The fixture also has a redundant backward record at the master frame.
    # A real master correction targets the master record itself.
    layer.frame_results = [item for item in layer.frame_results if item.direction != "backward"]
    anchor = next(item for item in layer.frame_results if item.direction == "master")
    correction = "masks/correction_000002.png"
    Image.new("L", (12, 8), 220).save(path / correction)
    artist = EvidenceRecord(
        source_type="artist", frame_number=2,
        payload_reference=correction, confidence=1.0,
    )
    capability = EvidenceRecord(
        source_type="capability", frame_number=2,
        payload_reference=correction, confidence=0.9,
        provenance=anchor.provenance,
    )
    apply_frame_correction_transition(
        layer, frame_result=anchor, mask_reference=correction,
        confidence=0.9, provenance=anchor.provenance,
        artist_evidence=artist, capability_evidence=capability,
    )
    session.save()
    assert not session.render_preflight(shot_id=shot_id, layer_id=layer_id)["ready"]
    reasoning = record_validation_decision(
        layer, frame_result=anchor, state=ValidationState.ACCEPTED,
    )
    complete_validation(layer, reasoning=reasoning)
    session.save()
    second = session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert second["render_version"] == 2
    with Image.open(path / "renders" / "v0001" / "frame_000002.png") as historical:
        np.testing.assert_array_equal(np.asarray(historical)[:, :, 3], 80)
    with Image.open(path / "renders" / "v0002" / "frame_000002.png") as revised:
        np.testing.assert_array_equal(np.asarray(revised)[:, :, 3], 220)
    with Image.open(path / "renders" / "v0002" / "frame_000003.png") as unaffected:
        np.testing.assert_array_equal(np.asarray(unaffected)[:, :, 3], 120)


def test_targeted_render_exports_nonfirst_layer(clip_session, tmp_path):
    session, path, shot_id, _ = clip_session
    shot = session.project.sequences[0].shots[0]
    second = shot.smart_layers[0].model_copy(deep=True)
    second.id = uuid4()
    second.name = "Second Layer"
    shot.smart_layers.append(second)
    session.save()
    rendered = session.render_clip(shot_id=shot_id, layer_id=second.id)
    assert rendered["layer_id"] == str(second.id)
    listed = session.list_renders(shot_id=shot_id, layer_id=second.id)
    assert len(listed) == 1
    assert listed[0]["alpha_extraction"]["algorithm"] == "direct_mask_rgba_v1"
    exported = session.export_render(
        tmp_path, shot_id=shot_id, layer_id=second.id,
    )
    manifest = json.loads((Path(exported["path"]) / "manifest.json").read_text())
    assert manifest["smart_layer"]["id"] == str(second.id)
    assert manifest["color_policy_id"] == "source_rgb8"
    assert len(manifest["files"]) == 3
    assert not shot.smart_layers[0].renders
    assert (path / "renders" / "v0001").is_dir()


def test_render_clip_uses_streaming_reader_when_available(clip_session, monkeypatch):
    session, _, shot_id, layer_id = clip_session
    seen = []

    def stream(_path, start, end):
        for number in range(start, end + 1):
            seen.append(number)
            yield number, np.full((8, 12, 3), 120, np.uint8)

    monkeypatch.setattr(session._media_reader, "iter_frames", stream, raising=False)
    monkeypatch.setattr(
        session._media_reader, "read_frame", lambda *_: pytest.fail("random frame decode"),
    )
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert seen == [2, 3, 4]


def test_render_clip_reports_progress_and_honors_callback_cancellation(clip_session):
    session, path, shot_id, layer_id = clip_session
    cancel = Event()
    events = []

    def progress(current, total, message):
        events.append((current, total, message))
        if current == 1:
            cancel.set()

    with pytest.raises(HostSessionError, match="cancelled"):
        session.render_clip(
            shot_id=shot_id, layer_id=layer_id,
            report_progress=progress, should_cancel=cancel.is_set,
        )
    assert events[0][:2] == (0, 3)
    assert events[-1][0] == 1
    assert not list((path / "renders").iterdir())


def test_render_clip_with_real_pyav_video(clip_session, tmp_path):
    from fractions import Fraction

    import av

    from nova_layer.adapters.media.pyav_reader import PyAvMediaReader

    session, path, shot_id, layer_id = clip_session
    video = tmp_path / "source.mp4"
    with av.open(str(video), mode="w") as container:
        stream = container.add_stream("mpeg4", rate=12)
        stream.width, stream.height = 12, 8
        stream.pix_fmt = "yuv420p"
        stream.time_base = Fraction(1, 12)
        for number in range(6):
            pixels = np.full((8, 12, 3), number * 25, np.uint8)
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    reader = PyAvMediaReader()
    info = reader.inspect(video)
    shot = session.project.sequences[0].shots[0]
    shot.media.source_path = str(video)
    shot.media.fingerprint = info.fingerprint
    shot.media.frame_count = info.frame_count
    shot.media.frame_rate = info.frame_rate
    shot.media.width, shot.media.height = info.width, info.height
    session._media_reader = reader
    session.save()
    report = session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert report["frame_count"] == 3
    assert (path / "renders" / "v0001" / "frame_000004.png").is_file()


def test_clip_render_and_png_export_without_qt_imports(clip_session, tmp_path):
    session, path, shot_id, layer_id = clip_session
    assert session.close()
    script = """
import sys
class RejectQt:
    def find_spec(self, fullname, *args):
        if fullname.startswith(('PySide', 'PyQt')):
            raise RuntimeError('Qt import attempted: ' + fullname)
sys.meta_path.insert(0, RejectQt())
from uuid import UUID
import numpy as np
from nova_layer.host.session import HeadlessHostSession
from nova_layer.ports.media import MediaInfo
class Reader:
    def inspect(self, path):
        return MediaInfo(path, 'sha256:original', 100, 24, 12, 8, '1/24', 'rgb24')
    def read_frame(self, path, frame_number):
        return np.full((8, 12, 3), 120, np.uint8)
with HeadlessHostSession(media_reader=Reader()) as host:
    host.open_project(sys.argv[1])
    render = host.render_clip(shot_id=UUID(sys.argv[2]), layer_id=UUID(sys.argv[3]))
    assert render['frame_count'] == 3
    exported = host.export_render(sys.argv[4], shot_id=UUID(sys.argv[2]),
                                  layer_id=UUID(sys.argv[3]))
    assert exported['format'] == 'png_sequence'
"""
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    result = subprocess.run(
        [sys.executable, "-c", script, str(path), str(shot_id), str(layer_id), str(tmp_path)],
        env=env, capture_output=True, text=True, timeout=30,
    )
    assert result.returncode == 0, result.stderr


def test_editable_snapshot_copies_referenced_assets_without_source_path(clip_session, tmp_path):
    from nova_layer.host.snapshot_export import inspect_layer_snapshot

    session, path, shot_id, layer_id = clip_session
    session.render_clip(shot_id=shot_id, layer_id=layer_id)
    before = (path / "manifest.json").read_bytes()
    destination = tmp_path / "handoff.nova-layer-snapshot"
    report = session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_text = (destination / "manifest.json").read_text()
    manifest = json.loads(manifest_text)
    assert report["format_version"] == manifest["format_version"] == 1
    assert report["asset_count"] == len(manifest["assets"])
    assert manifest["project"]["revision"] == session.project_revision()
    assert manifest["layer"]["id"] == str(layer_id)
    assert manifest["media"]["source_relink_required"]
    assert str(path.parent / "source.mov") not in manifest_text
    assert (destination / "assets" / "masks" / "mask2.png").is_file()
    assert (destination / "assets" / "renders" / "v0001" / "frame_000002.png").is_file()
    for item in manifest["assets"]:
        asset = destination / "assets" / item["reference"]
        assert sha256(asset.read_bytes()).hexdigest() == item["sha256"]
    assert inspect_layer_snapshot(destination)["asset_count"] == len(manifest["assets"])
    assert (path / "manifest.json").read_bytes() == before


def test_snapshot_inspection_rejects_tampered_asset(clip_session, tmp_path):
    from nova_layer.host.snapshot_export import inspect_layer_snapshot

    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "tampered.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    (destination / "assets" / "masks" / "mask3.png").write_bytes(b"tampered")
    with pytest.raises(ValueError, match="checksum|size"):
        inspect_layer_snapshot(destination)


def test_snapshot_inspection_keeps_older_project_schema_readable(clip_session, tmp_path):
    from nova_layer.host.snapshot_export import inspect_layer_snapshot

    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "schema12.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    assert manifest["project"]["schema_version"] == "1.8"
    manifest["project"]["schema_version"] = "1.2"
    manifest_path.write_text(json.dumps(manifest))

    assert inspect_layer_snapshot(destination)["project_id"] == str(session.project.id)


def test_snapshot_import_preflight_detects_stale_and_accepts_new_layer_revision(
    clip_session, tmp_path,
):
    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    unchanged = session.snapshot_import_preflight(destination)
    assert unchanged["ready"] and not unchanged["changes"]
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["name"] = "Edited in suite"
    manifest["layer"]["version"] += 1
    manifest_path.write_text(json.dumps(manifest))
    proposed = session.snapshot_import_preflight(destination)
    assert proposed["ready"] and proposed["changes"]
    assert proposed["new_asset_count"] == 0
    session.project.name = "local edit after export"
    stale = session.snapshot_import_preflight(destination)
    assert not stale["ready"] and stale["conflict_code"] == "STALE_BASE"


def test_snapshot_interior_correction_requires_typed_evidence(clip_session, tmp_path):
    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "interior-return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    layer = manifest["layer"]
    layer["version"] += 1
    layer["object_identity"]["maturity_state"] = "confirmed"
    artist_id, capability_id = uuid4(), uuid4()
    provenance = CapabilityProvenance(
        capability="interactive_segmentation", adapter="test", adapter_version="1"
    )
    layer["mask_corrections"] = [{
        "frame_number": 3,
        "mask_reference": "masks/mask3.png",
        "confidence": 0.8,
        "provenance": provenance.model_dump(mode="json"),
        "evidence_ids": [str(artist_id), str(capability_id)],
    }]
    manifest_path.write_text(json.dumps(manifest))
    assert session.snapshot_import_preflight(destination)["conflict_code"] == "INVALID_MASK"

    layer["artist_intent"]["correction_ids"].append(str(artist_id))
    layer["evidence_history"].extend([
        EvidenceRecord(
            id=artist_id, source_type="artist", frame_number=3,
            payload_reference="masks/mask3.png", confidence=1.0,
        ).model_dump(mode="json"),
        EvidenceRecord(
            id=capability_id, source_type="capability", frame_number=3,
            payload_reference="masks/mask3.png", confidence=0.8, provenance=provenance,
        ).model_dump(mode="json"),
    ])
    manifest_path.write_text(json.dumps(manifest))
    assert session.snapshot_import_preflight(destination)["ready"]


def test_snapshot_exports_original_mask_for_interior_undo(clip_session, tmp_path):
    session, package_path, shot_id, layer_id = clip_session
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    observation = next(item for item in layer.temporal_observations if item.frame_number == 3)
    previous = observation.model_copy(deep=True)
    previous.mask_reference = "masks/original3.png"
    Image.new("L", (12, 8), 70).save(package_path / previous.mask_reference)
    artist = EvidenceRecord(
        source_type="artist", frame_number=3,
        payload_reference="masks/mask3.png", confidence=1.0,
    )
    capability = EvidenceRecord(
        source_type="capability", frame_number=3,
        payload_reference="masks/mask3.png", confidence=0.8,
        provenance=observation.provenance,
    )
    layer.evidence_history.extend([artist, capability])
    layer.artist_intent.correction_ids.append(artist.id)
    layer.mask_corrections.append(MaskCorrection(
        frame_number=3, mask_reference="masks/mask3.png", confidence=0.8,
        provenance=observation.provenance, evidence_ids=[artist.id, capability.id],
        replaced_observation=previous,
    ))
    session.save()
    destination = tmp_path / "undo-snapshot.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest = json.loads((destination / "manifest.json").read_text())
    references = {entry["reference"] for entry in manifest["assets"]}
    assert "masks/original3.png" in references


def test_snapshot_import_preflight_rejects_asset_collision(clip_session, tmp_path):
    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "collision-return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    asset = destination / "assets" / "masks" / "mask3.png"
    Image.new("L", (12, 8), 220).save(asset)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["version"] += 1
    for item in manifest["assets"]:
        if item["reference"] == "masks/mask3.png":
            item["sha256"] = sha256(asset.read_bytes()).hexdigest()
            item["bytes"] = asset.stat().st_size
    manifest_path.write_text(json.dumps(manifest))
    result = session.snapshot_import_preflight(destination)
    assert not result["ready"] and result["conflict_code"] == "ASSET_COLLISION"


def test_snapshot_import_preflight_rejects_new_mask_with_valid_hash_but_bad_pixels(
    clip_session, tmp_path,
):
    session, path, shot_id, layer_id = clip_session
    destination = tmp_path / "bad-mask-return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    asset = destination / "assets" / "masks" / "bad.png"
    asset.write_bytes(b"not a PNG")
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["version"] += 1
    manifest["layer"]["object_identity"]["maturity_state"] = "confirmed"
    manifest["layer"]["object_identity"]["confirmed_subject_reference"] = "masks/bad.png"
    manifest["assets"].append({
        "reference": "masks/bad.png", "sha256": sha256(asset.read_bytes()).hexdigest(),
        "bytes": asset.stat().st_size,
    })
    manifest_path.write_text(json.dumps(manifest))
    before = (path / "manifest.json").read_bytes()
    report = session.snapshot_import_preflight(destination)
    assert report["conflict_code"] == "INVALID_MASK"
    with pytest.raises(HostSessionError, match="INVALID_MASK"):
        session.import_snapshot(destination)
    assert not (path / "masks" / "bad.png").exists()
    assert (path / "manifest.json").read_bytes() == before


def test_import_snapshot_applies_edit_and_reopens(clip_session, tmp_path):
    session, path, shot_id, layer_id = clip_session
    destination = tmp_path / "edit-return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["name"] = "Returned Layer"
    manifest["layer"]["version"] += 1
    manifest_path.write_text(json.dumps(manifest))
    report = session.import_snapshot(destination)
    assert report["imported"] and report["layer_version"] == manifest["layer"]["version"]
    assert report["copied_asset_count"] == 0
    assert session.project.sequences[0].shots[0].smart_layers[0].name == "Returned Layer"
    assert session.close()
    with HeadlessHostSession(media_reader=SmallReader()) as reopened:
        reopened.open_project(path)
        assert reopened.project.sequences[0].shots[0].smart_layers[0].name == "Returned Layer"
        with pytest.raises(HostSessionError, match="STALE_BASE"):
            reopened.import_snapshot(destination)


def test_import_snapshot_copies_new_asset_and_rolls_back_failed_save(
    clip_session, tmp_path, monkeypatch,
):
    session, path, shot_id, layer_id = clip_session
    destination = tmp_path / "new-asset.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    asset = destination / "assets" / "masks" / "returned.png"
    Image.new("L", (12, 8), 91).save(asset)
    manifest["layer"]["version"] += 1
    manifest["layer"]["object_identity"]["maturity_state"] = "confirmed"
    manifest["layer"]["object_identity"]["confirmed_subject_reference"] = (
        "masks/returned.png"
    )
    manifest["assets"].append({
        "reference": "masks/returned.png",
        "sha256": sha256(asset.read_bytes()).hexdigest(),
        "bytes": asset.stat().st_size,
    })
    manifest_path.write_text(json.dumps(manifest))
    before = (path / "manifest.json").read_bytes()
    original_save = session._store.save

    def fail_save(*_args, **_kwargs):
        raise ProjectStoreError("save failed before journal")

    monkeypatch.setattr(session._store, "save", fail_save)
    with pytest.raises(HostSessionError, match="save failed"):
        session.import_snapshot(destination)
    assert not (path / "masks" / "returned.png").exists()
    assert (path / "manifest.json").read_bytes() == before
    assert session.project.sequences[0].shots[0].smart_layers[0].version + 1 == (
        manifest["layer"]["version"]
    )
    monkeypatch.setattr(session._store, "save", original_save)
    report = session.import_snapshot(destination)
    assert report["copied_asset_count"] == 1
    assert (path / "masks" / "returned.png").read_bytes() == asset.read_bytes()


def test_import_snapshot_rejects_unreviewed_prevalidated_mask_edit(
    clip_session, tmp_path,
):
    session, path, shot_id, layer_id = clip_session
    destination = tmp_path / "unreviewed.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["version"] += 1
    manifest["layer"]["object_identity"]["maturity_state"] = "validated"
    manifest["layer"]["frame_results"][0]["validation_state"] = "pending"
    manifest_path.write_text(json.dumps(manifest))
    result = session.snapshot_import_preflight(destination)
    assert result["conflict_code"] == "ARTIST_REVIEW_REQUIRED"
    before = (path / "manifest.json").read_bytes()
    with pytest.raises(HostSessionError, match="ARTIST_REVIEW_REQUIRED"):
        session.import_snapshot(destination)
    assert (path / "manifest.json").read_bytes() == before


def test_import_snapshot_postjournal_failure_retains_recovery(clip_session, tmp_path, monkeypatch):
    session, path, shot_id, layer_id = clip_session
    destination = tmp_path / "recovery-return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["name"] = "Recovery edit"
    manifest["layer"]["version"] += 1
    manifest_path.write_text(json.dumps(manifest))
    recovery_path = session._store.recovery_path(path)

    def fail_after_journal(project, *_args, **_kwargs):
        recovery_path.write_text(project.model_dump_json(), encoding="utf-8")
        raise ProjectStoreError(
            "interrupted after recovery journal",
            recovery_publication_state=RecoveryPublicationState.NAMESPACE_PUBLISHED,
        )

    monkeypatch.setattr(session._store, "save", fail_after_journal)
    with pytest.raises(HostSessionError, match="interrupted"):
        session.import_snapshot(destination)
    assert session.project.sequences[0].shots[0].smart_layers[0].name == "Recovery edit"
    assert session._store.load_recovery(
        path, lease=session._package_lease,
    ).sequences[0].shots[0].smart_layers[0].name == "Recovery edit"


def test_second_layer_render_and_snapshot_return_do_not_change_first_layer(
    clip_session, tmp_path,
):
    session, path, shot_id, first_id = clip_session
    shot = session.project.sequences[0].shots[0]
    original = shot.smart_layers[0]
    second = original.model_copy(deep=True, update={
        "id": uuid4(), "name": "Second subject",
        "object_identity": original.object_identity.model_copy(update={"id": uuid4()}),
    })
    shot.smart_layers.append(second)
    session.save()
    first = session.render_clip(shot_id=shot_id, layer_id=first_id)
    first_snapshot = original.model_dump_json()
    next_render = session.render_clip(shot_id=shot_id, layer_id=second.id)
    assert first["render_version"] == 1 and next_render["render_version"] == 2
    assert original.model_dump_json() == first_snapshot
    destination = tmp_path / "second-layer.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=second.id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["name"] = "Returned second subject"
    manifest["layer"]["version"] += 1
    manifest_path.write_text(json.dumps(manifest))
    result = session.import_snapshot(destination)
    assert result["layer_id"] == str(second.id)
    assert original.model_dump_json() == first_snapshot
    assert shot.smart_layers[1].name == "Returned second subject"
    assert [render.version for render in shot.smart_layers[1].renders] == [2]
    assert session.close()
    with HeadlessHostSession(media_reader=SmallReader()) as reopened:
        reopened.open_project(path)
        loaded = reopened.project.sequences[0].shots[0].smart_layers
        assert loaded[0].model_dump_json() == first_snapshot
        assert loaded[1].name == "Returned second subject"


def test_snapshot_correction_requires_temporal_and_preview_invalidation(
    clip_session, tmp_path,
):
    session, _, shot_id, layer_id = clip_session
    live_layer = session.project.sequences[0].shots[0].smart_layers[0]
    live_layer.temporal_observations.append(TemporalIdentityObservation(
        frame_number=4, lifecycle_state=LifecycleState.TRACKED,
        confidence=1.0, mask_confidence=1.0, visible=True,
        area_ratio=0.2, mask_reference="masks/mask4.png",
        provenance=CapabilityProvenance(
            capability="test", adapter="test", adapter_version="1",
        ),
    ))
    session.save()
    destination = tmp_path / "corrected-return.nova-layer-snapshot"
    session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    new_mask = destination / "assets" / "masks" / "corrected.png"
    Image.new("L", (12, 8), 201).save(new_mask)
    manifest["assets"].append({
        "reference": "masks/corrected.png",
        "sha256": sha256(new_mask.read_bytes()).hexdigest(),
        "bytes": new_mask.stat().st_size,
    })
    layer = manifest["layer"]
    layer["version"] += 1
    layer["object_identity"]["maturity_state"] = "confirmed"
    corrected = next(item for item in layer["frame_results"] if item["frame_number"] == 4)
    corrected["mask_reference"] = "masks/corrected.png"
    corrected["validation_state"] = "pending"
    manifest_path.write_text(json.dumps(manifest))
    stale_temporal = session.snapshot_import_preflight(destination)
    assert stale_temporal["conflict_code"] == "STALE_TEMPORAL_MASK"
    for observation in layer["temporal_observations"]:
        if observation["frame_number"] == 4:
            observation["mask_reference"] = "masks/corrected.png"
    layer["extraction_previews"].append({
        "frame_number": 4, "image_reference": "masks/mask4.png",
        "mask_reference": "masks/corrected.png",
    })
    manifest_path.write_text(json.dumps(manifest))
    stale_preview = session.snapshot_import_preflight(destination)
    assert stale_preview["conflict_code"] == "STALE_PREVIEW"
    layer["extraction_previews"].clear()
    manifest["assets"] = [
        item for item in manifest["assets"]
        if item["reference"] != "masks/mask4.png"
    ]
    manifest_path.write_text(json.dumps(manifest))
    accepted = session.snapshot_import_preflight(destination)
    assert accepted["ready"], accepted
    imported = session.import_snapshot(destination)
    assert imported["copied_asset_count"] == 1
    updated = session.project.sequences[0].shots[0].smart_layers[0]
    corrected_result = next(item for item in updated.frame_results if item.frame_number == 4)
    assert corrected_result.validation_state is ValidationState.PENDING
    assert not session.render_preflight(shot_id=shot_id, layer_id=layer_id)["ready"]


def test_snapshot_rejects_existing_or_internal_output(clip_session, tmp_path):
    session, path, shot_id, layer_id = clip_session
    existing = tmp_path / "existing.nova-layer-snapshot"
    existing.mkdir()
    (existing / "keep").write_text("untouched")
    with pytest.raises(HostSessionError):
        session.export_snapshot(existing, shot_id=shot_id, layer_id=layer_id)
    assert (existing / "keep").read_text() == "untouched"
    with pytest.raises(HostSessionError):
        session.export_snapshot(
            path / "inside.nova-layer-snapshot", shot_id=shot_id, layer_id=layer_id,
        )
    assert not (path / "inside.nova-layer-snapshot").exists()


def test_snapshot_discards_stage_if_project_changes_during_copy(
    clip_session, tmp_path, monkeypatch,
):
    import nova_layer.host.snapshot_export as module

    session, _, shot_id, layer_id = clip_session
    original = module._copy_verified_asset

    def change_once(*args):
        copied = original(*args)
        session.project.name = "changed during snapshot"
        return copied

    monkeypatch.setattr(module, "_copy_verified_asset", change_once)
    destination = tmp_path / "changed.nova-layer-snapshot"
    with pytest.raises(HostSessionError, match="Project changed"):
        session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    assert not destination.exists()
    assert not list(tmp_path.glob(".changed.nova-layer-snapshot.staging_*"))


def test_snapshot_collision_does_not_replace_foreign_directory(
    clip_session, tmp_path, monkeypatch,
):
    import nova_layer.host.snapshot_export as module

    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "collision.nova-layer-snapshot"
    original = module.rename_no_replace

    def collide(source, target):
        target.mkdir()
        (target / "keep.txt").write_text("another writer")
        original(source, target)

    monkeypatch.setattr(module, "rename_no_replace", collide)
    with pytest.raises(HostSessionError):
        session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    assert (destination / "keep.txt").read_text() == "another writer"
    assert not list(tmp_path.glob(".collision.nova-layer-snapshot.staging_*"))


def test_snapshot_postpublication_sync_failure_preserves_bundle(
    clip_session, tmp_path, monkeypatch,
):
    import nova_layer.host.snapshot_export as module

    session, _, shot_id, layer_id = clip_session
    destination = tmp_path / "durability.nova-layer-snapshot"

    def fail_sync(_directory):
        raise OSError("barrier failed")

    monkeypatch.setattr(module, "directory_durability_barrier", fail_sync)
    with pytest.raises(HostSessionError, match="preserved for inspection"):
        session.export_snapshot(destination, shot_id=shot_id, layer_id=layer_id)
    assert (destination / "manifest.json").is_file()


def test_cli_export_snapshot(clip_session, tmp_path, monkeypatch, capsys):
    from nova_layer import host_session

    session, path, shot_id, layer_id = clip_session
    assert session.close()
    destination = tmp_path / "cli.nova-layer-snapshot"
    monkeypatch.setattr(
        host_session, "HeadlessHostSession",
        lambda: HeadlessHostSession(media_reader=SmallReader()),
    )
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(path), "export-snapshot",
        "--shot-id", str(shot_id), "--layer-id", str(layer_id),
        "--output", str(destination),
    ])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["path"] == str(destination)
    assert (destination / "manifest.json").is_file()
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(destination), "inspect-snapshot",
    ])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["verified"]
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(path), "snapshot-import-preflight",
        "--input", str(destination),
    ])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["ready"]
    manifest_path = destination / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["layer"]["name"] = "CLI imported"
    manifest["layer"]["version"] += 1
    manifest_path.write_text(json.dumps(manifest))
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(path), "import-snapshot", "--input", str(destination),
    ])
    assert host_session.main() == 0
    assert json.loads(capsys.readouterr().out)["imported"]
    with HeadlessHostSession(media_reader=SmallReader()) as reopened:
        reopened.open_project(path)
        assert reopened.project.sequences[0].shots[0].smart_layers[0].name == "CLI imported"


@pytest.mark.parametrize(
    "failure", ["cancel", "stale", "source_changed", "metadata_changed", "save"],
)
def test_render_clip_failure_discards_uncommitted_assets(
    clip_session, monkeypatch, failure,
):
    session, path, shot_id, layer_id = clip_session
    before = (path / "manifest.json").read_bytes()
    cancel = Event()
    if failure == "save":
        monkeypatch.setattr(
            session._store, "save", lambda *args, **kwargs: (_ for _ in ()).throw(
                ProjectStoreError("save failed before journal"),
            ),
        )
    else:
        original = session._media_reader.read_frame

        def changed_read(media_path, frame_number):
            if frame_number == 3:
                if failure == "cancel":
                    cancel.set()
                elif failure == "stale":
                    session.project.name = "changed during render"
                elif failure == "metadata_changed":
                    session._media_reader.frame_count += 1
                else:
                    session._media_reader.fingerprint = "changed"
            return original(media_path, frame_number)

        monkeypatch.setattr(session._media_reader, "read_frame", changed_read)
    with pytest.raises(HostSessionError):
        session.render_clip(
            shot_id=shot_id, layer_id=layer_id, should_cancel=cancel.is_set,
        )
    layer = session.project.sequences[0].shots[0].smart_layers[0]
    assert not layer.renders and layer.render_version_counter == 0
    assert (path / "manifest.json").read_bytes() == before
    assert not list((path / "renders").iterdir())


def test_render_clip_collision_preserves_foreign_output(clip_session, monkeypatch):
    import nova_layer.host.session as module

    session, path, shot_id, layer_id = clip_session
    original = module.rename_no_replace

    def collide(source, target):
        target.mkdir()
        (target / "foreign.txt").write_text("keep")
        original(source, target)

    monkeypatch.setattr(module, "rename_no_replace", collide)
    with pytest.raises(HostSessionError):
        session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert (path / "renders" / "v0001" / "foreign.txt").read_text() == "keep"
    assert not list((path / "renders").glob(".staging_*"))
    assert not session.project.sequences[0].shots[0].smart_layers[0].renders


def test_late_project_change_rejects_published_directory(clip_session, monkeypatch):
    import nova_layer.host.session as module

    session, path, shot_id, layer_id = clip_session
    before = (path / "manifest.json").read_bytes()
    original = module.directory_durability_barrier

    def change_after_publish(directory):
        original(directory)
        session.project.name = "edited during publication"

    monkeypatch.setattr(module, "directory_durability_barrier", change_after_publish)
    with pytest.raises(HostSessionError, match="Project state"):
        session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert not list((path / "renders").iterdir())
    assert not session.project.sequences[0].shots[0].smart_layers[0].renders
    assert (path / "manifest.json").read_bytes() == before


def test_late_source_metadata_change_rejects_published_directory(
    clip_session, monkeypatch,
):
    import nova_layer.host.session as module

    session, path, shot_id, layer_id = clip_session
    before = (path / "manifest.json").read_bytes()
    original = module.directory_durability_barrier

    def change_after_publish(directory):
        original(directory)
        session._media_reader.frame_count += 1

    monkeypatch.setattr(module, "directory_durability_barrier", change_after_publish)
    with pytest.raises(HostSessionError, match="Source media changed"):
        session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert not list((path / "renders").iterdir())
    assert not session.project.sequences[0].shots[0].smart_layers[0].renders
    assert (path / "manifest.json").read_bytes() == before


def test_postjournal_save_failure_preserves_render_for_recovery(clip_session, monkeypatch):
    session, path, shot_id, layer_id = clip_session
    recovery_path = session._store.recovery_path(path)

    def fail_after_journal(project, *_args, **_kwargs):
        recovery_path.write_text(project.model_dump_json(), encoding="utf-8")
        raise ProjectStoreError(
            "interrupted after recovery journal",
            recovery_publication_state=RecoveryPublicationState.NAMESPACE_PUBLISHED,
        )

    monkeypatch.setattr(session._store, "save", fail_after_journal)
    with pytest.raises(HostSessionError):
        session.render_clip(shot_id=shot_id, layer_id=layer_id)
    assert recovery_path.is_file()
    assert (path / "renders" / "v0001" / "frame_000002.png").is_file()
    assert session.project.sequences[0].shots[0].smart_layers[0].renders
    recovery = session._store.load_recovery(path, lease=session._package_lease)
    assert recovery.sequences[0].shots[0].smart_layers[0].renders
    assert session.close()


def test_cli_render_clip(clip_session, monkeypatch, capsys):
    from nova_layer import host_session

    session, path, shot_id, layer_id = clip_session
    base_revision = session.project_revision()
    operation_id = uuid4()
    assert session.close()
    monkeypatch.setattr(
        host_session, "HeadlessHostSession",
        lambda: HeadlessHostSession(media_reader=SmallReader()),
    )
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(path), "render-clip", "--shot-id", str(shot_id),
        "--layer-id", str(layer_id), "--operation-id", str(operation_id),
        "--expected-revision", base_revision,
    ])
    assert host_session.main() == 0
    rendered = json.loads(capsys.readouterr().out)
    assert rendered["frame_count"] == 3
    assert rendered["operation_id"] == str(operation_id)
    monkeypatch.setattr(sys, "argv", [
        "nova-host-session", str(path), "list-renders", "--shot-id", str(shot_id),
        "--layer-id", str(layer_id),
    ])
    assert host_session.main() == 0
    listing = json.loads(capsys.readouterr().out)
    assert listing["layer_id"] == str(layer_id)
    assert listing["renders"][0]["version"] == 1
    with HeadlessHostSession(media_reader=SmallReader()) as reopened:
        reopened.open_project(path)
        assert len(reopened.project.sequences[0].shots[0].smart_layers[0].renders) == 1
