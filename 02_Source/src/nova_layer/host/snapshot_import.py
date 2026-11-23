"""Read-only conflict preflight for a versioned Layer snapshot return edit."""

from __future__ import annotations

import json
import shutil
from hashlib import file_digest
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

from nova_layer.adapters.persistence.atomic_file import publish_no_clobber
from nova_layer.adapters.persistence.durability import (
    directory_durability_barrier,
    sync_regular_file,
)
from nova_layer.adapters.persistence.mask_validation import validate_mask_png
from nova_layer.adapters.persistence.safe_paths import resolve_within_root
from nova_layer.app.project_assets import MaterializedProjectAsset
from nova_layer.domain.models import MaturityState, Project, SmartLayer, ValidationState
from nova_layer.host.snapshot_export import inspect_layer_snapshot

_MANAGED_NAMESPACES = frozenset({"evidence", "masks", "previews", "renders"})


def snapshot_import_preflight(
    *, project: Project, package_path: Path, project_revision: str,
    snapshot_path: Path,
) -> dict[str, Any]:
    """Report whether an incoming layer revision can be applied without overwrites."""
    result: dict[str, Any] = {
        "ready": False, "reason": "", "conflict_code": None,
        "project_id": str(project.id), "project_revision": project_revision,
        "snapshot": str(snapshot_path), "new_asset_count": 0,
        "changes": False,
    }

    def conflict(code: str, reason: str) -> dict[str, Any]:
        result.update(conflict_code=code, reason=reason)
        return result

    try:
        summary = inspect_layer_snapshot(snapshot_path)
        manifest = json.loads((snapshot_path / "manifest.json").read_text(encoding="utf-8"))
        incoming = SmartLayer.model_validate(manifest["layer"])
        incoming_project_id = UUID(manifest["project"]["id"])
        shot_id = UUID(manifest["shot"]["id"])
        sequence_id = UUID(manifest["sequence"]["id"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return conflict("INVALID_SNAPSHOT", str(exc))
    result.update(
        shot_id=str(shot_id), layer_id=str(incoming.id),
        incoming_layer_version=incoming.version,
        snapshot_format_version=summary["format_version"],
    )
    if incoming_project_id != project.id:
        return conflict("PROJECT_MISMATCH", "Snapshot belongs to another project.")
    if manifest["project"].get("revision") != project_revision:
        return conflict("STALE_BASE", "Project changed since the snapshot base revision.")
    shot_targets = [
        (sequence, shot) for sequence in project.sequences for shot in sequence.shots
        if shot.id == shot_id
    ]
    if len(shot_targets) != 1:
        return conflict("SHOT_MISMATCH", "Snapshot shot is missing or ambiguous.")
    sequence, shot = shot_targets[0]
    if sequence_id != sequence.id:
        return conflict("SEQUENCE_MISMATCH", "Snapshot sequence differs from target.")
    layers = [layer for layer in shot.smart_layers if layer.id == incoming.id]
    if len(layers) != 1:
        return conflict("LAYER_MISMATCH", "Snapshot layer is missing or ambiguous.")
    current = layers[0]
    media = manifest.get("media", {})
    if not isinstance(media, dict):
        return conflict("INVALID_SNAPSHOT", "Snapshot media metadata is invalid.")
    shot_info = manifest["shot"]
    if (
        media.get("fingerprint") != shot.media.fingerprint
        or media.get("frame_count") != shot.media.frame_count
        or media.get("frame_rate") != shot.media.frame_rate
        or media.get("time_base") != shot.media.time_base
        or media.get("pixel_format") != shot.media.pixel_format
        or (media.get("width"), media.get("height"))
        != (shot.media.width, shot.media.height)
        or (shot_info.get("range_start"), shot_info.get("range_end"),
            shot_info.get("master_frame"))
        != (shot.range_start, shot.range_end, shot.master_frame)
    ):
        return conflict("SOURCE_MISMATCH", "Shot timing or source media differs from snapshot.")
    if incoming.object_identity.id != current.object_identity.id:
        return conflict("IDENTITY_MISMATCH", "Object identity cannot be replaced in place.")
    if incoming.version < current.version:
        return conflict("OLDER_LAYER", "Incoming layer version is older than the current one.")
    if incoming.version == current.version:
        if incoming.model_dump(mode="json") != current.model_dump(mode="json"):
            return conflict("VERSION_NOT_ADVANCED", "Edited layer must advance its version.")
        result.update(ready=True, changes=False)
        return result
    maturity_order = {
        MaturityState.HYPOTHESIS: 0, MaturityState.CONFIRMED: 1,
        MaturityState.VALIDATED: 2, MaturityState.PRODUCTION_READY: 3,
        MaturityState.PERSISTENT: 4,
    }
    if (
        maturity_order[incoming.object_identity.maturity_state]
        > maturity_order[current.object_identity.maturity_state]
        and maturity_order[incoming.object_identity.maturity_state] >= 2
    ):
        return conflict("ARTIST_REVIEW_REQUIRED", "Import cannot promote layer maturity.")
    if (
        incoming.object_identity.maturity_state
        in {MaturityState.VALIDATED, MaturityState.PRODUCTION_READY, MaturityState.PERSISTENT}
        and (
            incoming.artist_intent != current.artist_intent
            or incoming.frame_results != current.frame_results
            or incoming.mask_corrections != current.mask_corrections
            or incoming.temporal_observations != current.temporal_observations
            or incoming.extraction_previews != current.extraction_previews
            or incoming.object_identity.confirmed_subject_reference
            != current.object_identity.confirmed_subject_reference
        )
    ):
        return conflict(
            "ARTIST_REVIEW_REQUIRED",
            "Changed extraction or identity inputs cannot arrive pre-validated.",
        )
    current_frames = {
        (item.frame_number, item.direction): item for item in current.frame_results
    }
    incoming_keys = [(item.frame_number, item.direction) for item in incoming.frame_results]
    if len(incoming_keys) != len(set(incoming_keys)) or not set(current_frames).issubset(
        incoming_keys
    ):
        return conflict("HISTORY_REWRITTEN", "Existing frame results cannot be removed.")
    for item in incoming.frame_results:
        prior = current_frames.get((item.frame_number, item.direction))
        if (
            (prior is None or item != prior)
            and item.validation_state is ValidationState.ACCEPTED
        ):
            return conflict(
                "ARTIST_REVIEW_REQUIRED", "Changed frame results require artist review.",
            )
        if prior is not None and item.mask_reference != prior.mask_reference:
            if any(
                observation.frame_number == item.frame_number
                and observation.mask_reference != item.mask_reference
                for observation in incoming.temporal_observations
            ):
                return conflict(
                    "STALE_TEMPORAL_MASK",
                    "A corrected frame must update its temporal mask source.",
                )
            if any(
                preview.frame_number == item.frame_number
                for preview in incoming.extraction_previews
            ):
                return conflict(
                    "STALE_PREVIEW",
                    "A corrected frame must invalidate its extraction preview.",
                )
    correction_frames = [item.frame_number for item in incoming.mask_corrections]
    if len(correction_frames) != len(set(correction_frames)):
        return conflict("INVALID_MASK", "Interior correction frames must be unique.")
    observations = {item.frame_number: item for item in incoming.temporal_observations}
    evidence_ids = {item.id for item in incoming.evidence_history}
    artist_correction_ids = set(incoming.artist_intent.correction_ids)
    for correction in incoming.mask_corrections:
        if (
            correction.frame_number in {shot.range_start, shot.master_frame, shot.range_end}
            or not shot.range_start <= correction.frame_number <= shot.range_end
        ):
            return conflict("INVALID_MASK", "Interior correction is outside the interior range.")
        observation = observations.get(correction.frame_number)
        if observation is None or observation.mask_reference != correction.mask_reference:
            return conflict(
                "STALE_TEMPORAL_MASK",
                "An interior correction must match its temporal mask source.",
            )
        if (
            len(correction.evidence_ids) != 2
            or correction.evidence_ids[0] not in artist_correction_ids
            or not set(correction.evidence_ids).issubset(evidence_ids)
        ):
            return conflict("INVALID_MASK", "Interior correction evidence is incomplete.")
    if (
        incoming.renders[:len(current.renders)] != current.renders
        or incoming.evidence_history[:len(current.evidence_history)] != current.evidence_history
        or incoming.reasoning_history[:len(current.reasoning_history)] != current.reasoning_history
        or incoming.artist_intent.correction_ids[:len(current.artist_intent.correction_ids)]
        != current.artist_intent.correction_ids
    ):
        return conflict(
            "HISTORY_REWRITTEN", "Incoming layer must retain committed renders and history.",
        )
    versions = [render.version for render in incoming.renders]
    if (
        len(versions) != len(set(versions))
        or incoming.render_version_counter < max(versions, default=0)
        or incoming.render_version_counter < current.render_version_counter
    ):
        return conflict("INVALID_RENDER_HISTORY", "Render versions or counter are inconsistent.")
    asset_hashes = {item["reference"]: item["sha256"] for item in manifest["assets"]}
    for render in incoming.renders[len(current.renders):]:
        if set(render.checksums) != {frame.image_reference for frame in render.frames}:
            return conflict("INVALID_RENDER_HISTORY", "Render frame checksums are incomplete.")
        if any(asset_hashes.get(reference) != digest
               for reference, digest in render.checksums.items()):
            return conflict("INVALID_RENDER_HISTORY", "Render checksums differ from bundle assets.")
    new_assets = 0
    for item in manifest["assets"]:
        reference = item["reference"]
        try:
            target = resolve_within_root(package_path, reference)
            if target != package_path.resolve() / reference:
                return conflict("INVALID_ASSET_PATH", f"Asset path uses a symlink: {reference}")
            if target.exists():
                with target.open("rb") as stream:
                    if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                        return conflict(
                            "ASSET_COLLISION", f"Existing asset differs: {reference}",
                        )
            else:
                if (
                    reference.split("/", 1)[0] not in _MANAGED_NAMESPACES
                    or any(part.startswith(".") for part in reference.split("/"))
                ):
                    return conflict(
                        "UNMANAGED_ASSET", f"New asset is outside managed storage: {reference}",
                    )
                new_assets += 1
        except (OSError, ValueError) as exc:
            return conflict("INVALID_ASSET_PATH", str(exc))
    incoming_mask_refs = {item.mask_reference for item in incoming.frame_results}
    incoming_mask_refs.update(item.mask_reference for item in incoming.mask_corrections)
    incoming_mask_refs.update(
        item.replaced_observation.mask_reference
        for item in incoming.mask_corrections
        if item.replaced_observation is not None
        and item.replaced_observation.mask_reference is not None
    )
    incoming_mask_refs.update(
        item.mask_reference for item in incoming.temporal_observations
        if item.mask_reference is not None
    )
    if incoming.object_identity.confirmed_subject_reference is not None:
        incoming_mask_refs.add(incoming.object_identity.confirmed_subject_reference)
    for reference in sorted(incoming_mask_refs):
        try:
            if not resolve_within_root(package_path, reference).exists():
                validate_mask_png(
                    snapshot_path / "assets", reference,
                    width=shot.media.width, height=shot.media.height,
                )
        except (OSError, ValueError) as exc:
            return conflict("INVALID_MASK", str(exc))
    result.update(ready=True, changes=True, new_asset_count=new_assets)
    return result


def materialize_snapshot_assets(
    *, snapshot_path: Path, package_path: Path,
    asset_entries: list[dict[str, Any]],
    created_assets: list[MaterializedProjectAsset],
) -> None:
    """Copy only new, verified assets into managed package slots without replacement."""
    assets_root = resolve_within_root(
        snapshot_path, "assets", must_exist=True, expect="dir",
    )
    for item in asset_entries:
        reference = item["reference"]
        destination = resolve_within_root(package_path, reference)
        if destination != package_path.resolve() / reference:
            raise ValueError(f"Asset path uses a symlink: {reference}")
        if destination.exists():
            continue
        source = resolve_within_root(
            assets_root, reference, must_exist=True, expect="file",
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if resolve_within_root(package_path, reference) != destination:
            raise ValueError(f"Asset path changed during import: {reference}")
        temporary = destination.with_name(f".{destination.name}.{uuid4().hex}.tmp")
        try:
            with source.open("rb") as original, temporary.open("xb") as copied:
                shutil.copyfileobj(original, copied, length=1024 * 1024)
            sync_regular_file(temporary)
            with temporary.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != item["sha256"]:
                    raise ValueError(f"Snapshot asset changed during import: {reference}")
            publish_no_clobber(temporary, destination)
            identity = destination.stat(follow_symlinks=False)
            created_assets.append(MaterializedProjectAsset(
                package_path=package_path, reference=reference,
                path=destination, device=identity.st_dev, inode=identity.st_ino,
                created=True,
            ))
            directory_durability_barrier(destination.parent)
        finally:
            temporary.unlink(missing_ok=True)
