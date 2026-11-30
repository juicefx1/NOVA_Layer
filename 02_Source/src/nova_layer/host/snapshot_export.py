"""Immutable, versioned Layer exchange snapshot; import is a separate operation."""

from __future__ import annotations

import json
import logging
import shutil
import stat
from collections.abc import Callable
from datetime import UTC, datetime
from hashlib import file_digest
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import UUID, uuid4

from nova_layer.adapters.persistence.atomic_rename import rename_no_replace
from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease
from nova_layer.adapters.persistence.durability import (
    directory_durability_barrier,
    sync_directory_tree,
)
from nova_layer.adapters.persistence.external_write_lease import external_write_lease_scope
from nova_layer.adapters.persistence.safe_paths import (
    assert_path_outside_root,
    resolve_within_root,
)
from nova_layer.domain.models import Project, Sequence, Shot, SmartLayer

SNAPSHOT_FORMAT = "nova-layer-snapshot"
SNAPSHOT_FORMAT_VERSION = 1


def _asset_references(layer: SmartLayer, package_path: Path) -> set[str]:
    references: set[str] = set()
    if layer.object_identity.confirmed_subject_reference:
        references.add(layer.object_identity.confirmed_subject_reference)
    references.update(item.payload_reference for item in layer.evidence_history)
    references.update(item.mask_reference for item in layer.frame_results)
    references.update(item.mask_reference for item in layer.mask_corrections)
    references.update(
        item.replaced_observation.mask_reference
        for item in layer.mask_corrections
        if item.replaced_observation is not None
        and item.replaced_observation.mask_reference is not None
    )
    references.update(
        item.mask_reference for item in layer.temporal_observations
        if item.mask_reference is not None
    )
    for item in layer.extraction_previews:
        references.update((item.image_reference, item.mask_reference))
    for render in layer.renders:
        for item in render.frames:
            references.update((item.image_reference, item.mask_reference))
        if render.frames:
            sidecar = (
                PurePosixPath(render.frames[0].image_reference).parent
                / "color_policy.json"
            ).as_posix()
            if resolve_within_root(package_path, sidecar).is_file():
                references.add(sidecar)
    return references


def _copy_verified_asset(
    package_path: Path, staging: Path, reference: str,
) -> dict[str, Any]:
    source = resolve_within_root(package_path, reference, must_exist=True, expect="file")
    source_stat = source.lstat()
    if not stat.S_ISREG(source_stat.st_mode):
        raise ValueError(f"Snapshot asset must be a regular file: {reference}")
    destination = resolve_within_root(staging / "assets", reference)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as original:
        before_hash = file_digest(original, "sha256").hexdigest()
    with source.open("rb") as original, destination.open("xb") as copied:
        shutil.copyfileobj(original, copied, length=1024 * 1024)
    with destination.open("rb") as copied:
        copied_hash = file_digest(copied, "sha256").hexdigest()
    with source.open("rb") as original:
        after_hash = file_digest(original, "sha256").hexdigest()
    if before_hash != copied_hash or after_hash != copied_hash:
        raise ValueError(f"Snapshot asset changed while copying: {reference}")
    return {"reference": reference, "sha256": copied_hash, "bytes": destination.stat().st_size}


def export_layer_snapshot(
    *, project: Project, sequence: Sequence, shot: Shot, layer: SmartLayer,
    package_path: Path, destination: Path, project_revision: str,
    current_revision: Callable[[], str],
) -> dict[str, Any]:
    """Copy one editable layer and its referenced assets to a new external bundle."""
    requested = destination.expanduser()
    if requested.is_symlink():
        raise ValueError("Snapshot destination must not be a symlink.")
    target = assert_path_outside_root(
        package_path, requested, label="Layer snapshot destination",
    )
    if target.suffix != ".nova-layer-snapshot" or not target.parent.is_dir():
        raise ValueError("Choose a .nova-layer-snapshot name in an existing directory.")
    with external_write_lease_scope(target):
        if target.exists() or target.is_symlink():
            raise FileExistsError(f"Snapshot destination already exists: {target}")
        staging = target.parent / f".{target.name}.staging_{uuid4().hex}"
        lease = ActiveDirectoryLease.create(staging, purpose="layer_snapshot_export")
        published = False
        try:
            assets = [
                _copy_verified_asset(package_path, staging, reference)
                for reference in sorted(_asset_references(layer, package_path))
            ]
            media = shot.media
            manifest = {
                "format": SNAPSHOT_FORMAT,
                "format_version": SNAPSHOT_FORMAT_VERSION,
                "created_at": datetime.now(UTC).isoformat(),
                "project": {
                    "id": str(project.id), "name": project.name,
                    "schema_version": project.schema_version,
                    "revision": project_revision,
                },
                "sequence": {"id": str(sequence.id), "name": sequence.name},
                "shot": {
                    "id": str(shot.id), "name": shot.name,
                    "range_start": shot.range_start, "range_end": shot.range_end,
                    "master_frame": shot.master_frame,
                },
                "media": {
                    "fingerprint": media.fingerprint,
                    "frame_count": media.frame_count, "frame_rate": media.frame_rate,
                    "time_base": media.time_base,
                    "width": media.width, "height": media.height,
                    "pixel_format": media.pixel_format,
                    "source_relink_required": True,
                },
                "layer": layer.model_dump(mode="json"),
                "assets": assets,
            }
            with (staging / "manifest.json").open("x", encoding="utf-8") as stream:
                json.dump(manifest, stream, indent=2, ensure_ascii=False)
                stream.write("\n")
            sync_directory_tree(staging)
            if current_revision() != project_revision:
                raise ValueError("Project changed during snapshot export.")
            if assert_path_outside_root(package_path, target) != target:
                raise ValueError("Snapshot destination changed during export.")
            rename_no_replace(staging, target)
            published = True
            directory_durability_barrier(target.parent)
            if not lease.detach_marker(marker_directory=target):
                raise OSError("Snapshot staging marker could not be detached.")
            return {
                "path": str(target), "manifest": str(target / "manifest.json"),
                "format": SNAPSHOT_FORMAT, "format_version": SNAPSHOT_FORMAT_VERSION,
                "project_id": str(project.id), "shot_id": str(shot.id),
                "layer_id": str(layer.id), "project_revision": project_revision,
                "asset_count": len(assets),
            }
        except Exception as exc:
            if published:
                raise RuntimeError(
                    f"Snapshot may be published at {target}, but completion could not "
                    "be confirmed. The bundle was preserved for inspection.",
                ) from exc
            raise
        finally:
            if published:
                lease.release(marker_directory=target)
            elif not lease.remove_directory(staging):
                logging.getLogger(__name__).warning(
                    "Could not remove owned snapshot staging: %s", staging,
                )


def inspect_layer_snapshot(destination: Path) -> dict[str, Any]:
    """Verify an exported bundle without importing or mutating either project."""
    if destination.is_symlink():
        raise ValueError("Snapshot path must not be a symlink.")
    root = destination.expanduser().resolve()
    if not root.is_dir() or root.suffix != ".nova-layer-snapshot":
        raise ValueError("Expected a .nova-layer-snapshot directory.")
    manifest_path = resolve_within_root(
        root, "manifest.json", must_exist=True, expect="file",
    )
    if not stat.S_ISREG(manifest_path.lstat().st_mode):
        raise ValueError("Snapshot manifest must be a regular file.")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise ValueError("Snapshot manifest must be a JSON object.")
    if (
        manifest.get("format") != SNAPSHOT_FORMAT
        or manifest.get("format_version") != SNAPSHOT_FORMAT_VERSION
    ):
        raise ValueError("Unsupported Layer snapshot format or version.")
    project_data = manifest.get("project")
    shot_data = manifest.get("shot")
    layer_data = manifest.get("layer")
    asset_data = manifest.get("assets")
    if (
        not isinstance(project_data, dict)
        or not isinstance(shot_data, dict)
        or not isinstance(layer_data, dict)
    ):
        raise ValueError("Snapshot identity or layer data is missing.")
    if not isinstance(asset_data, list):
        raise ValueError("Snapshot asset table is missing.")
    if project_data.get("schema_version") not in {
        "1.2", "1.3", "1.4", "1.5", "1.6", "1.7", "1.8", "1.9",
    }:
        raise ValueError("Unsupported NOVA Layer project schema in snapshot.")
    try:
        project_id = UUID(project_data["id"])
        shot_id = UUID(shot_data["id"])
        layer_id = UUID(layer_data["id"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Snapshot project, shot or layer ID is invalid.") from exc
    layer = SmartLayer.model_validate(layer_data)
    if layer.id != layer_id:
        raise ValueError("Snapshot layer identity is inconsistent.")
    assets_root = resolve_within_root(root, "assets", must_exist=True, expect="dir")
    required = _asset_references(layer, assets_root)
    listed: set[str] = set()
    for item in asset_data:
        if not isinstance(item, dict):
            raise ValueError("Snapshot asset entry is invalid.")
        reference, expected, byte_count = (
            item.get("reference"), item.get("sha256"), item.get("bytes")
        )
        if (
            not isinstance(reference, str) or not isinstance(expected, str)
            or not isinstance(byte_count, int) or byte_count < 0
            or reference in listed
        ):
            raise ValueError("Snapshot asset entry is invalid or duplicated.")
        source = resolve_within_root(
            assets_root, reference, must_exist=True, expect="file",
        )
        if not stat.S_ISREG(source.lstat().st_mode) or source.stat().st_size != byte_count:
            raise ValueError(f"Snapshot asset size or type changed: {reference}")
        with source.open("rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Snapshot asset checksum mismatch: {reference}")
        listed.add(reference)
    if listed != required:
        raise ValueError("Snapshot asset table differs from layer references.")
    return {
        "verified": True,
        "format": SNAPSHOT_FORMAT, "format_version": SNAPSHOT_FORMAT_VERSION,
        "project_id": str(project_id), "shot_id": str(shot_id),
        "layer_id": str(layer_id), "project_revision": project_data.get("revision"),
        "asset_count": len(listed),
    }
