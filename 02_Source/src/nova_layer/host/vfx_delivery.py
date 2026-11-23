"""Verified, read-only Smart Layer render descriptor for a future NOVA VFX client."""

from __future__ import annotations

import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any

from PIL import Image

from nova_layer.adapters.persistence.safe_paths import resolve_within_root
from nova_layer.domain.models import SmartLayer
from nova_layer.host.snapshot_export import inspect_layer_snapshot


def inspect_vfx_delivery(
    snapshot_path: Path, *, render_version: int | None = None,
) -> dict[str, Any]:
    """Describe verified RGBA frames without interpreting VFX's legacy layer schema."""
    if snapshot_path.is_symlink():
        raise ValueError("Snapshot path must not be a symlink.")
    root = snapshot_path.expanduser().resolve()
    manifest_path = resolve_within_root(
        root, "manifest.json", must_exist=True, expect="file",
    )
    manifest_bytes = manifest_path.read_bytes()
    inspected = inspect_layer_snapshot(snapshot_path)
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError("Snapshot manifest changed during delivery inspection.")
    manifest = json.loads(manifest_bytes)
    layer = SmartLayer.model_validate(manifest["layer"])
    versions = [item.version for item in layer.renders]
    if len(versions) != len(set(versions)):
        raise ValueError("Snapshot contains duplicate render versions.")
    renders = (
        [item for item in layer.renders if item.version == render_version]
        if render_version is not None else layer.renders
    )
    if not renders:
        raise ValueError("Snapshot has no selected Smart Layer render.")
    render = max(renders, key=lambda item: item.version)
    if render.alpha_extraction is None:
        raise ValueError("Selected render has no effective extraction provenance.")
    ordered = sorted(render.frames, key=lambda item: item.frame_number)
    if not ordered or render.frame_end < render.frame_start:
        raise ValueError("Selected render has no valid frame range.")
    expected = list(range(render.frame_start, render.frame_end + 1))
    if [item.frame_number for item in ordered] != expected:
        raise ValueError("Selected render has missing or duplicate frames.")
    asset_hashes = {item["reference"]: item["sha256"] for item in manifest["assets"]}
    if set(render.checksums) != {item.image_reference for item in ordered}:
        raise ValueError("Selected render checksums do not cover its frames.")
    sidecar = (
        PurePosixPath(ordered[0].image_reference).parent / "color_policy.json"
    ).as_posix()
    render_root = PurePosixPath(f"renders/v{render.version:04d}")
    if any(PurePosixPath(item.image_reference).parent != render_root for item in ordered):
        raise ValueError("Selected render frames are outside their version directory.")
    if sidecar not in asset_hashes:
        raise ValueError("Selected render has no verified color-policy sidecar.")
    sidecar_path = resolve_within_root(root / "assets", sidecar, must_exist=True, expect="file")
    sidecar_bytes = sidecar_path.read_bytes()
    if sha256(sidecar_bytes).hexdigest() != asset_hashes[sidecar]:
        raise ValueError("Selected render color-policy sidecar changed.")
    color = json.loads(sidecar_bytes)
    if (
        not isinstance(color, dict)
        or color.get("color_policy") != "source_rgb8"
        or color.get("premultiplied") is not False
        or color.get("scene_linear") is not False
    ):
        raise ValueError("Selected render color or alpha convention is unsupported.")
    media = manifest.get("media")
    if not isinstance(media, dict):
        raise ValueError("Snapshot source metadata is invalid.")
    width, height = media.get("width"), media.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width < 1 or height < 1:
        raise ValueError("Snapshot source dimensions are invalid.")
    frames: list[dict[str, Any]] = []
    for item in ordered:
        image_ref = item.image_reference
        mask_ref = item.mask_reference
        if (
            render.checksums.get(image_ref) != asset_hashes.get(image_ref)
            or mask_ref not in asset_hashes
        ):
            raise ValueError("Selected render asset checksums are inconsistent.")
        image_path = resolve_within_root(
            root / "assets", image_ref, must_exist=True, expect="file",
        )
        mask_path = resolve_within_root(
            root / "assets", mask_ref, must_exist=True, expect="file",
        )
        image_bytes = image_path.read_bytes()
        mask_bytes = mask_path.read_bytes()
        if sha256(image_bytes).hexdigest() != asset_hashes[image_ref]:
            raise ValueError(f"Selected render asset changed: {image_ref}")
        if sha256(mask_bytes).hexdigest() != asset_hashes[mask_ref]:
            raise ValueError(f"Selected render asset changed: {mask_ref}")
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format != "PNG" or image.mode != "RGBA" or image.size != (width, height):
                raise ValueError(f"Unsupported render image: {image_ref}")
            image.verify()
        with Image.open(BytesIO(mask_bytes)) as mask:
            if mask.format != "PNG" or mask.mode != "L" or mask.size != (width, height):
                raise ValueError(f"Unsupported render mask: {mask_ref}")
            mask.verify()
        frames.append({
            "frame_number": item.frame_number,
            "rgba_reference": f"assets/{image_ref}",
            "rgba_sha256": asset_hashes[image_ref],
            "mask_reference": f"assets/{mask_ref}",
            "mask_sha256": asset_hashes[mask_ref],
        })
    if manifest_path.read_bytes() != manifest_bytes:
        raise ValueError("Snapshot manifest changed during delivery inspection.")
    return {
        "format": "nova-layer-vfx-delivery", "format_version": 1,
        "bundle_path": str(root), "snapshot_format_version": inspected["format_version"],
        "snapshot_manifest_sha256": sha256(manifest_bytes).hexdigest(),
        "project_id": inspected["project_id"], "shot_id": inspected["shot_id"],
        "layer_id": inspected["layer_id"], "object_id": str(layer.object_identity.id),
        "layer_version": layer.version, "render_version": render.version,
        "source_layer_version": render.source_layer_version,
        "source_fingerprint": media["fingerprint"],
        "source_relink_required": True,
        "frame_start": render.frame_start, "frame_end": render.frame_end,
        "frame_rate": media["frame_rate"],
        "time_base": media["time_base"],
        "width": width, "height": height,
        "pixel_aspect": None, "orientation": None,
        "color_policy": "source_rgb8", "scene_linear": False,
        "alpha_association": "straight", "channel": "foreground_rgba",
        "alpha_extraction": render.alpha_extraction.model_dump(mode="json"),
        "frames": frames,
    }
