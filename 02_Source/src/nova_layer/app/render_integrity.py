"""Read-only verification of a saved Smart Layer render's frame assets."""

from __future__ import annotations

from hashlib import file_digest
from pathlib import Path

from nova_layer.adapters.persistence.safe_paths import UnsafePackagePathError, resolve_within_root
from nova_layer.domain.models import SmartLayerRender


def verify_render_assets(
    package_path: Path, render: SmartLayerRender,
) -> tuple[int, tuple[str, ...]]:
    """Return checked frame count and issues without changing package state."""
    issues: list[str] = []
    checked = 0
    if not render.checksums:
        issues.append("Render predates checksum metadata and must be regenerated.")
    references = {frame.image_reference for frame in render.frames}
    for extra in sorted(set(render.checksums) - references):
        issues.append(f"Checksum has no render frame: {extra}")
    for frame in render.frames:
        reference = frame.image_reference
        try:
            path = resolve_within_root(
                package_path, reference, must_exist=True, expect="file",
            )
        except (UnsafePackagePathError, OSError, RuntimeError):
            issues.append(f"Unsafe or missing frame: {reference}")
            continue
        checked += 1
        expected = render.checksums.get(reference)
        if expected is None:
            issues.append(f"Missing checksum: {reference}")
            continue
        try:
            with path.open("rb") as stream:
                actual = file_digest(stream, "sha256").hexdigest()
        except OSError as exc:
            issues.append(f"Could not read frame {reference}: {exc}")
            continue
        if actual != expected:
            issues.append(f"Checksum mismatch: {reference}")
    return checked, tuple(issues)
