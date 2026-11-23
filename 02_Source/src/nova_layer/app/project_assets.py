from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol
from uuid import uuid4

import numpy as np
from numpy.typing import NDArray

from nova_layer.adapters.persistence.safe_paths import (
    UnsafePackagePathError,
    resolve_within_root,
    sanitize_path_segment,
)

logger = logging.getLogger(__name__)

AssetNamespace = Literal["masks", "previews"]


class PngAssetWriter(Protocol):
    def save(
        self,
        package_path: Path,
        relative_path: str,
        pixels: NDArray[np.uint8],
    ) -> Path: ...


@dataclass(frozen=True, slots=True)
class MaterializedProjectAsset:
    package_path: Path
    reference: str
    path: Path
    device: int
    inode: int
    created: bool


def unique_png_reference(
    *,
    namespace: AssetNamespace,
    filename_stem: str,
) -> str:
    """Allocate a controller-owned immutable reference for a new PNG asset.

    Capability-provided paths are intentionally not accepted here. The
    controller owns the package namespace, so an adapter cannot target the
    manifest or another committed asset through its returned reference.
    """
    safe_stem = sanitize_path_segment(filename_stem, field="asset filename stem")
    return f"{namespace}/{safe_stem}_{uuid4().hex}.png"


def materialize_unique_png(
    *,
    writer: PngAssetWriter,
    package_path: Path,
    namespace: AssetNamespace,
    pixels: NDArray[np.uint8],
    filename_stem: str,
) -> MaterializedProjectAsset:
    reference = unique_png_reference(
        namespace=namespace,
        filename_stem=filename_stem,
    )
    expected = resolve_within_root(package_path, reference)
    if expected.exists():
        raise ValueError(f"Generated project asset already exists: {reference}")
    reported = writer.save(package_path, reference, pixels)
    try:
        materialized = resolve_within_root(
            package_path,
            reference,
            must_exist=True,
            expect="file",
        )
        reported_resolved = reported.resolve(strict=False)
        identity = materialized.stat(follow_symlinks=False)
    except (AttributeError, OSError, TypeError, UnsafePackagePathError) as exc:
        raise ValueError(f"Could not verify materialized asset {reference}: {exc}") from exc
    if materialized != expected or reported_resolved != materialized:
        raise ValueError(
            "PNG asset writer returned an unexpected path for "
            f"{reference}: {reported}"
        )
    return MaterializedProjectAsset(
        package_path=package_path.resolve(strict=False),
        reference=reference,
        path=materialized,
        device=identity.st_dev,
        inode=identity.st_ino,
        created=True,
    )


def discard_uncommitted_assets(
    assets: list[MaterializedProjectAsset],
) -> None:
    """Best-effort cleanup for assets created before any manifest save attempt."""
    for asset in reversed(assets):
        if not asset.created:
            continue
        try:
            expected = resolve_within_root(asset.package_path, asset.reference)
            if asset.path.resolve(strict=False) != expected:
                raise UnsafePackagePathError(
                    f"Asset cleanup path does not match its reference: {asset.reference}"
                )
            if expected.exists():
                identity = expected.stat(follow_symlinks=False)
                if (identity.st_dev, identity.st_ino) != (asset.device, asset.inode):
                    raise UnsafePackagePathError(
                        f"Asset changed before cleanup: {asset.reference}"
                    )
            expected.unlink(missing_ok=True)
        except (OSError, UnsafePackagePathError):
            logger.warning(
                "Could not remove uncommitted project asset %s",
                asset.path,
                exc_info=True,
            )


