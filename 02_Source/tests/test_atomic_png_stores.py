from __future__ import annotations

import errno
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtGui import QImage

import nova_layer.adapters.persistence.atomic_file as atomic_file_module
from nova_layer.adapters.persistence.mask_store import MaskStoreError, PngMaskStore
from nova_layer.adapters.persistence.preview_store import (
    PngPreviewStore,
    PreviewStoreError,
)
from nova_layer.app.project_assets import (
    discard_uncommitted_assets,
    materialize_unique_png,
)


def _load_rgba(path: Path) -> np.ndarray:
    image = QImage(str(path)).convertToFormat(QImage.Format.Format_RGBA8888)
    height, width = image.height(), image.width()
    stride = image.bytesPerLine()
    raw = np.frombuffer(image.bits(), dtype=np.uint8, count=height * stride)
    return raw.reshape(height, stride)[:, : width * 4].reshape(height, width, 4).copy()


def test_mask_store_never_overwrites_an_existing_reference(tmp_path: Path) -> None:
    store = PngMaskStore()
    reference = "masks/immutable.png"
    original = np.full((5, 7), 31, dtype=np.uint8)
    replacement = np.full((5, 7), 219, dtype=np.uint8)
    path = store.save(tmp_path, reference, original)

    with pytest.raises(MaskStoreError, match="Could not save mask"):
        store.save(tmp_path, reference, replacement)

    assert np.array_equal(store.load(tmp_path, reference), original)
    assert not list(path.parent.glob(".*.tmp"))


def test_preview_store_never_overwrites_an_existing_reference(tmp_path: Path) -> None:
    store = PngPreviewStore()
    reference = "previews/immutable.png"
    original = np.full((5, 7, 4), (10, 20, 30, 40), dtype=np.uint8)
    replacement = np.full((5, 7, 4), (210, 220, 230, 240), dtype=np.uint8)
    path = store.save(tmp_path, reference, original)

    with pytest.raises(PreviewStoreError, match="Could not save extraction preview"):
        store.save(tmp_path, reference, replacement)

    assert np.array_equal(_load_rgba(path), original)
    assert not list(path.parent.glob(".*.tmp"))


@pytest.mark.parametrize(
    "invalid",
    [
        np.zeros((5, 7), dtype=np.float32),
        np.zeros((5, 7, 1), dtype=np.uint8),
    ],
)
def test_mask_store_rejects_non_grayscale_uint8_input(
    tmp_path: Path,
    invalid: np.ndarray,
) -> None:
    with pytest.raises(MaskStoreError, match="grayscale uint8"):
        PngMaskStore().save(tmp_path, "masks/invalid.png", invalid)
    assert not (tmp_path / "masks" / "invalid.png").exists()


class WriteThenFailMaskStore(PngMaskStore):
    def save(self, package_path: Path, relative_path: str, mask: np.ndarray) -> Path:
        super().save(package_path, relative_path, mask)
        raise RuntimeError("simulated writer failure after publication")


def test_materialization_does_not_delete_ambiguous_asset_when_writer_raises(
    tmp_path: Path,
) -> None:
    pixels = np.full((5, 7), 128, dtype=np.uint8)
    with pytest.raises(RuntimeError, match="after publication"):
        materialize_unique_png(
            writer=WriteThenFailMaskStore(),
            package_path=tmp_path,
            namespace="masks",
            pixels=pixels,
            filename_stem="writer_failure",
        )
    published = list((tmp_path / "masks").glob("*.png"))
    assert len(published) == 1
    assert np.array_equal(
        PngMaskStore().load(tmp_path, f"masks/{published[0].name}"),
        pixels,
    )
    assert not list((tmp_path / "masks").glob(".*.tmp"))


class ExternalPathWriter:
    def __init__(self, path: Path) -> None:
        self.path = path

    def save(
        self,
        package_path: Path,
        relative_path: str,
        pixels: np.ndarray,
    ) -> Path:
        del package_path, relative_path, pixels
        self.path.write_bytes(b"outside must survive")
        return self.path


def test_materialization_rejects_external_writer_path_without_deleting_it(
    tmp_path: Path,
) -> None:
    package = tmp_path / "project.nova"
    package.mkdir()
    outside = tmp_path / "outside.png"

    with pytest.raises(ValueError, match="Could not verify materialized asset"):
        materialize_unique_png(
            writer=ExternalPathWriter(outside),
            package_path=package,
            namespace="masks",
            pixels=np.full((5, 7), 128, dtype=np.uint8),
            filename_stem="external_writer",
        )

    assert outside.read_bytes() == b"outside must survive"
    assert not list((package / "masks").glob("*.png"))


def test_rollback_preserves_asset_replaced_after_materialization(tmp_path: Path) -> None:
    original = np.full((5, 7), 31, dtype=np.uint8)
    replacement = np.full((5, 7), 219, dtype=np.uint8)
    asset = materialize_unique_png(
        writer=PngMaskStore(),
        package_path=tmp_path,
        namespace="masks",
        pixels=original,
        filename_stem="identity_guard",
    )
    asset.path.unlink()
    PngMaskStore().save(tmp_path, asset.reference, replacement)

    discard_uncommitted_assets([asset])

    assert np.array_equal(PngMaskStore().load(tmp_path, asset.reference), replacement)


def test_mask_store_falls_back_when_hard_links_are_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported_link(source: Path, destination: Path) -> None:
        del source, destination
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    monkeypatch.setattr(atomic_file_module.os, "link", unsupported_link)
    mask = np.full((5, 7), 91, dtype=np.uint8)
    path = PngMaskStore().save(tmp_path, "masks/fallback.png", mask)

    assert np.array_equal(PngMaskStore().load(tmp_path, "masks/fallback.png"), mask)
    assert not list(path.parent.glob(".*.tmp"))


def test_no_clobber_error_never_uses_replace_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def destination_exists(source: Path, destination: Path) -> None:
        del source
        raise FileExistsError(errno.EEXIST, "already exists", destination)

    def unexpected_replace(source: Path, destination: Path) -> None:
        del source, destination
        pytest.fail("EEXIST must not use the rename fallback")

    monkeypatch.setattr(atomic_file_module.os, "link", destination_exists)
    monkeypatch.setattr(atomic_file_module.os, "replace", unexpected_replace)
    with pytest.raises(MaskStoreError, match="Could not save mask"):
        PngMaskStore().save(
            tmp_path,
            "masks/no-clobber.png",
            np.full((5, 7), 91, dtype=np.uint8),
        )

    assert not (tmp_path / "masks" / "no-clobber.png").exists()
    assert not list((tmp_path / "masks").glob(".*.tmp"))


def test_fallback_reservation_failure_cleans_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported_link(source: Path, destination: Path) -> None:
        del source, destination
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    def failed_identity(descriptor: int) -> object:
        del descriptor
        raise OSError("simulated fstat failure")

    monkeypatch.setattr(atomic_file_module.os, "link", unsupported_link)
    monkeypatch.setattr(atomic_file_module.os, "fstat", failed_identity)
    with pytest.raises(MaskStoreError, match="Could not save mask"):
        PngMaskStore().save(
            tmp_path,
            "masks/reservation-failure.png",
            np.full((5, 7), 91, dtype=np.uint8),
        )

    assert not (tmp_path / "masks" / "reservation-failure.png").exists()
    assert not list((tmp_path / "masks").glob(".*.tmp"))


def test_fallback_replace_failure_cleans_owned_placeholder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unsupported_link(source: Path, destination: Path) -> None:
        del source, destination
        raise OSError(errno.EOPNOTSUPP, "hard links unsupported")

    def failed_replace(source: Path, destination: Path) -> None:
        del source, destination
        raise PermissionError("simulated replace failure")

    monkeypatch.setattr(atomic_file_module.os, "link", unsupported_link)
    monkeypatch.setattr(atomic_file_module.os, "replace", failed_replace)
    with pytest.raises(MaskStoreError, match="Could not save mask"):
        PngMaskStore().save(
            tmp_path,
            "masks/replace-failure.png",
            np.full((5, 7), 91, dtype=np.uint8),
        )

    assert not (tmp_path / "masks" / "replace-failure.png").exists()
    assert not list((tmp_path / "masks").glob(".*.tmp"))
