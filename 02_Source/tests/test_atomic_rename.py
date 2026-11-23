from __future__ import annotations

import ctypes
import errno
import os
import stat
from pathlib import Path
from typing import Any

import pytest

import nova_layer.adapters.persistence.atomic_rename as atomic_rename_module
from nova_layer.adapters.persistence.atomic_rename import rename_no_replace


@pytest.mark.parametrize("entry_kind", ("file", "directory"))
def test_rename_no_replace_moves_entry_when_destination_is_absent(
    tmp_path: Path,
    entry_kind: str,
) -> None:
    source = tmp_path / "source"
    destination = tmp_path / "destination"
    if entry_kind == "file":
        source.write_bytes(b"source bytes")
    else:
        source.mkdir()
        (source / "payload.bin").write_bytes(b"source bytes")
    source_identity = source.lstat().st_dev, source.lstat().st_ino

    rename_no_replace(source, destination)

    assert not os.path.lexists(source)
    destination_stat = destination.lstat()
    assert (destination_stat.st_dev, destination_stat.st_ino) == source_identity


@pytest.mark.parametrize("destination_kind", ("file", "directory", "symlink", "fifo"))
def test_rename_no_replace_preserves_existing_destination_and_source(
    tmp_path: Path,
    destination_kind: str,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "payload.bin").write_bytes(b"committed source")
    destination = tmp_path / "destination"
    if destination_kind == "file":
        destination.write_bytes(b"existing file")
    elif destination_kind == "directory":
        destination.mkdir()
    elif destination_kind == "symlink":
        try:
            destination.symlink_to(tmp_path / "missing-target")
        except OSError:
            pytest.skip("symlinks are unavailable")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFOs are unavailable")
        os.mkfifo(destination)
    destination_before = destination.lstat()

    with pytest.raises(OSError) as raised:
        rename_no_replace(source, destination)

    assert raised.value.errno in {errno.EEXIST, errno.ENOTEMPTY}
    assert source.is_dir()
    destination_after = destination.lstat()
    assert (destination_after.st_dev, destination_after.st_ino) == (
        destination_before.st_dev,
        destination_before.st_ino,
    )
    assert stat.S_IFMT(destination_after.st_mode) == stat.S_IFMT(
        destination_before.st_mode
    )


@pytest.mark.skipif(os.name == "nt", reason="directory descriptors are POSIX-only")
def test_rename_no_replace_supports_validated_parent_descriptor(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    (source / "payload.bin").write_bytes(b"anchored")
    parent_descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        rename_no_replace(
            source.name,
            "destination",
            source_dir_fd=parent_descriptor,
            destination_dir_fd=parent_descriptor,
        )
    finally:
        os.close(parent_descriptor)

    assert not source.exists()
    assert (tmp_path / "destination" / "payload.bin").read_bytes() == b"anchored"


@pytest.mark.skipif(os.name == "nt", reason="directory descriptors are POSIX-only")
def test_descriptor_relative_rename_does_not_replace_appearing_destination(
    tmp_path: Path,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    parent_descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        destination.mkdir()
        appeared = destination.lstat()
        with pytest.raises(OSError) as raised:
            rename_no_replace(
                source.name,
                destination.name,
                source_dir_fd=parent_descriptor,
                destination_dir_fd=parent_descriptor,
            )
    finally:
        os.close(parent_descriptor)

    assert raised.value.errno in {errno.EEXIST, errno.ENOTEMPTY}
    current = destination.lstat()
    assert (current.st_dev, current.st_ino) == (appeared.st_dev, appeared.st_ino)
    assert source.is_dir()


def test_rename_no_replace_fails_closed_on_unsupported_posix_platform(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    monkeypatch.setattr(atomic_rename_module.sys, "platform", "unsupported-posix")

    with pytest.raises(OSError) as raised:
        rename_no_replace(source, destination)

    assert raised.value.errno == errno.ENOTSUP
    assert source.is_dir()
    assert not os.path.lexists(destination)


@pytest.mark.parametrize(
    ("source_name", "destination_name"),
    (("source\x00suffix", "destination"), ("source", "destination\x00suffix")),
)
def test_rename_no_replace_rejects_embedded_null_before_system_call(
    tmp_path: Path,
    source_name: str,
    destination_name: str,
) -> None:
    source = tmp_path / "source"
    source.write_bytes(b"must remain")

    with pytest.raises(ValueError, match="embedded null byte"):
        rename_no_replace(tmp_path / source_name, tmp_path / destination_name)

    assert source.read_bytes() == b"must remain"
    assert not (tmp_path / "destination").exists()


@pytest.mark.parametrize("platform", ("darwin", "linux"))
def test_rename_no_replace_reports_missing_platform_symbol_as_unsupported(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    platform: str,
) -> None:
    class MissingRenameLibrary:
        pass

    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    monkeypatch.setattr(atomic_rename_module.sys, "platform", platform)
    monkeypatch.setattr(
        atomic_rename_module.ctypes,
        "CDLL",
        lambda *_args, **_kwargs: MissingRenameLibrary(),
    )

    with pytest.raises(OSError) as raised:
        rename_no_replace(source, destination)

    assert raised.value.errno == errno.ENOTSUP
    assert raised.value.filename == destination
    assert source.is_dir()
    assert not destination.exists()


@pytest.mark.parametrize("reported_errno", (errno.EACCES, 0))
def test_rename_no_replace_preserves_system_errno_with_eio_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reported_errno: int,
) -> None:
    class FailingRename:
        argtypes: list[Any] = []
        restype: Any = None

        def __call__(self, *_args: object) -> int:
            ctypes.set_errno(reported_errno)
            return -1

    class FailingRenameLibrary:
        renameatx_np = FailingRename()

    source = tmp_path / "source"
    source.mkdir()
    destination = tmp_path / "destination"
    monkeypatch.setattr(atomic_rename_module.sys, "platform", "darwin")
    monkeypatch.setattr(
        atomic_rename_module.ctypes,
        "CDLL",
        lambda *_args, **_kwargs: FailingRenameLibrary(),
    )

    with pytest.raises(OSError) as raised:
        rename_no_replace(source, destination)

    assert raised.value.errno == (reported_errno or errno.EIO)
    assert raised.value.filename == destination
    assert source.is_dir()
    assert not destination.exists()
