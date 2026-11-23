from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace

import pytest

import nova_layer.adapters.persistence.durability as durability_module
from nova_layer.adapters.persistence.durability import (
    PersistenceDurabilityError,
    directory_descriptor_durability_barrier,
    directory_durability_barrier,
    sync_directory_tree,
    sync_package_paths,
    sync_regular_file,
)


def _record_sync_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> list[Path]:
    real_open = os.open
    real_close = os.close
    real_fsync = os.fsync
    descriptors: dict[int, Path] = {}
    synced: list[Path] = []

    def tracked_open(path: str | bytes | os.PathLike[str], flags: int, *args: object) -> int:
        descriptor = real_open(path, flags, *args)
        descriptors[descriptor] = Path(path).resolve()
        return descriptor

    def tracked_fsync(descriptor: int) -> None:
        synced.append(descriptors[descriptor])
        real_fsync(descriptor)

    def tracked_close(descriptor: int) -> None:
        descriptors.pop(descriptor, None)
        real_close(descriptor)

    monkeypatch.setattr(durability_module.os, "open", tracked_open)
    monkeypatch.setattr(durability_module.os, "fsync", tracked_fsync)
    monkeypatch.setattr(durability_module.os, "close", tracked_close)
    return synced


def test_sync_regular_file_uses_nofollow_and_ignores_close_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{}\n", encoding="utf-8")
    real_open = os.open
    real_close = os.close
    opened_flags: list[int] = []
    synced: list[int] = []

    def tracked_open(candidate: Path, flags: int) -> int:
        opened_flags.append(flags)
        return real_open(candidate, flags)

    def tracked_fsync(descriptor: int) -> None:
        synced.append(descriptor)

    def close_then_fail(descriptor: int) -> None:
        real_close(descriptor)
        raise OSError("simulated close failure")

    monkeypatch.setattr(durability_module.os, "open", tracked_open)
    monkeypatch.setattr(durability_module.os, "fsync", tracked_fsync)
    monkeypatch.setattr(durability_module.os, "close", close_then_fail)

    sync_regular_file(path)

    assert len(synced) == 1
    assert len(opened_flags) == 1
    assert opened_flags[0] & os.O_NOFOLLOW


def test_sync_error_is_not_hidden_by_close_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{}\n", encoding="utf-8")
    real_close = os.close

    def fail_sync(_descriptor: int) -> None:
        raise OSError("simulated sync failure")

    def close_then_fail(descriptor: int) -> None:
        real_close(descriptor)
        raise OSError("simulated close failure")

    monkeypatch.setattr(durability_module.os, "fsync", fail_sync)
    monkeypatch.setattr(durability_module.os, "close", close_then_fail)

    with pytest.raises(OSError, match="simulated sync failure"):
        sync_regular_file(path)


def test_sync_directory_tree_syncs_files_then_directories_bottom_up(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "Project.tmp"
    deep = root / "renders" / "v0001"
    empty = root / "cache" / "empty"
    deep.mkdir(parents=True)
    empty.mkdir(parents=True)
    frame = deep / "frame_0001.exr"
    manifest = root / "manifest.json"
    frame.write_bytes(b"frame")
    manifest.write_text("{}\n", encoding="utf-8")
    synced = _record_sync_paths(monkeypatch)

    sync_directory_tree(root)

    root = root.resolve()
    deep = deep.resolve()
    renders = (root / "renders").resolve()
    empty = empty.resolve()
    cache = (root / "cache").resolve()
    frame = frame.resolve()
    manifest = manifest.resolve()
    assert set(synced) == {
        frame,
        manifest,
        deep,
        renders,
        empty,
        cache,
        root,
    }
    assert synced.index(frame) < synced.index(deep) < synced.index(renders) < synced.index(root)
    assert synced.index(manifest) < synced.index(root)
    assert synced.index(empty) < synced.index(cache) < synced.index(root)


def test_sync_package_paths_syncs_file_subtree_and_shared_ancestors_once(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = tmp_path / "Project.nova"
    mask_directory = root / "masks"
    render_directory = root / "renders" / "v0002"
    nested_render_directory = render_directory / "tiles"
    unrelated_directory = root / "cache"
    mask_directory.mkdir(parents=True)
    nested_render_directory.mkdir(parents=True)
    unrelated_directory.mkdir(parents=True)
    mask = mask_directory / "new-mask.png"
    frame = render_directory / "frame-0001.exr"
    tile = nested_render_directory / "tile-0001.bin"
    unrelated = unrelated_directory / "old-cache.bin"
    mask.write_bytes(b"mask")
    frame.write_bytes(b"frame")
    tile.write_bytes(b"tile")
    unrelated.write_bytes(b"unrelated")
    synced = _record_sync_paths(monkeypatch)

    sync_package_paths(
        root,
        (
            "masks/new-mask.png",
            "renders/v0002",
            "masks/new-mask.png",
        ),
    )

    resolved_root = root.resolve()
    resolved_mask_directory = mask_directory.resolve()
    resolved_render_root = (root / "renders").resolve()
    resolved_render_directory = render_directory.resolve()
    resolved_nested = nested_render_directory.resolve()
    resolved_mask = mask.resolve()
    resolved_frame = frame.resolve()
    resolved_tile = tile.resolve()
    assert set(synced) == {
        resolved_root,
        resolved_mask_directory,
        resolved_render_root,
        resolved_render_directory,
        resolved_nested,
        resolved_mask,
        resolved_frame,
        resolved_tile,
    }
    assert all(synced.count(path) == 1 for path in set(synced))
    assert synced.index(resolved_mask) < synced.index(resolved_mask_directory)
    assert synced.index(resolved_mask_directory) < synced.index(resolved_root)
    assert synced.index(resolved_frame) < synced.index(resolved_render_directory)
    assert synced.index(resolved_tile) < synced.index(resolved_nested)
    assert synced.index(resolved_nested) < synced.index(resolved_render_directory)
    assert synced.index(resolved_render_directory) < synced.index(resolved_render_root)
    assert synced.index(resolved_render_root) < synced.index(resolved_root)
    assert unrelated.resolve() not in synced
    assert unrelated_directory.resolve() not in synced


@pytest.mark.parametrize(
    "relative_path",
    (
        "../outside.txt",
        "/tmp/absolute-outside.txt",
        "masks/missing.png",
    ),
)
def test_sync_package_paths_rejects_unsafe_or_missing_paths(
    tmp_path: Path,
    relative_path: str,
) -> None:
    root = tmp_path / "Project.nova"
    root.mkdir()
    (tmp_path / "outside.txt").write_bytes(b"outside")

    with pytest.raises(PersistenceDurabilityError):
        sync_package_paths(root, (relative_path,))


@pytest.mark.parametrize("link_kind", ("leaf", "ancestor"))
def test_sync_package_paths_rejects_symlinks(
    tmp_path: Path,
    link_kind: str,
) -> None:
    root = tmp_path / "Project.nova"
    root.mkdir()
    outside_directory = tmp_path / "outside"
    outside_directory.mkdir()
    outside_file = outside_directory / "valuable.bin"
    outside_file.write_bytes(b"preserve")
    if link_kind == "leaf":
        masks = root / "masks"
        masks.mkdir()
        relative_path = "masks/link.bin"
        link = root / relative_path
        target = outside_file
        directory = False
    else:
        relative_path = "alias/valuable.bin"
        link = root / "alias"
        target = outside_directory
        directory = True
    try:
        link.symlink_to(target, target_is_directory=directory)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(PersistenceDurabilityError):
        sync_package_paths(root, (relative_path,))
    assert outside_file.read_bytes() == b"preserve"


@pytest.mark.parametrize("special_location", ("leaf", "subtree"))
def test_sync_package_paths_rejects_special_entries(
    tmp_path: Path,
    special_location: str,
) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs are unavailable")
    root = tmp_path / "Project.nova"
    root.mkdir()
    if special_location == "leaf":
        fifo = root / "asset.pipe"
        relative_path = fifo.name
    else:
        subtree = root / "renders" / "v0003"
        subtree.mkdir(parents=True)
        fifo = subtree / "asset.pipe"
        relative_path = "renders/v0003"
    os.mkfifo(fifo)

    with pytest.raises(PersistenceDurabilityError):
        sync_package_paths(root, (relative_path,))


def test_sync_regular_file_rejects_symlink_without_opening_it(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "valuable.txt"
    target.write_text("preserve", encoding="utf-8")
    link = tmp_path / "manifest.json"
    try:
        link.symlink_to(target)
    except OSError:
        pytest.skip("symlinks are unavailable")

    def unexpected_open(*_args: object, **_kwargs: object) -> int:
        pytest.fail("a symlink must be rejected before open")

    monkeypatch.setattr(durability_module.os, "open", unexpected_open)

    with pytest.raises(PersistenceDurabilityError, match="regular file"):
        sync_regular_file(link)
    assert target.read_text(encoding="utf-8") == "preserve"


@pytest.mark.parametrize("entry_kind", ["symlink", "fifo"])
def test_sync_directory_tree_rejects_symlink_and_special_entries(
    tmp_path: Path,
    entry_kind: str,
) -> None:
    root = tmp_path / "Project.tmp"
    root.mkdir()
    unsafe = root / "unsafe"
    if entry_kind == "symlink":
        target = tmp_path / "outside"
        target.mkdir()
        try:
            unsafe.symlink_to(target, target_is_directory=True)
        except OSError:
            pytest.skip("symlinks are unavailable")
    else:
        if not hasattr(os, "mkfifo"):
            pytest.skip("FIFOs are unavailable")
        os.mkfifo(unsafe)

    with pytest.raises(PersistenceDurabilityError, match="symbolic links or special"):
        sync_directory_tree(root)


def test_directory_barrier_fsyncs_before_macos_fullfsync(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, int]] = []
    full_sync_command = 51

    def record_fsync(descriptor: int) -> None:
        events.append(("fsync", descriptor))

    def record_fullfsync(descriptor: int, command: int) -> int:
        events.append(("fullfsync", descriptor))
        assert command == full_sync_command
        return 0

    monkeypatch.setattr(durability_module, "_IS_MACOS", True)
    monkeypatch.setattr(durability_module.os, "fsync", record_fsync)
    monkeypatch.setattr(
        durability_module,
        "fcntl",
        SimpleNamespace(F_FULLFSYNC=full_sync_command, fcntl=record_fullfsync),
    )

    directory_durability_barrier(tmp_path)

    assert [name for name, _descriptor in events] == ["fsync", "fullfsync"]
    assert events[0][1] == events[1][1]


def test_directory_descriptor_barrier_uses_pinned_fd_without_reopening_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    descriptor = os.open(tmp_path, os.O_RDONLY | os.O_DIRECTORY)
    events: list[tuple[str, int]] = []

    def reject_open(*_args: object, **_kwargs: object) -> int:
        pytest.fail("a descriptor barrier must not reopen its display path")

    monkeypatch.setattr(durability_module, "_IS_MACOS", False)
    monkeypatch.setattr(durability_module.os, "open", reject_open)
    monkeypatch.setattr(
        durability_module.os,
        "fsync",
        lambda value: events.append(("fsync", value)),
    )
    try:
        directory_descriptor_durability_barrier(descriptor, tmp_path)
        assert os.fstat(descriptor).st_ino == tmp_path.lstat().st_ino
    finally:
        os.close(descriptor)

    assert events == [("fsync", descriptor)]


def test_directory_descriptor_barrier_rejects_regular_file_fd(
    tmp_path: Path,
) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{}\n", encoding="utf-8")
    descriptor = os.open(path, os.O_RDONLY)
    try:
        with pytest.raises(PersistenceDurabilityError, match="requires a directory"):
            directory_descriptor_durability_barrier(descriptor, path)
    finally:
        os.close(descriptor)
