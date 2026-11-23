from __future__ import annotations

import json
import os
import select
import stat
import subprocess
import sys
import threading
from pathlib import Path
from uuid import UUID

import pytest

import nova_layer.adapters.persistence.directory_lease as directory_lease_module
from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
    DirectoryRetirementAction,
    DirectoryRetirementState,
    collect_inactive_detached_markers,
    inspect_directory_retirement,
    inspect_directory_retirements,
    remove_inactive_leased_directory,
)


def _require_attach_support() -> None:
    if (
        directory_lease_module.fcntl is None
        or not directory_lease_module._supports_handle_relative_removal()
    ):
        pytest.skip("safe handle-relative directory lease attachment is unavailable")


def _detached_marker_paths(directory: Path) -> list[Path]:
    return sorted(
        (
            candidate
            for candidate in directory.iterdir()
            if candidate.name.startswith(f"{ACTIVE_DIRECTORY_LOCK_NAME}.")
            and candidate.name.endswith(
                (
                    directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX,
                    directory_lease_module.DETACHED_MARKER_CLEANUP_SUFFIX,
                )
            )
        ),
        key=lambda candidate: candidate.name,
    )


def test_attach_existing_at_targets_supplied_original_directory_descriptor(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    moved = tmp_path / "moved-original"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease: ActiveDirectoryLease | None = None

    try:
        directory.rename(moved)
        directory.mkdir()
        (directory / "sentinel.txt").write_text("replacement", encoding="utf-8")

        lease = ActiveDirectoryLease.attach_existing_at(
            directory,
            directory_descriptor=descriptor,
            expected_identity=identity,
        )

        assert (moved / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
        assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()
        assert lease.marker_is_linked_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity

        assert lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        lease.release(remove_marker=False)
        lease = None
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity
    finally:
        if lease is not None:
            lease.release(remove_marker=False)
        os.close(descriptor)


def test_try_claim_existing_at_uses_original_fd_and_rejects_wrong_identity(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "claimable"
    moved = tmp_path / "moved-claimable"
    directory.mkdir()
    seed = ActiveDirectoryLease.attach_existing(directory)
    seed.release(remove_marker=False)
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    claim: ActiveDirectoryLease | None = None

    try:
        directory.rename(moved)
        directory.mkdir()
        foreign_marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
        foreign_marker.write_text("foreign marker", encoding="utf-8")
        replacement = directory.lstat()
        replacement_identity = (replacement.st_dev, replacement.st_ino)

        assert (
            ActiveDirectoryLease.try_claim_existing_at(
                directory,
                directory_descriptor=descriptor,
                expected_identity=replacement_identity,
            )
            is None
        )
        assert foreign_marker.read_text(encoding="utf-8") == "foreign marker"

        claim = ActiveDirectoryLease.try_claim_existing_at(
            directory,
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert claim is not None
        assert claim.marker_is_linked_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert foreign_marker.read_text(encoding="utf-8") == "foreign marker"
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity

        assert claim.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        claim.release(remove_marker=False)
        claim = None
    finally:
        if claim is not None:
            claim.release(remove_marker=False)
        os.close(descriptor)


def test_try_claim_existing_at_accepts_exact_required_purpose(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "typed-claimable"
    directory.mkdir()
    seed = ActiveDirectoryLease.attach_existing(
        directory,
        purpose="object_workflow_backup_recovery",
    )
    seed.release(remove_marker=False)
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    claim: ActiveDirectoryLease | None = None

    try:
        claim = ActiveDirectoryLease.try_claim_existing_at(
            directory,
            directory_descriptor=descriptor,
            expected_identity=identity,
            required_purposes=frozenset({"object_workflow_backup_recovery"}),
        )

        assert claim is not None
        assert claim.marker_is_linked_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity
    finally:
        if claim is not None:
            claim.release(remove_marker=False)
        os.close(descriptor)


@pytest.mark.parametrize(
    ("marker_purpose", "malformed_purpose"),
    [
        ("object_workflow_save_publish", False),
        (None, False),
        ("object_workflow_backup_recovery", True),
    ],
    ids=("wrong", "missing", "malformed"),
)
def test_try_claim_existing_at_rejects_invalid_required_purpose_and_preserves_dirfd(
    tmp_path: Path,
    marker_purpose: str | None,
    malformed_purpose: bool,
) -> None:
    _require_attach_support()
    directory = tmp_path / "typed-claimable"
    directory.mkdir()
    seed = ActiveDirectoryLease.attach_existing(
        directory,
        purpose=marker_purpose,
    )
    seed.release(remove_marker=False)
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    if malformed_purpose:
        payload = json.loads(marker.read_text(encoding="utf-8"))
        payload["purpose"] = 7
        marker.write_text(
            json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    untyped_claim: ActiveDirectoryLease | None = None

    try:
        assert (
            ActiveDirectoryLease.try_claim_existing_at(
                directory,
                directory_descriptor=descriptor,
                expected_identity=identity,
                required_purposes=frozenset({"object_workflow_backup_recovery"}),
            )
            is None
        )
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity

        # The rejected claim must release only its marker fd and lock; the
        # caller-owned directory fd remains usable for a subsequent claim.
        untyped_claim = ActiveDirectoryLease.try_claim_existing_at(
            directory,
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert untyped_claim is not None
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity
    finally:
        if untyped_claim is not None:
            untyped_claim.release(remove_marker=False)
        os.close(descriptor)


def test_try_claim_existing_at_purpose_close_cancellation_preserves_reused_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "typed-claimable"
    directory.mkdir()
    seed = ActiveDirectoryLease.attach_existing(
        directory,
        purpose="object_workflow_save_publish",
    )
    seed.release(remove_marker=False)
    directory_descriptor = os.open(
        directory,
        directory_lease_module._directory_open_flags(),
    )
    opened = os.fstat(directory_descriptor)
    identity = (opened.st_dev, opened.st_ino)
    foreign = tmp_path / "foreign-descriptor.txt"
    foreign.write_bytes(b"keep this descriptor open")
    real_open = os.open
    real_close = os.close
    real_fstat = os.fstat
    marker_descriptor: int | None = None
    reused_descriptor: int | None = None
    untyped_claim: ActiveDirectoryLease | None = None
    cancellation = KeyboardInterrupt("close completed before cancellation")

    def record_marker_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal marker_descriptor
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == ACTIVE_DIRECTORY_LOCK_NAME and dir_fd == directory_descriptor:
            marker_descriptor = descriptor
        return descriptor

    def close_then_reuse(descriptor: int) -> None:
        nonlocal reused_descriptor
        real_close(descriptor)
        if descriptor == marker_descriptor and reused_descriptor is None:
            reused_descriptor = real_open(foreign, os.O_RDONLY | os.O_NOFOLLOW)
            assert reused_descriptor == descriptor
            raise cancellation

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(directory_lease_module.os, "open", record_marker_open)
            patcher.setattr(directory_lease_module.os, "close", close_then_reuse)
            with pytest.raises(KeyboardInterrupt) as raised:
                ActiveDirectoryLease.try_claim_existing_at(
                    directory,
                    directory_descriptor=directory_descriptor,
                    expected_identity=identity,
                    required_purposes=frozenset({"object_workflow_backup_recovery"}),
                )

        assert raised.value is cancellation
        assert marker_descriptor is not None
        assert reused_descriptor == marker_descriptor
        assert os.read(reused_descriptor, 128) == b"keep this descriptor open"
        directory_after = real_fstat(directory_descriptor)
        assert (directory_after.st_dev, directory_after.st_ino) == identity
        untyped_claim = ActiveDirectoryLease.try_claim_existing_at(
            directory,
            directory_descriptor=directory_descriptor,
            expected_identity=identity,
        )
        assert untyped_claim is not None
    finally:
        if untyped_claim is not None:
            untyped_claim.release(remove_marker=False)
        if reused_descriptor is not None:
            real_close(reused_descriptor)
        real_close(directory_descriptor)


def test_marker_is_linked_at_rejects_replacement_marker_inode(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "linked-marker"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )

    try:
        os.unlink(ACTIVE_DIRECTORY_LOCK_NAME, dir_fd=descriptor)
        replacement_marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
        replacement_marker.write_text("replacement marker", encoding="utf-8")

        assert not lease.marker_is_linked_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert not lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert replacement_marker.read_text(encoding="utf-8") == "replacement marker"
    finally:
        lease.release(remove_marker=False)
        assert os.fstat(descriptor)
        os.close(descriptor)


def test_detach_marker_at_unlinks_only_from_supplied_original_directory(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "detachable"
    moved = tmp_path / "moved-detachable"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )

    try:
        directory.rename(moved)
        directory.mkdir()
        foreign_marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
        foreign_marker.write_text("preserve foreign marker", encoding="utf-8")

        assert lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert not (moved / ACTIVE_DIRECTORY_LOCK_NAME).exists()
        assert foreign_marker.read_text(encoding="utf-8") == "preserve foreign marker"
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity
    finally:
        lease.release(remove_marker=False)
        os.close(descriptor)


def test_detach_marker_at_marker_name_aba_preserves_replacement_and_quarantines_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "marker-name-aba"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    marker_before = marker.lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    quarantine_name = f"{ACTIVE_DIRECTORY_LOCK_NAME}.leased.quarantine"
    quarantine = directory / quarantine_name
    replacement_payload = b"preserve replacement marker\n"
    real_rename_no_replace = directory_lease_module.rename_no_replace
    injected = False
    replacement_identity: tuple[int, int] | None = None

    def replace_after_proof_before_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected, replacement_identity
        if (
            not injected
            and source == ACTIVE_DIRECTORY_LOCK_NAME
            and source_dir_fd == descriptor
            and destination_dir_fd == descriptor
        ):
            os.rename(
                ACTIVE_DIRECTORY_LOCK_NAME,
                quarantine_name,
                src_dir_fd=descriptor,
                dst_dir_fd=descriptor,
            )
            replacement_descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=descriptor,
            )
            try:
                os.write(replacement_descriptor, replacement_payload)
                os.fsync(replacement_descriptor)
                replacement = os.fstat(replacement_descriptor)
                replacement_identity = (replacement.st_dev, replacement.st_ino)
            finally:
                os.close(replacement_descriptor)
            injected = True
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        replace_after_proof_before_rename,
    )

    detach_result: bool | None = None
    locked_before_release = False
    reclaimable_after_release = False
    replacement_preserved = False
    quarantine_preserved = False
    try:
        detach_result = lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert injected

        quarantine_now = quarantine.lstat()
        quarantine_preserved = (
            quarantine_now.st_dev,
            quarantine_now.st_ino,
        ) == marker_identity

        if marker.is_file() and replacement_identity is not None:
            replacement_now = marker.lstat()
            replacement_preserved = (
                replacement_now.st_dev,
                replacement_now.st_ino,
            ) == replacement_identity and marker.read_bytes() == replacement_payload

        probe = os.open(
            quarantine_name,
            os.O_RDWR | os.O_NOFOLLOW,
            dir_fd=descriptor,
        )
        try:
            try:
                directory_lease_module.fcntl.flock(
                    probe,
                    directory_lease_module.fcntl.LOCK_EX | directory_lease_module.fcntl.LOCK_NB,
                )
            except BlockingIOError:
                locked_before_release = True
            else:
                directory_lease_module.fcntl.flock(
                    probe,
                    directory_lease_module.fcntl.LOCK_UN,
                )
        finally:
            os.close(probe)

        assert not lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        lease.release(remove_marker=False)
        reclaimed = os.open(
            quarantine_name,
            os.O_RDWR | os.O_NOFOLLOW,
            dir_fd=descriptor,
        )
        try:
            directory_lease_module.fcntl.flock(
                reclaimed,
                directory_lease_module.fcntl.LOCK_EX | directory_lease_module.fcntl.LOCK_NB,
            )
            reclaimable_after_release = True
            directory_lease_module.fcntl.flock(
                reclaimed,
                directory_lease_module.fcntl.LOCK_UN,
            )
        finally:
            os.close(reclaimed)

        # A crash between quarantine and retry must leave the exact leased
        # marker discoverable. Reclaimability after release is the minimum
        # contract a startup quarantine sweeper will need.
        assert (
            detach_result,
            replacement_preserved,
            quarantine_preserved,
            locked_before_release,
            reclaimable_after_release,
            lease.active,
        ) == (False, True, True, True, True, False)
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity
    finally:
        lease.release(remove_marker=False)
        os.close(descriptor)


def test_detach_marker_at_classifies_error_after_visible_tombstone_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "reported-rename-error"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )
    marker_before = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    real_rename_no_replace = directory_lease_module.rename_no_replace

    def rename_then_report_error(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        raise OSError("simulated error after visible rename")

    try:
        monkeypatch.setattr(
            directory_lease_module,
            "rename_no_replace",
            rename_then_report_error,
        )

        assert lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()
        tombstones = list(
            directory.glob(
                f"{ACTIVE_DIRECTORY_LOCK_NAME}.*"
                f"{directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX}"
            )
        )
        assert len(tombstones) == 1
        tombstone = tombstones[0].lstat()
        assert (tombstone.st_dev, tombstone.st_ino) == marker_identity
        assert not lease.marker_is_linked_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
    finally:
        lease.release(remove_marker=False)
        os.close(descriptor)


def test_detach_marker_at_confirmed_retry_still_requires_exact_directory_handle(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "confirmed-detach"
    foreign_directory = tmp_path / "foreign-detach-target"
    directory.mkdir()
    foreign_directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    foreign_descriptor = os.open(
        foreign_directory,
        directory_lease_module._directory_open_flags(),
    )
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    foreign_opened = os.fstat(foreign_descriptor)
    foreign_identity = (foreign_opened.st_dev, foreign_opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )

    try:
        assert lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert not lease.detach_marker_at(
            directory_descriptor=foreign_descriptor,
            expected_identity=foreign_identity,
        )
        assert not lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=foreign_identity,
        )
    finally:
        lease.release(remove_marker=False)
        os.close(foreign_descriptor)
        os.close(descriptor)


def test_detach_marker_at_visible_rename_cancellation_updates_lease_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "interrupted-tombstone-rename"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )
    real_rename_no_replace = directory_lease_module.rename_no_replace
    interruption = KeyboardInterrupt("simulated cancellation after visible rename")

    def rename_then_interrupt(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        raise interruption

    try:
        monkeypatch.setattr(
            directory_lease_module,
            "rename_no_replace",
            rename_then_interrupt,
        )
        with pytest.raises(KeyboardInterrupt) as raised:
            lease.detach_marker_at(
                directory_descriptor=descriptor,
                expected_identity=identity,
            )

        assert raised.value is interruption
        assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()
        assert not lease.marker_is_linked_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert (
            len(
                list(
                    directory.glob(
                        f"{ACTIVE_DIRECTORY_LOCK_NAME}.*"
                        f"{directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX}"
                    )
                )
            )
            == 1
        )
    finally:
        lease.release(remove_marker=False)
        os.close(descriptor)


def test_detach_marker_at_rejects_nonregular_canonical_after_visible_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "nonregular-canonical-race"
    directory.mkdir()
    outside = tmp_path / "outside-marker-target"
    outside.write_text("preserve outside", encoding="utf-8")
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )
    marker_before = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    real_rename_no_replace = directory_lease_module.rename_no_replace
    injected = False

    def rename_then_install_symlink(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if not injected and source == ACTIVE_DIRECTORY_LOCK_NAME:
            (directory / ACTIVE_DIRECTORY_LOCK_NAME).symlink_to(outside)
            injected = True

    try:
        monkeypatch.setattr(
            directory_lease_module,
            "rename_no_replace",
            rename_then_install_symlink,
        )

        assert not lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
        assert marker.is_symlink()
        assert marker.read_text(encoding="utf-8") == "preserve outside"
        tombstones = list(
            directory.glob(
                f"{ACTIVE_DIRECTORY_LOCK_NAME}.*"
                f"{directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX}"
            )
        )
        assert len(tombstones) == 1
        tombstone = tombstones[0].lstat()
        assert (tombstone.st_dev, tombstone.st_ino) == marker_identity
    finally:
        lease.release(remove_marker=False)
        os.close(descriptor)


def test_detach_marker_at_uuid_collision_is_bounded_and_preserves_both_entries(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "detach-name-collision"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    marker_before = marker.lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    fixed_uuid = UUID(int=0)
    collision = directory / (
        f"{ACTIVE_DIRECTORY_LOCK_NAME}.{fixed_uuid.hex}"
        f"{directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX}"
    )
    collision.write_text("preserve collision", encoding="utf-8")
    calls = 0

    def fixed_uuid4() -> UUID:
        nonlocal calls
        calls += 1
        return fixed_uuid

    try:
        monkeypatch.setattr(directory_lease_module, "uuid4", fixed_uuid4)

        assert not lease.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        marker_after = marker.lstat()
        assert (marker_after.st_dev, marker_after.st_ino) == marker_identity
        assert collision.read_text(encoding="utf-8") == "preserve collision"
        assert calls == directory_lease_module._DETACH_TOMBSTONE_ATTEMPTS
    finally:
        lease.release()
        os.close(descriptor)


def test_detach_marker_at_restore_cancellation_preserves_replacement_and_state(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "restore-cancellation"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    lease = ActiveDirectoryLease.attach_existing_at(
        directory,
        directory_descriptor=descriptor,
        expected_identity=identity,
    )
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    marker_before = marker.lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    leased_quarantine = directory / f"{ACTIVE_DIRECTORY_LOCK_NAME}.leased.quarantine"
    replacement_payload = b"replacement survives restore cancellation\n"
    real_rename_no_replace = directory_lease_module.rename_no_replace
    interruption = KeyboardInterrupt("simulated cancellation after marker restore")
    injected = False

    def replace_then_interrupt_restore(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        if not injected and source == ACTIVE_DIRECTORY_LOCK_NAME:
            os.rename(
                ACTIVE_DIRECTORY_LOCK_NAME,
                leased_quarantine.name,
                src_dir_fd=descriptor,
                dst_dir_fd=descriptor,
            )
            replacement_descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=descriptor,
            )
            try:
                os.write(replacement_descriptor, replacement_payload)
                os.fsync(replacement_descriptor)
            finally:
                os.close(replacement_descriptor)
            injected = True
            real_rename_no_replace(
                source,
                destination,
                source_dir_fd=source_dir_fd,
                destination_dir_fd=destination_dir_fd,
            )
            return

        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if destination == ACTIVE_DIRECTORY_LOCK_NAME:
            raise interruption

    try:
        monkeypatch.setattr(
            directory_lease_module,
            "rename_no_replace",
            replace_then_interrupt_restore,
        )
        with pytest.raises(KeyboardInterrupt) as raised:
            lease.detach_marker_at(
                directory_descriptor=descriptor,
                expected_identity=identity,
            )

        assert raised.value is interruption
        assert marker.read_bytes() == replacement_payload
        quarantine_now = leased_quarantine.lstat()
        assert (quarantine_now.st_dev, quarantine_now.st_ino) == marker_identity

        # Default release must respect the reconciled canonical-link state and
        # leave the foreign replacement untouched.
        lease.release()
        assert marker.read_bytes() == replacement_payload
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity
    finally:
        lease.release(remove_marker=False)
        os.close(descriptor)


def test_attach_existing_at_interrupt_cleans_marker_but_not_caller_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "interrupted-handle-attach"
    directory.mkdir()
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    identity = (opened.st_dev, opened.st_ino)
    real_write = directory_lease_module.os.write
    interruption = KeyboardInterrupt("simulated handle-relative attach cancellation")

    def interrupt_write(_descriptor: int, _payload: object) -> int:
        raise interruption

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(directory_lease_module.os, "write", interrupt_write)
            with pytest.raises(KeyboardInterrupt) as raised:
                ActiveDirectoryLease.attach_existing_at(
                    directory,
                    directory_descriptor=descriptor,
                    expected_identity=identity,
                )

        assert raised.value is interruption
        assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()
        assert (os.fstat(descriptor).st_dev, os.fstat(descriptor).st_ino) == identity

        # The failed attachment released its marker fd/flock, so the same caller
        # descriptor can immediately attach and clean up a new marker.
        monkeypatch.setattr(directory_lease_module.os, "write", real_write)
        retry = ActiveDirectoryLease.attach_existing_at(
            directory,
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        assert retry.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=identity,
        )
        retry.release(remove_marker=False)
    finally:
        os.close(descriptor)


def test_attach_existing_preserves_payload_and_follows_directory_rename(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    moved = tmp_path / "retired"
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_text("keep", encoding="utf-8")

    lease = ActiveDirectoryLease.attach_existing(directory)
    directory.rename(moved)
    try:
        assert lease.owns_directory(moved)
        assert (moved / "payload.txt").read_text(encoding="utf-8") == "keep"
        assert (moved / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    finally:
        lease.release(marker_directory=moved)

    assert (moved / "payload.txt").read_text(encoding="utf-8") == "keep"
    assert not (moved / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_path_detach_marker_name_aba_preserves_replacement_and_caller_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "path-marker-name-aba"
    lease = ActiveDirectoryLease.create(directory)
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    displaced_marker = directory / f"{ACTIVE_DIRECTORY_LOCK_NAME}.leased-by-test"
    directory_descriptor = os.open(
        directory,
        directory_lease_module._directory_open_flags(),
    )
    directory_open = os.fstat(directory_descriptor)
    directory_identity = (directory_open.st_dev, directory_open.st_ino)
    marker_before = marker.lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    replacement_payload = b"caller-owned replacement marker\n"
    real_lstat = Path.lstat
    real_stat = directory_lease_module.os.stat
    injected = False
    replacement_identity: tuple[int, int] | None = None

    def inject_replacement_after_exact_link_proof() -> None:
        nonlocal injected, replacement_identity
        os.rename(
            ACTIVE_DIRECTORY_LOCK_NAME,
            displaced_marker.name,
            src_dir_fd=directory_descriptor,
            dst_dir_fd=directory_descriptor,
        )
        replacement_descriptor = os.open(
            ACTIVE_DIRECTORY_LOCK_NAME,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
            0o600,
            dir_fd=directory_descriptor,
        )
        try:
            os.write(replacement_descriptor, replacement_payload)
            os.fsync(replacement_descriptor)
            replacement = os.fstat(replacement_descriptor)
            replacement_identity = (replacement.st_dev, replacement.st_ino)
        finally:
            os.close(replacement_descriptor)
        injected = True

    def lstat_then_replace(path: Path) -> os.stat_result:
        current = real_lstat(path)
        if not injected and path == marker and (current.st_dev, current.st_ino) == marker_identity:
            inject_replacement_after_exact_link_proof()
        return current

    def stat_then_replace(
        path: str | bytes | os.PathLike[str] | os.PathLike[bytes] | int,
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        current: os.stat_result = real_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )
        if not injected and path == ACTIVE_DIRECTORY_LOCK_NAME and dir_fd is not None:
            opened_directory = os.fstat(dir_fd)
            if (opened_directory.st_dev, opened_directory.st_ino) == directory_identity and (
                current.st_dev,
                current.st_ino,
            ) == marker_identity:
                inject_replacement_after_exact_link_proof()
        return current

    monkeypatch.setattr(Path, "lstat", lstat_then_replace)
    monkeypatch.setattr(directory_lease_module.os, "stat", stat_then_replace)

    try:
        detached = lease.detach_marker(marker_directory=directory)

        assert injected
        assert detached is False
        assert lease.active
        assert marker.read_bytes() == replacement_payload
        assert replacement_identity is not None
        replacement_now = marker.lstat()
        assert (replacement_now.st_dev, replacement_now.st_ino) == replacement_identity
        displaced_now = displaced_marker.lstat()
        assert (displaced_now.st_dev, displaced_now.st_ino) == marker_identity

        # The first failure must stay failed on retry even though the exact lease
        # inode has already been quarantined away from the canonical name.
        assert not lease.detach_marker(marker_directory=directory)

        # detach_marker() must not consume the caller's live lease. A later
        # default release must reconcile state without deleting the foreign
        # canonical entry, and it must not close the caller-owned directory fd.
        lease.release(marker_directory=directory)
        assert not lease.active
        assert marker.read_bytes() == replacement_payload
        assert (os.fstat(directory_descriptor).st_dev, os.fstat(directory_descriptor).st_ino) == (
            directory_identity
        )
        directory_now = directory.lstat()
        assert (directory_now.st_dev, directory_now.st_ino) == directory_identity
    finally:
        lease.release(remove_marker=False)
        os.close(directory_descriptor)


def test_attach_existing_inactive_marker_must_be_reclaimed_not_overwritten(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_text("keep", encoding="utf-8")
    lease = ActiveDirectoryLease.attach_existing(directory)
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    marker_identity = marker.lstat().st_ino
    lease.release(remove_marker=False)

    with pytest.raises(OSError):
        ActiveDirectoryLease.attach_existing(directory)

    assert marker.lstat().st_ino == marker_identity
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    try:
        assert claim.active
        assert payload.read_text(encoding="utf-8") == "keep"
    finally:
        claim.release()


@pytest.mark.parametrize("failure_point", ["write", "fsync"])
def test_attach_existing_failure_removes_only_its_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_point: str,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_text("keep", encoding="utf-8")

    if failure_point == "write":
        monkeypatch.setattr(
            directory_lease_module.os,
            "write",
            lambda _descriptor, _payload: (_ for _ in ()).throw(
                OSError("simulated marker write failure")
            ),
        )
    else:
        real_fsync = directory_lease_module.os.fsync
        calls = 0

        def fail_first_fsync(descriptor: int) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise OSError("simulated marker fsync failure")
            real_fsync(descriptor)

        monkeypatch.setattr(directory_lease_module.os, "fsync", fail_first_fsync)

    with pytest.raises(OSError):
        ActiveDirectoryLease.attach_existing(directory)

    assert directory.is_dir()
    assert payload.read_text(encoding="utf-8") == "keep"
    assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_attach_existing_failure_cleanup_marker_name_aba_preserves_error_and_markers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "failed-attach-marker-name-aba"
    directory.mkdir()
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    quarantine_name = f"{ACTIVE_DIRECTORY_LOCK_NAME}.original-by-test"
    quarantine = directory / quarantine_name
    replacement_payload = b"foreign replacement marker survives failed attach\n"
    original_error = OSError("simulated original marker write failure")
    real_write = directory_lease_module.os.write
    real_rename_no_replace = directory_lease_module.rename_no_replace
    injected = False
    original_marker_identity: tuple[int, int] | None = None
    replacement_identity: tuple[int, int] | None = None

    def fail_marker_write(_descriptor: int, _payload: object) -> int:
        raise original_error

    def replace_before_cleanup_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected, original_marker_identity, replacement_identity
        if (
            not injected
            and source == ACTIVE_DIRECTORY_LOCK_NAME
            and source_dir_fd is not None
            and source_dir_fd == destination_dir_fd
        ):
            original = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=source_dir_fd,
                follow_symlinks=False,
            )
            original_marker_identity = (original.st_dev, original.st_ino)
            os.rename(
                ACTIVE_DIRECTORY_LOCK_NAME,
                quarantine_name,
                src_dir_fd=source_dir_fd,
                dst_dir_fd=source_dir_fd,
            )
            replacement_descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=source_dir_fd,
            )
            try:
                real_write(replacement_descriptor, replacement_payload)
                os.fsync(replacement_descriptor)
                replacement = os.fstat(replacement_descriptor)
                replacement_identity = (replacement.st_dev, replacement.st_ino)
            finally:
                os.close(replacement_descriptor)
            injected = True
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(directory_lease_module.os, "write", fail_marker_write)
    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        replace_before_cleanup_rename,
    )

    with pytest.raises(OSError) as raised:
        ActiveDirectoryLease.attach_existing(directory)

    assert raised.value is original_error
    assert injected
    assert original_marker_identity is not None
    assert replacement_identity is not None
    original_now = quarantine.lstat()
    assert (original_now.st_dev, original_now.st_ino) == original_marker_identity
    replacement_now = marker.lstat()
    assert (replacement_now.st_dev, replacement_now.st_ino) == replacement_identity
    assert marker.read_bytes() == replacement_payload

    probe = os.open(quarantine, os.O_RDWR | os.O_NOFOLLOW)
    try:
        directory_lease_module.fcntl.flock(
            probe,
            directory_lease_module.fcntl.LOCK_EX | directory_lease_module.fcntl.LOCK_NB,
        )
        directory_lease_module.fcntl.flock(
            probe,
            directory_lease_module.fcntl.LOCK_UN,
        )
    finally:
        os.close(probe)


def test_attach_existing_at_failure_cleanup_marker_name_aba_preserves_caller_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "failed-handle-attach-marker-name-aba"
    directory.mkdir()
    directory_descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    directory_open = os.fstat(directory_descriptor)
    directory_identity = (directory_open.st_dev, directory_open.st_ino)
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    quarantine_name = f"{ACTIVE_DIRECTORY_LOCK_NAME}.original-by-test"
    quarantine = directory / quarantine_name
    replacement_payload = b"foreign replacement marker survives failed handle attach\n"
    original_error = OSError("simulated original handle marker write failure")
    real_write = directory_lease_module.os.write
    real_rename_no_replace = directory_lease_module.rename_no_replace
    injected = False
    original_marker_identity: tuple[int, int] | None = None
    replacement_identity: tuple[int, int] | None = None

    def fail_marker_write(_descriptor: int, _payload: object) -> int:
        raise original_error

    def replace_before_cleanup_rename(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected, original_marker_identity, replacement_identity
        if (
            not injected
            and source == ACTIVE_DIRECTORY_LOCK_NAME
            and source_dir_fd == directory_descriptor
            and destination_dir_fd == directory_descriptor
        ):
            original = os.stat(
                ACTIVE_DIRECTORY_LOCK_NAME,
                dir_fd=directory_descriptor,
                follow_symlinks=False,
            )
            original_marker_identity = (original.st_dev, original.st_ino)
            os.rename(
                ACTIVE_DIRECTORY_LOCK_NAME,
                quarantine_name,
                src_dir_fd=directory_descriptor,
                dst_dir_fd=directory_descriptor,
            )
            replacement_descriptor = os.open(
                ACTIVE_DIRECTORY_LOCK_NAME,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory_descriptor,
            )
            try:
                real_write(replacement_descriptor, replacement_payload)
                os.fsync(replacement_descriptor)
                replacement = os.fstat(replacement_descriptor)
                replacement_identity = (replacement.st_dev, replacement.st_ino)
            finally:
                os.close(replacement_descriptor)
            injected = True
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    monkeypatch.setattr(directory_lease_module.os, "write", fail_marker_write)
    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        replace_before_cleanup_rename,
    )

    try:
        with pytest.raises(OSError) as raised:
            ActiveDirectoryLease.attach_existing_at(
                directory,
                directory_descriptor=directory_descriptor,
                expected_identity=directory_identity,
            )

        assert raised.value is original_error
        assert injected
        assert original_marker_identity is not None
        assert replacement_identity is not None
        original_now = quarantine.lstat()
        assert (original_now.st_dev, original_now.st_ino) == original_marker_identity
        replacement_now = marker.lstat()
        assert (replacement_now.st_dev, replacement_now.st_ino) == replacement_identity
        assert marker.read_bytes() == replacement_payload
        caller_now = os.fstat(directory_descriptor)
        assert (caller_now.st_dev, caller_now.st_ino) == directory_identity

        probe = os.open(
            quarantine_name,
            os.O_RDWR | os.O_NOFOLLOW,
            dir_fd=directory_descriptor,
        )
        try:
            directory_lease_module.fcntl.flock(
                probe,
                directory_lease_module.fcntl.LOCK_EX | directory_lease_module.fcntl.LOCK_NB,
            )
            directory_lease_module.fcntl.flock(
                probe,
                directory_lease_module.fcntl.LOCK_UN,
            )
        finally:
            os.close(probe)
    finally:
        os.close(directory_descriptor)


@pytest.mark.parametrize("cleanup_interruption", [False, True])
def test_attach_failure_cleanup_visible_rename_preserves_original_error_and_unlocks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    cleanup_interruption: bool,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / f"failed-attach-cleanup-{cleanup_interruption}"
    directory.mkdir()
    original_error = OSError("authoritative marker write failure")
    cleanup_error: BaseException
    if cleanup_interruption:
        cleanup_error = KeyboardInterrupt("secondary cleanup cancellation")
    else:
        cleanup_error = OSError("secondary error after visible tombstone rename")
    real_rename_no_replace = directory_lease_module.rename_no_replace

    def fail_marker_write(_descriptor: int, _payload: object) -> int:
        raise original_error

    def rename_then_fail(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        raise cleanup_error

    monkeypatch.setattr(directory_lease_module.os, "write", fail_marker_write)
    monkeypatch.setattr(directory_lease_module, "rename_no_replace", rename_then_fail)

    with pytest.raises(OSError) as raised:
        ActiveDirectoryLease.attach_existing(directory)

    assert raised.value is original_error
    assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    tombstones = list(
        directory.glob(
            f"{ACTIVE_DIRECTORY_LOCK_NAME}.*{directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX}"
        )
    )
    assert len(tombstones) == 1
    probe = os.open(tombstones[0], os.O_RDWR | os.O_NOFOLLOW)
    try:
        directory_lease_module.fcntl.flock(
            probe,
            directory_lease_module.fcntl.LOCK_EX | directory_lease_module.fcntl.LOCK_NB,
        )
        directory_lease_module.fcntl.flock(
            probe,
            directory_lease_module.fcntl.LOCK_UN,
        )
    finally:
        os.close(probe)


def test_attach_prelock_failure_leaves_inactive_canonical_marker_claimable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "failed-before-marker-lock"
    directory.mkdir()
    lock_error = OSError("simulated marker lock failure")

    def fail_lock(_descriptor: int, _operation: int) -> None:
        raise lock_error

    with monkeypatch.context() as patcher:
        patcher.setattr(directory_lease_module.fcntl, "flock", fail_lock)
        with pytest.raises(OSError) as raised:
            ActiveDirectoryLease.attach_existing(directory)

    assert raised.value is lock_error
    assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_attach_prelock_cleanup_cancellation_preserves_original_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "prelock-cleanup-cancellation"
    directory.mkdir()
    lock_error = OSError("authoritative marker lock failure")
    cleanup_interruption = KeyboardInterrupt("secondary marker close cancellation")
    real_close = directory_lease_module.os.close
    interrupted = False

    def fail_lock(_descriptor: int, _operation: int) -> None:
        raise lock_error

    def close_then_interrupt_marker(descriptor: int) -> None:
        nonlocal interrupted
        opened = os.fstat(descriptor)
        real_close(descriptor)
        if not interrupted and stat.S_ISREG(opened.st_mode):
            interrupted = True
            raise cleanup_interruption

    with monkeypatch.context() as patcher:
        patcher.setattr(directory_lease_module.fcntl, "flock", fail_lock)
        patcher.setattr(directory_lease_module.os, "close", close_then_interrupt_marker)
        with pytest.raises(OSError) as raised:
            ActiveDirectoryLease.attach_existing(directory)

    assert raised.value is lock_error
    assert interrupted
    assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_attach_prelock_cleanup_never_recloses_reused_marker_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "prelock-reused-marker-fd"
    directory.mkdir()
    foreign = tmp_path / "foreign-descriptor.txt"
    foreign.write_text("keep open", encoding="utf-8")
    lock_error = OSError("authoritative marker lock failure")
    close_interruption = KeyboardInterrupt("secondary directory close cancellation")
    real_close = directory_lease_module.os.close
    marker_descriptor: int | None = None
    reused_descriptor: int | None = None
    interrupted = False

    def fail_lock(descriptor: int, _operation: int) -> None:
        nonlocal marker_descriptor
        marker_descriptor = descriptor
        raise lock_error

    def close_with_reuse(descriptor: int) -> None:
        nonlocal interrupted, reused_descriptor
        opened = os.fstat(descriptor)
        real_close(descriptor)
        if descriptor == marker_descriptor and reused_descriptor is None:
            reused_descriptor = os.open(foreign, os.O_RDONLY | os.O_NOFOLLOW)
            assert reused_descriptor == descriptor
        elif not interrupted and stat.S_ISDIR(opened.st_mode):
            interrupted = True
            raise close_interruption

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(directory_lease_module.fcntl, "flock", fail_lock)
            patcher.setattr(directory_lease_module.os, "close", close_with_reuse)
            with pytest.raises(OSError) as raised:
                ActiveDirectoryLease.attach_existing(directory)

        assert raised.value is lock_error
        assert interrupted
        assert reused_descriptor is not None
        assert os.fstat(reused_descriptor)
        assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
        claim = ActiveDirectoryLease.try_claim_existing(directory)
        assert claim is not None
        claim.release(remove_marker=False)
    finally:
        if reused_descriptor is not None:
            os.close(reused_descriptor)


def test_attach_owned_directory_close_cancellation_releases_unreturned_marker_lease(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "interrupted-owned-directory-close"
    directory.mkdir()
    real_close = directory_lease_module.os.close
    interruption = KeyboardInterrupt("simulated owned directory close cancellation")
    interrupted = False

    def close_then_interrupt_directory(descriptor: int) -> None:
        nonlocal interrupted
        opened = os.fstat(descriptor)
        real_close(descriptor)
        if not interrupted and stat.S_ISDIR(opened.st_mode):
            interrupted = True
            raise interruption

    monkeypatch.setattr(
        directory_lease_module.os,
        "close",
        close_then_interrupt_directory,
    )

    with pytest.raises(KeyboardInterrupt) as raised:
        ActiveDirectoryLease.attach_existing(directory)

    assert raised.value is interruption
    assert interrupted
    assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_concurrent_release_serializes_raw_descriptor_ownership(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "concurrent-release"
    lease = ActiveDirectoryLease.create(directory)
    first_entered = threading.Event()
    second_entered = threading.Event()
    allow_detach = threading.Event()
    count_guard = threading.Lock()
    detach_calls = 0
    errors: list[BaseException] = []

    def blocking_detach(
        _self: ActiveDirectoryLease,
        *,
        marker_directory: Path | None = None,
    ) -> bool:
        del marker_directory
        nonlocal detach_calls
        with count_guard:
            detach_calls += 1
            if detach_calls == 1:
                first_entered.set()
            else:
                second_entered.set()
        assert allow_detach.wait(timeout=2)
        return True

    def release_worker() -> None:
        try:
            lease.release(marker_directory=directory)
        except BaseException as exc:
            errors.append(exc)

    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker", blocking_detach)
    first = threading.Thread(target=release_worker)
    second = threading.Thread(target=release_worker)
    first.start()
    assert first_entered.wait(timeout=2)
    second.start()
    try:
        assert not second_entered.wait(timeout=0.2)
    finally:
        allow_detach.set()
        first.join(timeout=2)
        second.join(timeout=2)

    assert not first.is_alive()
    assert not second.is_alive()
    assert errors == []
    assert detach_calls == 1
    assert not lease.active
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_attach_existing_interrupt_releases_marker_and_preserves_payload(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_text("keep", encoding="utf-8")

    def interrupt_marker_write(_descriptor: int, _payload: object) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(directory_lease_module.os, "write", interrupt_marker_write)

    with pytest.raises(KeyboardInterrupt):
        ActiveDirectoryLease.attach_existing(directory)

    assert payload.read_text(encoding="utf-8") == "keep"
    assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_attach_existing_never_overwrites_preexisting_symlink_marker(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    directory.mkdir()
    outside = tmp_path / "outside.lock"
    outside.write_text("sentinel", encoding="utf-8")
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    try:
        marker.symlink_to(outside)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(OSError):
        ActiveDirectoryLease.attach_existing(directory)

    assert marker.is_symlink()
    assert outside.read_text(encoding="utf-8") == "sentinel"


def test_attach_existing_never_overwrites_preexisting_nonregular_marker(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    directory.mkdir()
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    marker.mkdir()

    with pytest.raises(OSError):
        ActiveDirectoryLease.attach_existing(directory)

    assert marker.is_dir()


def test_attach_existing_root_swap_fails_closed_and_preserves_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "existing"
    moved = tmp_path / "claimed-original"
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_text("keep", encoding="utf-8")
    real_fsync = directory_lease_module.os.fsync
    calls = 0

    def swap_before_directory_fsync(descriptor: int) -> None:
        nonlocal calls
        calls += 1
        if calls == 2:
            directory.rename(moved)
            directory.mkdir()
            (directory / "sentinel.txt").write_text(
                "replacement",
                encoding="utf-8",
            )
        real_fsync(descriptor)

    monkeypatch.setattr(
        directory_lease_module.os,
        "fsync",
        swap_before_directory_fsync,
    )

    with pytest.raises(OSError, match="lease target changed"):
        ActiveDirectoryLease.attach_existing(directory)

    assert (directory / "sentinel.txt").read_text(encoding="utf-8") == "replacement"
    assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert (moved / "payload.txt").read_text(encoding="utf-8") == "keep"
    assert not (moved / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_active_directory_lease_is_claimable_only_after_release(tmp_path: Path) -> None:
    directory = tmp_path / "leased"
    lease = ActiveDirectoryLease.create(directory)
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME

    assert marker.is_file()
    assert ActiveDirectoryLease.try_claim_existing(directory) is None

    # Emulate a crashed process: its descriptor is gone but its marker remains.
    lease.release(remove_marker=False)
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    try:
        assert claim.active
    finally:
        claim.release(remove_marker=False)


def test_subprocess_lease_blocks_cleanup_until_process_releases_lock(
    tmp_path: Path,
) -> None:
    if directory_lease_module.fcntl is None:
        pytest.skip("POSIX advisory file locking is unavailable")

    directory = tmp_path / "leased-by-subprocess"
    script = """
import sys
from pathlib import Path

from nova_layer.adapters.persistence.directory_lease import ActiveDirectoryLease

lease = ActiveDirectoryLease.create(Path(sys.argv[1]))
print("READY", flush=True)
try:
    sys.stdin.readline()
finally:
    lease.release(remove_marker=False)
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(directory)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    assert process.stdin is not None
    assert process.stdout is not None
    assert process.stderr is not None
    try:
        readable, _, _ = select.select([process.stdout], [], [], 5.0)
        assert readable, "Timed out waiting for the lease subprocess READY handshake."
        ready = process.stdout.readline().strip()
        if ready != "READY":
            process.wait(timeout=5)
            stderr = process.stderr.read().strip()
            raise AssertionError(
                f"Lease subprocess exited before READY: {ready!r}; stderr={stderr!r}"
            )

        assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
        assert not remove_inactive_leased_directory(
            directory,
            minimum_age_seconds=0,
        )
        assert directory.is_dir()

        process.stdin.write("release\n")
        process.stdin.flush()
        process.stdin.close()
        assert process.wait(timeout=5) == 0

        assert remove_inactive_leased_directory(
            directory,
            minimum_age_seconds=0,
        )
        assert not directory.exists()
    finally:
        if process.poll() is None:
            try:
                if not process.stdin.closed:
                    process.stdin.write("release\n")
                    process.stdin.flush()
                    process.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:
                    process.terminate()
                except ProcessLookupError:
                    pass
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if not process.stdin.closed:
            process.stdin.close()
        process.stdout.close()
        process.stderr.close()


def test_directory_lease_rejects_symlinked_marker(tmp_path: Path) -> None:
    directory = tmp_path / "candidate"
    directory.mkdir()
    outside = tmp_path / "outside.lock"
    outside.write_text("sentinel", encoding="utf-8")
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    try:
        marker.symlink_to(outside)
    except OSError:
        return

    assert ActiveDirectoryLease.try_claim_existing(directory) is None
    assert outside.read_text(encoding="utf-8") == "sentinel"


def test_inactive_directory_removal_rejects_child_symlink(tmp_path: Path) -> None:
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    outside = tmp_path / "outside.txt"
    outside.write_text("sentinel", encoding="utf-8")
    try:
        (directory / "linked").symlink_to(outside)
    except OSError:
        lease.release()
        return
    lease.release(remove_marker=False)

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert directory.is_dir()
    assert outside.read_text(encoding="utf-8") == "sentinel"


def test_lease_never_removes_replacement_directory(tmp_path: Path) -> None:
    directory = tmp_path / "candidate"
    moved = tmp_path / "moved"
    lease = ActiveDirectoryLease.create(directory)
    directory.rename(moved)
    directory.mkdir()
    sentinel = directory / "sentinel.txt"
    sentinel.write_text("replacement", encoding="utf-8")

    assert not lease.remove_directory(directory)
    assert sentinel.read_text(encoding="utf-8") == "replacement"
    assert moved.is_dir()


def test_lease_leaf_swap_after_identity_check_preserves_both_inodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    preserved_original = tmp_path / "preserved-original.txt"
    lease = ActiveDirectoryLease.create(directory)
    root_before = directory.lstat()
    root_identity = (root_before.st_dev, root_before.st_ino)
    leaf = directory / "payload.txt"
    leaf.write_bytes(b"original payload\n")
    original = leaf.lstat()
    original_identity = (original.st_dev, original.st_ino)
    replacement_payload = b"foreign replacement payload\n"
    replacement_identity: tuple[int, int] | None = None
    preserved_parent_descriptor = os.open(
        tmp_path,
        directory_lease_module._directory_open_flags(),
    )
    real_stat = directory_lease_module.os.stat
    swapped = False

    def swap_after_leaf_identity_check(
        path: str | bytes | int,
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        nonlocal replacement_identity, swapped
        observed = real_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )
        if path == leaf.name and dir_fd is not None and not swapped:
            swapped = True
            os.rename(
                leaf.name,
                preserved_original.name,
                src_dir_fd=dir_fd,
                dst_dir_fd=preserved_parent_descriptor,
            )
            replacement_descriptor = os.open(
                leaf.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=dir_fd,
            )
            try:
                os.write(replacement_descriptor, replacement_payload)
                replacement = os.fstat(replacement_descriptor)
                replacement_identity = (replacement.st_dev, replacement.st_ino)
            finally:
                os.close(replacement_descriptor)
        return observed

    monkeypatch.setattr(directory_lease_module.os, "stat", swap_after_leaf_identity_check)

    try:
        removed = lease.remove_directory(directory)
    finally:
        os.close(preserved_parent_descriptor)

    assert not removed
    assert swapped
    preserved = preserved_original.lstat()
    assert (preserved.st_dev, preserved.st_ino) == original_identity
    assert preserved_original.read_bytes() == b"original payload\n"
    assert replacement_identity is not None
    replacement = leaf.lstat()
    assert (replacement.st_dev, replacement.st_ino) == replacement_identity
    assert leaf.read_bytes() == replacement_payload
    assert not lease.active
    restored_root = directory.lstat()
    assert (restored_root.st_dev, restored_root.st_ino) == root_identity
    conflict = directory / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME
    conflict_before = conflict.lstat()
    conflict_identity = (conflict_before.st_dev, conflict_before.st_ino)

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    retried_root = directory.lstat()
    assert (retried_root.st_dev, retried_root.st_ino) == root_identity
    conflict_after = conflict.lstat()
    assert (conflict_after.st_dev, conflict_after.st_ino) == conflict_identity
    preserved_after = preserved_original.lstat()
    assert (preserved_after.st_dev, preserved_after.st_ino) == original_identity
    assert preserved_original.read_bytes() == b"original payload\n"
    replacement_after = leaf.lstat()
    assert (replacement_after.st_dev, replacement_after.st_ino) == replacement_identity
    assert leaf.read_bytes() == replacement_payload


def test_lease_leaf_quarantine_never_deletes_a_captured_foreign_inode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    preserved_original = tmp_path / "preserved-original.txt"
    lease = ActiveDirectoryLease.create(directory)
    leaf = directory / "payload.txt"
    leaf.write_bytes(b"original payload\n")
    original = leaf.lstat()
    original_identity = (original.st_dev, original.st_ino)
    replacement_payload = b"foreign replacement payload\n"
    replacement_identity: tuple[int, int] | None = None
    preserved_parent_descriptor = os.open(
        tmp_path,
        directory_lease_module._directory_open_flags(),
    )
    real_rename_no_replace = directory_lease_module.rename_no_replace
    real_unlink = directory_lease_module.os.unlink
    real_rmdir = directory_lease_module.os.rmdir
    destructive_calls: list[tuple[str, str | bytes]] = []
    injected = False

    def replace_immediately_before_leaf_quarantine(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected, replacement_identity
        if (
            not injected
            and source == leaf.name
            and source_dir_fd is not None
            and source_dir_fd == destination_dir_fd
        ):
            os.rename(
                leaf.name,
                preserved_original.name,
                src_dir_fd=source_dir_fd,
                dst_dir_fd=preserved_parent_descriptor,
            )
            replacement_descriptor = os.open(
                leaf.name,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=source_dir_fd,
            )
            try:
                os.write(replacement_descriptor, replacement_payload)
                replacement = os.fstat(replacement_descriptor)
                replacement_identity = (replacement.st_dev, replacement.st_ino)
            finally:
                os.close(replacement_descriptor)
            injected = True
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_unlink(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        destructive_calls.append(("unlink", path))
        real_unlink(path, dir_fd=dir_fd)

    def record_rmdir(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        destructive_calls.append(("rmdir", path))
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        replace_immediately_before_leaf_quarantine,
    )
    monkeypatch.setattr(directory_lease_module.os, "unlink", record_unlink)
    monkeypatch.setattr(directory_lease_module.os, "rmdir", record_rmdir)

    try:
        removed = lease.remove_directory(directory)
    finally:
        os.close(preserved_parent_descriptor)

    assert not removed
    assert injected
    assert destructive_calls == []
    preserved = preserved_original.lstat()
    assert (preserved.st_dev, preserved.st_ino) == original_identity
    assert preserved_original.read_bytes() == b"original payload\n"
    assert replacement_identity is not None
    replacement = leaf.lstat()
    assert (replacement.st_dev, replacement.st_ino) == replacement_identity
    assert leaf.read_bytes() == replacement_payload


@pytest.mark.parametrize(
    "replacement_payload",
    [None, b"foreign child payload\n"],
    ids=["empty", "nonempty"],
)
def test_lease_child_quarantine_never_recurses_into_a_captured_foreign_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    replacement_payload: bytes | None,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    preserved_original = tmp_path / "preserved-original-child"
    lease = ActiveDirectoryLease.create(directory)
    child = directory / "child"
    child.mkdir()
    (child / "original.txt").write_bytes(b"original child payload\n")
    root_before = directory.lstat()
    root_identity = (root_before.st_dev, root_before.st_ino)
    child_before = child.lstat()
    child_identity = (child_before.st_dev, child_before.st_ino)
    preserved_parent_descriptor = os.open(
        tmp_path,
        directory_lease_module._directory_open_flags(),
    )
    replacement_identity: tuple[int, int] | None = None
    real_rename_no_replace = directory_lease_module.rename_no_replace
    real_remove_contents = directory_lease_module._remove_open_directory_contents
    real_rmdir = directory_lease_module.os.rmdir
    traversed_identities: list[tuple[int, int]] = []
    rmdir_calls: list[str | bytes] = []
    injected = False

    def replace_immediately_before_child_quarantine(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal injected, replacement_identity
        if (
            not injected
            and source == child.name
            and source_dir_fd is not None
            and source_dir_fd == destination_dir_fd
        ):
            os.rename(
                child.name,
                preserved_original.name,
                src_dir_fd=source_dir_fd,
                dst_dir_fd=preserved_parent_descriptor,
            )
            os.mkdir(child.name, 0o700, dir_fd=source_dir_fd)
            replacement = os.stat(
                child.name,
                dir_fd=source_dir_fd,
                follow_symlinks=False,
            )
            replacement_identity = (replacement.st_dev, replacement.st_ino)
            if replacement_payload is not None:
                replacement_descriptor = os.open(
                    child.name,
                    directory_lease_module._directory_open_flags(),
                    dir_fd=source_dir_fd,
                )
                try:
                    payload_descriptor = os.open(
                        "foreign.txt",
                        os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                        0o600,
                        dir_fd=replacement_descriptor,
                    )
                    try:
                        os.write(payload_descriptor, replacement_payload)
                    finally:
                        os.close(payload_descriptor)
                finally:
                    os.close(replacement_descriptor)
            injected = True
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )

    def record_traversal(
        directory_descriptor: int,
        *,
        deferred_leaf: tuple[str, tuple[int, int]] | None = None,
        empty_only: bool = False,
    ) -> bool:
        opened = os.fstat(directory_descriptor)
        traversed_identities.append((opened.st_dev, opened.st_ino))
        return real_remove_contents(
            directory_descriptor,
            deferred_leaf=deferred_leaf,
            empty_only=empty_only,
        )

    def record_rmdir(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        rmdir_calls.append(path)
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        replace_immediately_before_child_quarantine,
    )
    monkeypatch.setattr(
        directory_lease_module,
        "_remove_open_directory_contents",
        record_traversal,
    )
    monkeypatch.setattr(directory_lease_module.os, "rmdir", record_rmdir)

    try:
        removed = lease.remove_directory(directory)
    finally:
        os.close(preserved_parent_descriptor)

    assert not removed
    assert injected
    assert traversed_identities == [root_identity]
    assert rmdir_calls == []
    preserved = preserved_original.lstat()
    assert (preserved.st_dev, preserved.st_ino) == child_identity
    assert (preserved_original / "original.txt").read_bytes() == (b"original child payload\n")
    assert replacement_identity is not None
    replacement = child.lstat()
    assert (replacement.st_dev, replacement.st_ino) == replacement_identity
    foreign_payload = child / "foreign.txt"
    if replacement_payload is None:
        assert not foreign_payload.exists()
    else:
        assert foreign_payload.read_bytes() == replacement_payload
    assert not lease.active
    restored_root = directory.lstat()
    assert (restored_root.st_dev, restored_root.st_ino) == root_identity
    conflict = directory / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME
    conflict_before = conflict.lstat()
    conflict_identity = (conflict_before.st_dev, conflict_before.st_ino)

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert traversed_identities == [root_identity]
    assert rmdir_calls == []
    retried_root = directory.lstat()
    assert (retried_root.st_dev, retried_root.st_ino) == root_identity
    conflict_after = conflict.lstat()
    assert (conflict_after.st_dev, conflict_after.st_ino) == conflict_identity
    preserved_after = preserved_original.lstat()
    assert (preserved_after.st_dev, preserved_after.st_ino) == child_identity
    assert (preserved_original / "original.txt").read_bytes() == (b"original child payload\n")
    replacement_after = child.lstat()
    assert (replacement_after.st_dev, replacement_after.st_ino) == (replacement_identity)
    if replacement_payload is None:
        assert not foreign_payload.exists()
    else:
        assert foreign_payload.read_bytes() == replacement_payload


def test_inactive_root_swap_after_final_identity_check_preserves_both_inodes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    preserved_original = tmp_path / "preserved-original"
    lease = ActiveDirectoryLease.create(directory)
    original = directory.lstat()
    original_identity = (original.st_dev, original.st_ino)
    lease.release(remove_marker=False)
    replacement_identity: tuple[int, int] | None = None
    real_stat = directory_lease_module.os.stat
    root_checks = 0

    def swap_after_final_root_identity_check(
        path: str | bytes | int,
        *,
        dir_fd: int | None = None,
        follow_symlinks: bool = True,
    ) -> os.stat_result:
        nonlocal replacement_identity, root_checks
        observed = real_stat(
            path,
            dir_fd=dir_fd,
            follow_symlinks=follow_symlinks,
        )
        if path == directory.name and dir_fd is not None:
            root_checks += 1
            if root_checks == 2:
                directory.rename(preserved_original)
                directory.mkdir()
                replacement = directory.lstat()
                replacement_identity = (replacement.st_dev, replacement.st_ino)
        return observed

    monkeypatch.setattr(
        directory_lease_module.os,
        "stat",
        swap_after_final_root_identity_check,
    )

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert root_checks >= 2
    preserved = preserved_original.lstat()
    assert (preserved.st_dev, preserved.st_ino) == original_identity
    assert replacement_identity is not None
    replacement = directory.lstat()
    assert (replacement.st_dev, replacement.st_ino) == replacement_identity


def test_inactive_root_classifies_error_after_visible_quarantine_rename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    lease.release(remove_marker=False)
    real_rename_no_replace = directory_lease_module.rename_no_replace
    root_quarantine: Path | None = None

    def rename_root_then_report_error(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal root_quarantine
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if source == directory.name and source_dir_fd is not None:
            root_quarantine = directory.parent / os.fsdecode(destination)
            raise OSError("simulated error after visible root rename")

    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        rename_root_then_report_error,
    )

    assert remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert root_quarantine is not None
    assert not directory.exists()
    assert not root_quarantine.exists()


def test_inactive_root_visible_rename_cancellation_preserves_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    original = directory.lstat()
    original_identity = (original.st_dev, original.st_ino)
    lease.release(remove_marker=False)
    replacement_payload = "foreign replacement\n"
    replacement_identity: tuple[int, int] | None = None
    root_quarantine: Path | None = None
    real_rename_no_replace = directory_lease_module.rename_no_replace
    interruption = KeyboardInterrupt("simulated cancellation after visible root rename")

    def rename_root_then_install_replacement_and_interrupt(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        nonlocal replacement_identity, root_quarantine
        real_rename_no_replace(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if source == directory.name and source_dir_fd is not None:
            root_quarantine = directory.parent / os.fsdecode(destination)
            directory.mkdir()
            (directory / "sentinel.txt").write_text(
                replacement_payload,
                encoding="utf-8",
            )
            replacement = directory.lstat()
            replacement_identity = (replacement.st_dev, replacement.st_ino)
            raise interruption

    monkeypatch.setattr(
        directory_lease_module,
        "rename_no_replace",
        rename_root_then_install_replacement_and_interrupt,
    )

    with pytest.raises(KeyboardInterrupt) as raised:
        remove_inactive_leased_directory(directory, minimum_age_seconds=0)

    assert raised.value is interruption
    assert root_quarantine is not None
    assert replacement_identity is not None
    replacement = directory.lstat()
    assert (replacement.st_dev, replacement.st_ino) == replacement_identity
    assert (directory / "sentinel.txt").read_text(encoding="utf-8") == replacement_payload
    quarantined = root_quarantine.lstat()
    assert (quarantined.st_dev, quarantined.st_ino) == original_identity


def test_marker_unlink_error_after_visible_restores_claimable_root_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    root_before = directory.lstat()
    root_identity = (root_before.st_dev, root_before.st_ino)
    marker_before = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    real_unlink = directory_lease_module.os.unlink
    injected = False

    def unlink_marker_then_report_error(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        current = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        current_identity = (current.st_dev, current.st_ino)
        real_unlink(path, dir_fd=dir_fd)
        if not injected and current_identity == marker_identity:
            injected = True
            raise OSError("simulated marker unlink error after visibility")

    monkeypatch.setattr(
        directory_lease_module.os,
        "unlink",
        unlink_marker_then_report_error,
    )

    assert not lease.remove_directory(directory)
    assert injected
    restored = directory.lstat()
    assert (restored.st_dev, restored.st_ino) == root_identity
    marker_after = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    assert (marker_after.st_dev, marker_after.st_ino) != marker_identity
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)

    assert remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert not directory.exists()


def test_root_rmdir_previsible_failure_restores_claimable_marker_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    root_before = directory.lstat()
    root_identity = (root_before.st_dev, root_before.st_ino)
    marker_before = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    real_rmdir = directory_lease_module.os.rmdir
    injected = False

    def fail_before_root_rmdir(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal injected
        if not injected and dir_fd is not None:
            injected = True
            raise PermissionError("simulated root rmdir pre-visible failure")
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(directory_lease_module.os, "rmdir", fail_before_root_rmdir)

    assert not lease.remove_directory(directory)
    assert injected
    restored = directory.lstat()
    assert (restored.st_dev, restored.st_ino) == root_identity
    marker_after = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    assert (marker_after.st_dev, marker_after.st_ino) != marker_identity
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)

    assert remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert not directory.exists()


def test_empty_removal_tombstone_attach_never_removes_path_replacement(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / f"candidate.{'a' * 32}{directory_lease_module.REMOVAL_TOMBSTONE_SUFFIX}"
    moved_original = tmp_path / "moved-original-tombstone"
    directory.mkdir()
    original = directory.lstat()
    original_identity = (original.st_dev, original.st_ino)
    replacement_payload = "preserve pathname replacement\n"
    replacement_identity: tuple[int, int] | None = None
    real_path_matches_identity = directory_lease_module._path_matches_identity
    swapped = False

    def swap_after_pinned_marker_attach(
        path: Path,
        identity: tuple[int, int],
        *,
        expect_directory: bool,
    ) -> bool:
        nonlocal replacement_identity, swapped
        if path == directory and not swapped:
            assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
            directory.rename(moved_original)
            directory.mkdir()
            (directory / "sentinel.txt").write_text(
                replacement_payload,
                encoding="utf-8",
            )
            replacement = directory.lstat()
            replacement_identity = (replacement.st_dev, replacement.st_ino)
            swapped = True
        return real_path_matches_identity(
            path,
            identity,
            expect_directory=expect_directory,
        )

    monkeypatch.setattr(
        directory_lease_module,
        "_path_matches_identity",
        swap_after_pinned_marker_attach,
    )

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert swapped
    moved = moved_original.lstat()
    assert (moved.st_dev, moved.st_ino) == original_identity
    assert (moved_original / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    moved_claim = ActiveDirectoryLease.try_claim_existing(moved_original)
    assert moved_claim is not None
    moved_claim.release(remove_marker=False)
    assert replacement_identity is not None
    replacement = directory.lstat()
    assert (replacement.st_dev, replacement.st_ino) == replacement_identity
    assert (directory / "sentinel.txt").read_text(encoding="utf-8") == (replacement_payload)
    assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()


@pytest.mark.parametrize(
    "post_attach_error",
    [
        OSError("simulated post-attach scandir failure"),
        KeyboardInterrupt("simulated post-attach scandir cancellation"),
    ],
    ids=["oserror", "baseexception"],
)
def test_empty_removal_tombstone_post_attach_scandir_releases_marker_lock(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    post_attach_error: OSError | KeyboardInterrupt,
) -> None:
    _require_attach_support()
    directory = tmp_path / "empty-removal-tombstone"
    directory.mkdir()
    real_scandir = directory_lease_module.os.scandir
    scandir_calls = 0

    def fail_post_attach_scandir(
        path: str | bytes | int | os.PathLike[str],
    ) -> os.ScandirIterator[str]:
        nonlocal scandir_calls
        scandir_calls += 1
        if scandir_calls == 2:
            assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
            raise post_attach_error
        return real_scandir(path)

    monkeypatch.setattr(
        directory_lease_module.os,
        "scandir",
        fail_post_attach_scandir,
    )

    if isinstance(post_attach_error, OSError):
        assert directory_lease_module._attach_empty_removal_tombstone(directory) is None
    else:
        with pytest.raises(KeyboardInterrupt) as raised:
            directory_lease_module._attach_empty_removal_tombstone(directory)
        assert raised.value is post_attach_error

    assert scandir_calls == 2
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_regular_leaf_descriptor_remains_open_through_unlink(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    leaf = directory / "payload.txt"
    payload = b"regular leaf payload\n"
    leaf.write_bytes(payload)
    leaf_before = leaf.lstat()
    leaf_identity = (leaf_before.st_dev, leaf_before.st_ino)
    real_open = directory_lease_module.os.open
    real_unlink = directory_lease_module.os.unlink
    leaf_descriptor: int | None = None
    observed_open_at_unlink = False

    def record_leaf_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal leaf_descriptor
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == leaf.name and dir_fd is not None:
            opened = os.fstat(descriptor)
            if (opened.st_dev, opened.st_ino) == leaf_identity:
                leaf_descriptor = descriptor
        return descriptor

    def verify_leaf_open_at_unlink(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal observed_open_at_unlink
        current = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        if (current.st_dev, current.st_ino) == leaf_identity:
            assert leaf_descriptor is not None
            opened = os.fstat(leaf_descriptor)
            assert (opened.st_dev, opened.st_ino) == leaf_identity
            assert os.pread(leaf_descriptor, len(payload), 0) == payload
            observed_open_at_unlink = True
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(directory_lease_module.os, "open", record_leaf_open)
    monkeypatch.setattr(
        directory_lease_module.os,
        "unlink",
        verify_leaf_open_at_unlink,
    )

    assert lease.remove_directory(directory)
    assert observed_open_at_unlink
    assert leaf_descriptor is not None
    with pytest.raises(OSError):
        os.fstat(leaf_descriptor)


def test_foreign_entry_after_marker_unlink_leaves_noncollectable_conflict_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    root_before = directory.lstat()
    root_identity = (root_before.st_dev, root_before.st_ino)
    marker_before = (directory / ACTIVE_DIRECTORY_LOCK_NAME).lstat()
    marker_identity = (marker_before.st_dev, marker_before.st_ino)
    foreign_payload = b"foreign entry after marker unlink\n"
    foreign_identity: tuple[int, int] | None = None
    real_unlink = directory_lease_module.os.unlink
    injected = False

    def insert_foreign_after_marker_unlink(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal foreign_identity, injected
        current = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        current_identity = (current.st_dev, current.st_ino)
        real_unlink(path, dir_fd=dir_fd)
        if not injected and current_identity == marker_identity:
            assert dir_fd is not None
            foreign_descriptor = os.open(
                "foreign.txt",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=dir_fd,
            )
            try:
                os.write(foreign_descriptor, foreign_payload)
                foreign = os.fstat(foreign_descriptor)
                foreign_identity = (foreign.st_dev, foreign.st_ino)
            finally:
                os.close(foreign_descriptor)
            injected = True

    monkeypatch.setattr(
        directory_lease_module.os,
        "unlink",
        insert_foreign_after_marker_unlink,
    )

    assert not lease.remove_directory(directory)
    assert injected
    assert not lease.active
    assert not directory.exists()
    retired_roots = list(
        tmp_path.glob(f"{directory.name}.*{directory_lease_module.REMOVAL_TOMBSTONE_SUFFIX}")
    )
    assert len(retired_roots) == 1
    retired_root = retired_roots[0]
    retired = retired_root.lstat()
    assert (retired.st_dev, retired.st_ino) == root_identity
    conflict = retired_root / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME
    conflict_before = conflict.lstat()
    conflict_identity = (conflict_before.st_dev, conflict_before.st_ino)
    assert foreign_identity is not None
    foreign = retired_root / "foreign.txt"
    foreign_before = foreign.lstat()
    assert (foreign_before.st_dev, foreign_before.st_ino) == foreign_identity
    assert foreign.read_bytes() == foreign_payload

    assert not remove_inactive_leased_directory(retired_root, minimum_age_seconds=0)
    retired_after = retired_root.lstat()
    assert (retired_after.st_dev, retired_after.st_ino) == root_identity
    conflict_after = conflict.lstat()
    assert (conflict_after.st_dev, conflict_after.st_ino) == conflict_identity
    foreign_after = foreign.lstat()
    assert (foreign_after.st_dev, foreign_after.st_ino) == foreign_identity
    assert foreign.read_bytes() == foreign_payload
    assert not directory.exists()


def test_lease_root_swap_at_final_remove_preserves_replacement_contents(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    (directory / "owned.txt").write_text("orphan", encoding="utf-8")
    real_rmdir = directory_lease_module.os.rmdir
    swapped = False

    def swap_before_root_remove(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal swapped
        if dir_fd is not None and not swapped:
            swapped = True
            directory.mkdir()
            (directory / "sentinel.txt").write_text("replacement", encoding="utf-8")
        real_rmdir(path, dir_fd=dir_fd)

    monkeypatch.setattr(directory_lease_module.os, "rmdir", swap_before_root_remove)

    assert not lease.remove_directory(directory)
    assert swapped
    assert (directory / "sentinel.txt").read_text(encoding="utf-8") == "replacement"


def test_failed_partial_removal_keeps_claim_marker_for_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "candidate"
    lease = ActiveDirectoryLease.create(directory)
    blocked = directory / "blocked.txt"
    blocked.write_text("retry later", encoding="utf-8")
    blocked_before = blocked.lstat()
    blocked_identity = (blocked_before.st_dev, blocked_before.st_ino)
    real_unlink = directory_lease_module.os.unlink

    def fail_payload_unlink(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        if dir_fd is not None:
            current = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
            if (current.st_dev, current.st_ino) == blocked_identity:
                raise PermissionError("simulated removal failure")
        real_unlink(path, dir_fd=dir_fd)

    monkeypatch.setattr(directory_lease_module.os, "unlink", fail_payload_unlink)

    assert not lease.remove_directory(directory)
    assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_release_does_not_raise_when_final_descriptor_close_fails(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "leased"
    lease = ActiveDirectoryLease.create(directory)
    real_close = directory_lease_module.os.close

    def close_then_report_error(descriptor: int) -> None:
        real_close(descriptor)
        raise OSError("simulated close reporting failure")

    monkeypatch.setattr(directory_lease_module.os, "close", close_then_report_error)

    lease.release()

    assert not lease.active
    assert not (directory / ACTIVE_DIRECTORY_LOCK_NAME).exists()


def test_release_interrupt_during_marker_detach_still_unlocks_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory = tmp_path / "interrupted-release"
    lease = ActiveDirectoryLease.create(directory)

    def interrupt_detach(
        self: ActiveDirectoryLease,
        *,
        marker_directory: Path | None = None,
    ) -> bool:
        raise KeyboardInterrupt

    monkeypatch.setattr(ActiveDirectoryLease, "detach_marker", interrupt_detach)

    with pytest.raises(KeyboardInterrupt):
        lease.release(marker_directory=directory)

    assert not lease.active
    assert (directory / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(remove_marker=False)


def test_release_interrupt_during_unlock_still_closes_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "interrupted-unlock"
    lease = ActiveDirectoryLease.create(directory)
    descriptor = lease._descriptor
    assert descriptor is not None
    assert directory_lease_module.fcntl is not None
    real_flock = directory_lease_module.fcntl.flock
    interruption = KeyboardInterrupt("simulated unlock cancellation")

    def interrupt_unlock(file_descriptor: int, operation: int) -> None:
        if operation == directory_lease_module.fcntl.LOCK_UN:
            raise interruption
        real_flock(file_descriptor, operation)

    monkeypatch.setattr(directory_lease_module.fcntl, "flock", interrupt_unlock)

    with pytest.raises(KeyboardInterrupt) as raised:
        lease.release(remove_marker=False)

    assert raised.value is interruption
    assert not lease.active
    with pytest.raises(OSError):
        directory_lease_module.os.fstat(descriptor)

    monkeypatch.setattr(directory_lease_module.fcntl, "flock", real_flock)
    claim = ActiveDirectoryLease.try_claim_existing(directory)
    assert claim is not None
    claim.release(marker_directory=directory)


@pytest.mark.parametrize(
    "branch",
    [
        "identity-mismatch",
        "busy-lock",
        "purpose-mismatch",
        "final-directory-identity-mismatch",
    ],
)
def test_claim_close_cancellation_does_not_close_reused_foreign_fd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
) -> None:
    _require_attach_support()
    assert directory_lease_module.fcntl is not None
    directory = tmp_path / "candidate"
    seed = ActiveDirectoryLease.create(
        directory,
        purpose="object_workflow_save_publish",
    )
    seed.release(remove_marker=False)
    marker = directory / ACTIVE_DIRECTORY_LOCK_NAME
    moved_directory = tmp_path / "moved-candidate"
    foreign = tmp_path / "foreign.txt"
    foreign.write_bytes(b"keep this descriptor open")
    real_open = os.open
    real_close = os.close
    real_flock = directory_lease_module.fcntl.flock
    claimed_fd: int | None = None
    reused_fd: int | None = None
    cancellation = KeyboardInterrupt("close completed before cancellation")
    directory_swapped = False

    def open_marker(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        nonlocal claimed_fd
        if path == marker and branch == "identity-mismatch":
            marker.rename(tmp_path / "original-marker")
            marker.write_bytes(b"replacement marker")
        descriptor = real_open(path, flags, mode, dir_fd=dir_fd)
        if path == marker:
            claimed_fd = descriptor
        return descriptor

    def busy_lock(_descriptor: int, _operation: int) -> None:
        raise BlockingIOError("another process owns the lease")

    def lock_then_swap_directory(descriptor: int, operation: int) -> None:
        nonlocal directory_swapped
        real_flock(descriptor, operation)
        if (
            not directory_swapped
            and operation
            == directory_lease_module.fcntl.LOCK_EX | directory_lease_module.fcntl.LOCK_NB
        ):
            directory.rename(moved_directory)
            directory.mkdir()
            directory_swapped = True

    def close_then_reuse(descriptor: int) -> None:
        nonlocal reused_fd
        real_close(descriptor)
        if descriptor == claimed_fd and reused_fd is None:
            reused_fd = real_open(foreign, os.O_RDONLY)
            assert reused_fd == descriptor
            raise cancellation

    try:
        with monkeypatch.context() as patcher:
            patcher.setattr(directory_lease_module.os, "open", open_marker)
            patcher.setattr(directory_lease_module.os, "close", close_then_reuse)
            if branch == "busy-lock":
                patcher.setattr(directory_lease_module.fcntl, "flock", busy_lock)
            elif branch == "final-directory-identity-mismatch":
                patcher.setattr(
                    directory_lease_module.fcntl,
                    "flock",
                    lock_then_swap_directory,
                )
            with pytest.raises(KeyboardInterrupt) as raised:
                ActiveDirectoryLease.try_claim_existing(
                    directory,
                    required_purposes=(
                        frozenset({"object_workflow_backup_recovery"})
                        if branch == "purpose-mismatch"
                        else None
                    ),
                )
        assert raised.value is cancellation
        assert reused_fd is not None
        assert os.read(reused_fd, 128) == b"keep this descriptor open"
        assert directory_swapped == (branch == "final-directory-identity-mismatch")
        claim_directory = (
            moved_directory if branch == "final-directory-identity-mismatch" else directory
        )
        retry = ActiveDirectoryLease.try_claim_existing(claim_directory)
        assert retry is not None
        retry.release(remove_marker=False)
    finally:
        if reused_fd is not None:
            real_close(reused_fd)


@pytest.mark.parametrize("late_entry", ["file", "directory", "after-restart"])
def test_reseeded_tombstone_preserves_late_foreign_entry_on_repeated_collection(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    late_entry: str,
) -> None:
    _require_attach_support()
    directory = tmp_path / f"candidate.{'a' * 32}.remove-tombstone"
    directory.mkdir()
    real_attach = directory_lease_module._attach_empty_removal_tombstone

    def attach_then_add_foreign(path: Path) -> ActiveDirectoryLease | None:
        lease = real_attach(path)
        assert lease is not None
        foreign = path / "foreign"
        if late_entry == "directory":
            foreign.mkdir()
            (foreign / "payload.txt").write_bytes(b"foreign payload")
        else:
            foreign.write_bytes(b"foreign payload")
        return lease

    if late_entry == "after-restart":
        seed = attach_then_add_foreign(directory)
        assert seed is not None
        seed.release(remove_marker=False)
    else:
        monkeypatch.setattr(
            directory_lease_module, "_attach_empty_removal_tombstone", attach_then_add_foreign
        )

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    foreign = directory / "foreign"
    before = foreign.stat()
    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert foreign.stat().st_ino == before.st_ino
    payload = foreign / "payload.txt" if late_entry == "directory" else foreign
    assert payload.read_bytes() == b"foreign payload"


def test_reseeded_tombstone_foreign_entry_after_marker_unlink_becomes_conflict(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / f"candidate.{'c' * 32}.remove-tombstone"
    directory.mkdir()
    root_before = directory.lstat()
    root_identity = (root_before.st_dev, root_before.st_ino)
    foreign_payload = b"foreign entry after reseeded marker unlink\n"
    real_attach = directory_lease_module._attach_empty_removal_tombstone
    real_unlink = directory_lease_module.os.unlink
    marker_identity: tuple[int, int] | None = None
    foreign_identity: tuple[int, int] | None = None
    injected = False

    def record_reseeded_marker(path: Path) -> ActiveDirectoryLease | None:
        nonlocal marker_identity
        lease = real_attach(path)
        assert lease is not None
        marker_identity = lease._marker_identity
        return lease

    def insert_foreign_after_marker_unlink(
        path: str | bytes,
        *,
        dir_fd: int | None = None,
    ) -> None:
        nonlocal foreign_identity, injected
        current = os.stat(path, dir_fd=dir_fd, follow_symlinks=False)
        current_identity = (current.st_dev, current.st_ino)
        real_unlink(path, dir_fd=dir_fd)
        if not injected and current_identity == marker_identity:
            assert dir_fd is not None
            foreign_descriptor = os.open(
                "foreign.txt",
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=dir_fd,
            )
            try:
                os.write(foreign_descriptor, foreign_payload)
                foreign = os.fstat(foreign_descriptor)
                foreign_identity = (foreign.st_dev, foreign.st_ino)
            finally:
                os.close(foreign_descriptor)
            injected = True

    monkeypatch.setattr(
        directory_lease_module,
        "_attach_empty_removal_tombstone",
        record_reseeded_marker,
    )
    monkeypatch.setattr(
        directory_lease_module.os,
        "unlink",
        insert_foreign_after_marker_unlink,
    )

    assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)
    assert marker_identity is not None
    assert injected
    assert not directory.exists()
    retired_roots = list(
        tmp_path.glob(f"candidate.*{directory_lease_module.REMOVAL_TOMBSTONE_SUFFIX}")
    )
    assert len(retired_roots) == 1
    retired_root = retired_roots[0]
    retired = retired_root.lstat()
    assert (retired.st_dev, retired.st_ino) == root_identity
    assert not (retired_root / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert (retired_root / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME).is_file()
    assert foreign_identity is not None
    foreign = retired_root / "foreign.txt"
    foreign_before = foreign.lstat()
    assert (foreign_before.st_dev, foreign_before.st_ino) == foreign_identity
    assert foreign.read_bytes() == foreign_payload

    monkeypatch.setattr(
        directory_lease_module,
        "_attach_empty_removal_tombstone",
        real_attach,
    )
    assert not remove_inactive_leased_directory(retired_root, minimum_age_seconds=0)
    assert foreign.lstat().st_ino == foreign_before.st_ino
    assert foreign.read_bytes() == foreign_payload


@pytest.mark.parametrize(
    "failure",
    [
        "create-error",
        "barrier-error",
        "create-cancel",
        "barrier-cancel",
        "detach-cancel",
    ],
)
def test_conflict_persistence_failure_durably_retires_cleanup_authority(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    _require_attach_support()
    directory = tmp_path / f"candidate.{'b' * 32}.remove-tombstone"
    directory.mkdir()
    real_attach = directory_lease_module._attach_empty_removal_tombstone
    real_open = os.open
    real_barrier = directory_lease_module.directory_descriptor_durability_barrier
    real_rename = directory_lease_module.rename_no_replace
    cancellation = KeyboardInterrupt("conflict persistence interrupted")
    detached_barriers: list[int] = []

    def attach_then_add_foreign(path: Path) -> ActiveDirectoryLease | None:
        lease = real_attach(path)
        assert lease is not None
        (path / "foreign.txt").write_bytes(b"preserve after failed conflict write")
        return lease

    def fail_conflict_open(
        path: str | bytes | os.PathLike[str],
        flags: int,
        mode: int = 0o777,
        *,
        dir_fd: int | None = None,
    ) -> int:
        if path == directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME and failure not in {
            "barrier-error",
            "barrier-cancel",
        }:
            if failure == "create-cancel":
                raise cancellation
            raise OSError("cannot create conflict marker")
        return real_open(path, flags, mode, dir_fd=dir_fd)

    def record_barrier(descriptor: int, display_path: Path) -> None:
        if display_path == Path(directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME):
            assert failure in {"barrier-error", "barrier-cancel"}
            if failure == "barrier-cancel":
                raise cancellation
            raise OSError("visible conflict marker is not durable")
        if display_path == Path(ACTIVE_DIRECTORY_LOCK_NAME):
            assert (
                directory_lease_module._entry_identity_at(descriptor, ACTIVE_DIRECTORY_LOCK_NAME)
                is None
            )
            detached_barriers.append(descriptor)
        real_barrier(descriptor, display_path)

    def rename_then_cancel(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if source == ACTIVE_DIRECTORY_LOCK_NAME and failure == "detach-cancel":
            raise cancellation

    with monkeypatch.context() as patcher:
        patcher.setattr(
            directory_lease_module, "_attach_empty_removal_tombstone", attach_then_add_foreign
        )
        patcher.setattr(directory_lease_module.os, "open", fail_conflict_open)
        patcher.setattr(
            directory_lease_module, "directory_descriptor_durability_barrier", record_barrier
        )
        patcher.setattr(directory_lease_module, "rename_no_replace", rename_then_cancel)
        if failure.endswith("cancel"):
            with pytest.raises(KeyboardInterrupt) as raised:
                remove_inactive_leased_directory(directory, minimum_age_seconds=0)
            assert raised.value is cancellation
        else:
            assert not remove_inactive_leased_directory(directory, minimum_age_seconds=0)

    assert len(detached_barriers) == 1
    (foreign,) = tmp_path.rglob("foreign.txt")
    retired_root = foreign.parent
    assert not (retired_root / ACTIVE_DIRECTORY_LOCK_NAME).exists()
    assert ActiveDirectoryLease.try_claim_existing(retired_root) is None
    # Simulate losing the non-durable conflict link after a crash. The durable
    # absence of cleanup authority must protect the foreign payload independently.
    conflict = retired_root / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME
    conflict.unlink(missing_ok=True)
    assert not remove_inactive_leased_directory(retired_root, minimum_age_seconds=0)
    assert foreign.read_bytes() == b"preserve after failed conflict write"


def test_existing_conflict_marker_requires_a_directory_barrier(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _require_attach_support()
    directory = tmp_path / "conflict"
    directory.mkdir()
    (directory / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME).write_bytes(b"visible")
    descriptor = os.open(directory, directory_lease_module._directory_open_flags())
    before = os.fstat(descriptor)
    calls: list[int] = []

    def fail_barrier(fd: int, _display_path: Path) -> None:
        calls.append(fd)
        raise OSError("visible link not yet durable")

    monkeypatch.setattr(
        directory_lease_module, "directory_descriptor_durability_barrier", fail_barrier
    )
    try:
        assert not directory_lease_module._mark_removal_conflict(
            descriptor, (before.st_dev, before.st_ino)
        )
        assert calls == [descriptor]
        assert os.fstat(descriptor).st_ino == before.st_ino
    finally:
        os.close(descriptor)


@pytest.mark.parametrize(
    ("scenario", "expected_state", "expected_action", "payload_count", "marker_count"),
    [
        (
            "empty",
            DirectoryRetirementState.EMPTY,
            DirectoryRetirementAction.AUTOMATIC_RETRY,
            0,
            0,
        ),
        (
            "retryable",
            DirectoryRetirementState.RETRYABLE,
            DirectoryRetirementAction.AUTOMATIC_RETRY,
            0,
            0,
        ),
        (
            "conflict",
            DirectoryRetirementState.PRESERVED_CONFLICT,
            DirectoryRetirementAction.REVIEW_AND_RECOVER,
            1,
            0,
        ),
        (
            "nonempty",
            DirectoryRetirementState.PRESERVED_NONEMPTY,
            DirectoryRetirementAction.REVIEW_AND_RECOVER,
            1,
            0,
        ),
        (
            "authority",
            DirectoryRetirementState.PRESERVED_AUTHORITY,
            DirectoryRetirementAction.PRESERVE,
            0,
            1,
        ),
    ],
)
def test_retirement_inspection_exposes_typed_lifecycle(
    tmp_path: Path,
    scenario: str,
    expected_state: DirectoryRetirementState,
    expected_action: DirectoryRetirementAction,
    payload_count: int,
    marker_count: int,
) -> None:
    _require_attach_support()
    directory = tmp_path / f"candidate.{'d' * 32}.remove-tombstone"
    directory.mkdir()
    if scenario == "retryable":
        lease = ActiveDirectoryLease.attach_existing(directory)
        lease.release(remove_marker=False)
    elif scenario == "conflict":
        (directory / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME).write_bytes(b"{}\n")
        (directory / "foreign.txt").write_bytes(b"preserve")
    elif scenario == "nonempty":
        (directory / "foreign.txt").write_bytes(b"preserve")
    elif scenario == "authority":
        (directory / f".nova-{'e' * 32}.remove-tombstone").write_bytes(b"retired lock")

    inspection = inspect_directory_retirement(directory)

    assert inspection is not None
    assert inspection.path == directory
    assert inspection.state == expected_state
    assert inspection.action == expected_action
    assert inspection.payload_entry_count == payload_count
    assert inspection.retired_marker_count == marker_count
    assert inspection.automatic_cleanup_allowed is (
        expected_action == DirectoryRetirementAction.AUTOMATIC_RETRY
    )
    assert inspection.message


@pytest.mark.parametrize(
    ("purpose", "expected_state", "expected_action"),
    (
        (
            "object_workflow_save_publish",
            DirectoryRetirementState.RETRYABLE,
            DirectoryRetirementAction.AUTOMATIC_RETRY,
        ),
        (
            None,
            DirectoryRetirementState.PRESERVED_AUTHORITY,
            DirectoryRetirementAction.PRESERVE,
        ),
        (
            "render_publish",
            DirectoryRetirementState.PRESERVED_AUTHORITY,
            DirectoryRetirementAction.PRESERVE,
        ),
    ),
)
def test_retirement_inspection_classifies_required_marker_purpose(
    tmp_path: Path,
    purpose: str | None,
    expected_state: DirectoryRetirementState,
    expected_action: DirectoryRetirementAction,
) -> None:
    _require_attach_support()
    directory = tmp_path / f"object-workflow.nova.{'a' * 32}.tmp"
    directory.mkdir()
    lease = ActiveDirectoryLease.attach_existing(directory, purpose=purpose)
    lease.release(remove_marker=False)

    inspection = inspect_directory_retirement(
        directory,
        required_purposes=frozenset({"object_workflow_save_publish"}),
    )

    assert inspection is not None
    assert inspection.state == expected_state
    assert inspection.action == expected_action


def test_retirement_inspection_marks_symlink_unsafe_without_following_it(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    (target / "payload.txt").write_bytes(b"untouched")
    directory = tmp_path / f"candidate.{'f' * 32}.remove-tombstone"
    directory.symlink_to(target, target_is_directory=True)

    inspection = inspect_directory_retirement(directory)

    assert inspection is not None
    assert inspection.state == DirectoryRetirementState.UNSAFE
    assert inspection.action == DirectoryRetirementAction.MANUAL_INSPECTION
    assert (target / "payload.txt").read_bytes() == b"untouched"


def test_retirement_scan_is_sorted_and_ignores_ordinary_directories(tmp_path: Path) -> None:
    ordinary = tmp_path / "ordinary"
    ordinary.mkdir()
    (ordinary / "payload.txt").write_bytes(b"not a retirement")
    second = tmp_path / f"second.{'2' * 32}.remove-tombstone"
    first = tmp_path / f"first.{'1' * 32}.remove-tombstone"
    second.mkdir()
    first.mkdir()
    (second / "foreign.txt").write_bytes(b"preserved")

    inspections = inspect_directory_retirements(tmp_path)

    assert [item.path for item in inspections] == [first, second]
    assert [item.state for item in inspections] == [
        DirectoryRetirementState.EMPTY,
        DirectoryRetirementState.PRESERVED_NONEMPTY,
    ]
    assert inspect_directory_retirement(ordinary) is None


def test_conflict_marker_classifies_a_restored_non_tombstone_directory(
    tmp_path: Path,
) -> None:
    directory = tmp_path / "project.nova.temporary"
    directory.mkdir()
    (directory / directory_lease_module.REMOVAL_CONFLICT_MARKER_NAME).write_bytes(b"{}\n")

    inspection = inspect_directory_retirement(directory)

    assert inspection is not None
    assert inspection.state == DirectoryRetirementState.PRESERVED_CONFLICT
    assert inspection.action == DirectoryRetirementAction.REVIEW_AND_RECOVER


def test_detached_marker_collector_removes_only_valid_inactive_marker(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    directory = tmp_path / "published"
    directory.mkdir()
    payload = directory / "payload.txt"
    payload.write_bytes(b"project data")
    lease = ActiveDirectoryLease.attach_existing(directory)
    lease.release(marker_directory=directory)
    invalid = (
        directory / f"{ACTIVE_DIRECTORY_LOCK_NAME}.{'a' * 32}"
        f"{directory_lease_module.DETACHED_DIRECTORY_LOCK_SUFFIX}"
    )
    invalid_payload = (
        b'{"created_at_ns":1,"pid":1,"schema_version":true,"token":"' + (b"a" * 32) + b'"}\n'
    )
    invalid.write_bytes(invalid_payload)

    report = collect_inactive_detached_markers(directory, minimum_age_seconds=0)

    assert report.removed == 1
    assert report.invalid == 1
    assert report.preserved == 1
    assert invalid.read_bytes() == invalid_payload
    assert payload.read_bytes() == b"project data"
    assert _detached_marker_paths(directory) == [invalid]


def test_detached_marker_collector_preserves_young_and_locked_markers(
    tmp_path: Path,
) -> None:
    _require_attach_support()
    young_directory = tmp_path / "young"
    young_directory.mkdir()
    young = ActiveDirectoryLease.attach_existing(young_directory)
    young.release(marker_directory=young_directory)

    locked_directory = tmp_path / "locked"
    locked_directory.mkdir()
    locked = ActiveDirectoryLease.attach_existing(locked_directory)
    descriptor = os.open(locked_directory, directory_lease_module._directory_open_flags())
    opened = os.fstat(descriptor)
    try:
        assert locked.detach_marker_at(
            directory_descriptor=descriptor,
            expected_identity=(opened.st_dev, opened.st_ino),
        )
    finally:
        os.close(descriptor)

    young_report = collect_inactive_detached_markers(
        young_directory,
        minimum_age_seconds=60,
    )
    locked_report = collect_inactive_detached_markers(
        locked_directory,
        minimum_age_seconds=0,
    )

    assert young_report.young == 1
    assert young_report.removed == 0
    assert locked_report.active == 1
    assert locked_report.removed == 0
    assert len(_detached_marker_paths(young_directory)) == 1
    assert len(_detached_marker_paths(locked_directory)) == 1

    locked.release(remove_marker=False)
    retry = collect_inactive_detached_markers(locked_directory, minimum_age_seconds=0)
    assert retry.removed == 1
    assert not _detached_marker_paths(locked_directory)


def test_detached_marker_collector_cancellation_after_capture_is_retryable(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "published"
    directory.mkdir()
    lease = ActiveDirectoryLease.attach_existing(directory)
    lease.release(marker_directory=directory)
    original = _detached_marker_paths(directory)
    assert len(original) == 1
    real_rename = directory_lease_module.rename_no_replace
    interruption = KeyboardInterrupt("cancel after detached marker capture")

    def rename_then_interrupt(
        source: str | os.PathLike[str],
        destination: str | os.PathLike[str],
        *,
        source_dir_fd: int | None = None,
        destination_dir_fd: int | None = None,
    ) -> None:
        real_rename(
            source,
            destination,
            source_dir_fd=source_dir_fd,
            destination_dir_fd=destination_dir_fd,
        )
        if str(destination).endswith(directory_lease_module.DETACHED_MARKER_CLEANUP_SUFFIX):
            raise interruption

    with monkeypatch.context() as patcher:
        patcher.setattr(directory_lease_module, "rename_no_replace", rename_then_interrupt)
        with pytest.raises(KeyboardInterrupt) as raised:
            collect_inactive_detached_markers(directory, minimum_age_seconds=0)
    assert raised.value is interruption
    retryable = _detached_marker_paths(directory)
    assert len(retryable) == 1
    assert retryable[0] != original[0]
    assert retryable[0].name.endswith(directory_lease_module.DETACHED_MARKER_CLEANUP_SUFFIX)

    report = collect_inactive_detached_markers(directory, minimum_age_seconds=0)
    assert report.removed == 1
    assert not _detached_marker_paths(directory)


def test_detached_marker_collector_barrier_failure_keeps_retryable_marker(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _require_attach_support()
    directory = tmp_path / "published"
    directory.mkdir()
    lease = ActiveDirectoryLease.attach_existing(directory)
    lease.release(marker_directory=directory)
    real_barrier = directory_lease_module.directory_descriptor_durability_barrier
    failed = False

    def fail_first_barrier(descriptor: int, display_path: Path) -> None:
        nonlocal failed
        if not failed:
            failed = True
            raise OSError("simulated detached-marker quarantine barrier failure")
        real_barrier(descriptor, display_path)

    monkeypatch.setattr(
        directory_lease_module,
        "directory_descriptor_durability_barrier",
        fail_first_barrier,
    )
    report = collect_inactive_detached_markers(directory, minimum_age_seconds=0)

    assert report.failed == 1
    retryable = _detached_marker_paths(directory)
    assert len(retryable) == 1
    assert retryable[0].name.endswith(directory_lease_module.DETACHED_MARKER_CLEANUP_SUFFIX)

    monkeypatch.setattr(
        directory_lease_module,
        "directory_descriptor_durability_barrier",
        real_barrier,
    )
    retry = collect_inactive_detached_markers(directory, minimum_age_seconds=0)
    assert retry.removed == 1
    assert not _detached_marker_paths(directory)


def test_failed_publish_settlement_interrupt_still_unlocks_descriptor(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    temporary = tmp_path / "interrupted-publish.tmp"
    published = tmp_path / "project.nova"
    lease = ActiveDirectoryLease.create(temporary)
    payload = temporary / "payload.txt"
    payload.write_text("preserve for retry", encoding="utf-8")
    interruption = KeyboardInterrupt("simulated publish ownership cancellation")

    def interrupt_ownership(
        _lease: ActiveDirectoryLease,
        _directory: Path | None = None,
    ) -> bool:
        raise interruption

    monkeypatch.setattr(
        ActiveDirectoryLease,
        "owns_directory",
        interrupt_ownership,
    )

    with pytest.raises(KeyboardInterrupt) as raised:
        directory_lease_module.settle_failed_directory_publish(
            lease,
            temporary,
            published,
        )

    assert raised.value is interruption
    assert not lease.active
    assert payload.read_text(encoding="utf-8") == "preserve for retry"
    assert (temporary / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    assert not published.exists()
    claim = ActiveDirectoryLease.try_claim_existing(temporary)
    assert claim is not None
    claim.release(marker_directory=temporary)
