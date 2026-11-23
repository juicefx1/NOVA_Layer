from __future__ import annotations

import json
import os
import select
import subprocess
import sys
from pathlib import Path
from threading import Event, Thread

import pytest

import nova_layer.adapters.persistence.project_package_lease as lease_module
from nova_layer.adapters.persistence.project_package_lease import (
    PROJECT_PACKAGE_LOCK_SCHEMA_VERSION,
    ProjectPackageBusyError,
    ProjectPackageLease,
    ProjectPackageLeaseError,
    package_lease_scope,
)


def _lock_path(package: Path) -> Path:
    return package.with_name(f".{package.name}.write.lock")


def test_lease_uses_persistent_sibling_metadata_and_matches_package(
    tmp_path: Path,
) -> None:
    package = tmp_path / "Artist_Project.nova"
    other = tmp_path / "Other.nova"

    lease = ProjectPackageLease.acquire(package)
    lock_path = _lock_path(package)
    try:
        assert lease.active
        assert lease.lock_path == lock_path
        assert lease.matches(package)
        assert lease.matches(tmp_path / "." / package.name)
        assert not lease.matches(other)
        metadata = json.loads(lock_path.read_text(encoding="utf-8"))
        assert metadata["schema_version"] == PROJECT_PACKAGE_LOCK_SCHEMA_VERSION
        assert metadata["pid"] == os.getpid()
        assert metadata["token"] == lease.token
        assert metadata["package_name"] == package.name
    finally:
        lease.release()

    assert not lease.active
    assert not lease.matches(package)
    assert lock_path.is_file()


def test_separate_same_process_acquire_is_rejected(tmp_path: Path) -> None:
    package = tmp_path / "Project.nova"
    lease = ProjectPackageLease.acquire(package)
    try:
        with pytest.raises(ProjectPackageBusyError, match="this process"):
            ProjectPackageLease.acquire(package)
    finally:
        lease.release()


def test_release_is_idempotent_and_allows_reacquire(tmp_path: Path) -> None:
    package = tmp_path / "Project.nova"
    first = ProjectPackageLease.acquire(package)
    first_token = first.token

    first.release()
    first.release()

    with ProjectPackageLease.acquire(package) as second:
        assert second.active
        assert second.token != first_token
        assert _lock_path(package).is_file()
    assert not second.active
    assert _lock_path(package).is_file()


def test_acquire_base_exception_cleans_provisional_lock_and_registry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "interrupted-acquire.nova"
    owners_before = dict(lease_module._process_owners)

    def interrupt_metadata_write(
        _descriptor: int,
        _metadata: dict[str, object],
    ) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patcher:
        patcher.setattr(
            lease_module,
            "_write_diagnostic_metadata",
            interrupt_metadata_write,
        )
        with pytest.raises(KeyboardInterrupt):
            ProjectPackageLease.acquire(package)

    assert lease_module._process_owners == owners_before
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_release_fail_closed_when_unlock_and_close_both_fail(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "quarantined-release.nova"
    lease = ProjectPackageLease.acquire(package)

    with monkeypatch.context() as patcher:
        patcher.setattr(lease_module, "_unlock_descriptor", lambda _fd: False)
        patcher.setattr(lease_module, "_close_descriptor", lambda _fd: False)

        assert lease.release() is False
        assert lease_module._process_owners[lease._key] == lease.token
        assert lease_module._release_quarantine[lease.token] is lease

    with pytest.raises(ProjectPackageBusyError, match="this process"):
        ProjectPackageLease.acquire(package)

    assert lease.release() is True
    assert lease.token not in lease_module._release_quarantine
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_release_unlock_interrupt_closes_lease_and_preserves_cancellation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "interrupted-release.nova"
    lease = ProjectPackageLease.acquire(package)
    lock_descriptor = lease._descriptor
    parent_descriptor = lease._parent_descriptor
    interruption = KeyboardInterrupt("simulated package unlock cancellation")

    assert lock_descriptor is not None
    assert parent_descriptor is not None
    with monkeypatch.context() as patcher:
        def interrupt_unlock(_descriptor: int) -> bool:
            raise interruption

        patcher.setattr(lease_module, "_unlock_descriptor", interrupt_unlock)
        with pytest.raises(KeyboardInterrupt) as raised:
            lease.release()

    assert raised.value is interruption
    assert not lease.active
    assert lease.token not in lease_module._release_quarantine
    assert lease._key not in lease_module._process_owners
    with pytest.raises(OSError):
        os.fstat(lock_descriptor)
    with pytest.raises(OSError):
        os.fstat(parent_descriptor)
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_symlinked_lock_is_rejected_without_touching_target(tmp_path: Path) -> None:
    package = tmp_path / "Project.nova"
    valuable = tmp_path / "valuable.txt"
    valuable.write_text("preserve me", encoding="utf-8")
    try:
        _lock_path(package).symlink_to(valuable)
    except OSError:
        pytest.skip("symlinks are unavailable")

    with pytest.raises(ProjectPackageLeaseError):
        ProjectPackageLease.acquire(package)

    assert _lock_path(package).is_symlink()
    assert valuable.read_text(encoding="utf-8") == "preserve me"


def test_hardlinked_lock_is_rejected_without_touching_target(tmp_path: Path) -> None:
    package = tmp_path / "Project.nova"
    valuable = tmp_path / "valuable.txt"
    valuable.write_text("preserve me", encoding="utf-8")
    try:
        os.link(valuable, _lock_path(package))
    except OSError:
        pytest.skip("hard links are unavailable")

    with pytest.raises(ProjectPackageLeaseError, match="hard-link"):
        ProjectPackageLease.acquire(package)

    assert valuable.read_text(encoding="utf-8") == "preserve me"


def test_nonregular_lock_is_rejected(tmp_path: Path) -> None:
    if not hasattr(os, "mkfifo"):
        pytest.skip("FIFOs are unavailable")
    package = tmp_path / "Project.nova"
    lock_path = _lock_path(package)
    os.mkfifo(lock_path)

    with pytest.raises(ProjectPackageLeaseError, match="regular file"):
        ProjectPackageLease.acquire(package)

    assert lock_path.exists()


def test_active_subprocess_blocks_acquire_then_release_allows_it(
    tmp_path: Path,
) -> None:
    if lease_module.fcntl is None:
        pytest.skip("POSIX advisory locking is unavailable")
    package = tmp_path / "Project.nova"
    script = """
import sys
from pathlib import Path

from nova_layer.adapters.persistence.project_package_lease import ProjectPackageLease

lease = ProjectPackageLease.acquire(Path(sys.argv[1]))
print("READY", flush=True)
try:
    sys.stdin.readline()
finally:
    lease.release()
"""
    process = subprocess.Popen(
        [sys.executable, "-c", script, str(package)],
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
        assert readable, "Timed out waiting for the lease subprocess."
        ready = process.stdout.readline().strip()
        if ready != "READY":
            process.wait(timeout=5)
            raise AssertionError(
                f"Lease subprocess exited before READY: {ready!r}; "
                f"stderr={process.stderr.read().strip()!r}"
            )

        with pytest.raises(ProjectPackageBusyError) as caught:
            ProjectPackageLease.acquire(package)
        assert caught.value.owner_metadata is not None
        assert caught.value.owner_metadata["pid"] == process.pid

        process.stdin.write("release\n")
        process.stdin.flush()
        process.stdin.close()
        assert process.wait(timeout=5) == 0

        lease = ProjectPackageLease.acquire(package)
        lease.release()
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
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=2)
        if not process.stdin.closed:
            process.stdin.close()
        process.stdout.close()
        process.stderr.close()


def test_cross_thread_release_waits_for_borrowed_scope_before_unlocking(
    tmp_path: Path,
) -> None:
    if lease_module.fcntl is None:
        pytest.skip("POSIX advisory locking is unavailable")
    package = tmp_path / "borrowed.nova"
    lease = ProjectPackageLease.acquire(package)
    entered = Event()
    finish = Event()
    errors: list[BaseException] = []

    def hold_borrow() -> None:
        try:
            with package_lease_scope(package, lease):
                entered.set()
                if not finish.wait(timeout=5.0):
                    raise TimeoutError("Timed out waiting to finish the borrowed scope.")
        except BaseException as exc:  # noqa: BLE001 - forwarded to the test thread
            errors.append(exc)

    worker = Thread(target=hold_borrow)
    worker.start()
    try:
        assert entered.wait(timeout=5.0)
        lease.release()

        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from pathlib import Path; "
                    "from nova_layer.adapters.persistence.project_package_lease "
                    "import ProjectPackageLease; "
                    "lease = ProjectPackageLease.acquire(Path(__import__('sys').argv[1])); "
                    "lease.release()"
                ),
                str(package),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert probe.returncode != 0
        assert "already open" in probe.stderr.lower()
    finally:
        finish.set()
        worker.join(timeout=5.0)
        if worker.is_alive():
            raise AssertionError("Borrowing thread did not finish.")

    assert not errors
    assert not lease.active
    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active


def test_pinned_parent_descriptor_duplicates_acquisition_parent_and_closes(
    tmp_path: Path,
) -> None:
    package = tmp_path / "pinned-parent.nova"
    lease = ProjectPackageLease.acquire(package)
    duplicate = -1

    try:
        with lease.borrow(package):
            with lease.pinned_parent_descriptor() as duplicate:
                opened = os.fstat(duplicate)
                assert (opened.st_dev, opened.st_ino) == (
                    lease._key.parent_device,
                    lease._key.parent_inode,
                )

            with pytest.raises(OSError):
                os.fstat(duplicate)
    finally:
        lease.release()


def test_pinned_parent_descriptor_survives_parent_path_replacement(
    tmp_path: Path,
) -> None:
    parent = tmp_path / "workspace"
    displaced_parent = tmp_path / "displaced-workspace"
    parent.mkdir()
    package = parent / "pinned-parent.nova"
    lease = ProjectPackageLease.acquire(package)
    acquired_identity = (
        lease._key.parent_device,
        lease._key.parent_inode,
    )

    try:
        with lease.borrow(package):
            parent.rename(displaced_parent)
            parent.mkdir()
            replacement = parent.lstat()
            replacement_identity = (replacement.st_dev, replacement.st_ino)
            assert replacement_identity != acquired_identity

            with lease.pinned_parent_descriptor() as duplicate:
                opened = os.fstat(duplicate)
                assert (opened.st_dev, opened.st_ino) == acquired_identity
                assert (opened.st_dev, opened.st_ino) != replacement_identity
    finally:
        lease.release()


def test_pinned_parent_descriptor_interrupt_during_verification_closes_duplicate(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    package = tmp_path / "interrupted-parent-pin.nova"
    lease = ProjectPackageLease.acquire(package)
    duplicate: int | None = None
    real_dup = os.dup
    real_fstat = os.fstat

    def record_duplicate(descriptor: int) -> int:
        nonlocal duplicate
        duplicate = real_dup(descriptor)
        return duplicate

    def interrupt_duplicate_verification(descriptor: int) -> os.stat_result:
        if descriptor == duplicate:
            raise KeyboardInterrupt
        return real_fstat(descriptor)

    try:
        with lease.borrow(package):
            monkeypatch.setattr(lease_module.os, "dup", record_duplicate)
            monkeypatch.setattr(
                lease_module.os,
                "fstat",
                interrupt_duplicate_verification,
            )
            with pytest.raises(KeyboardInterrupt):
                with lease.pinned_parent_descriptor():
                    pytest.fail("interrupted descriptor verification must not yield")

        assert duplicate is not None
        with pytest.raises(OSError):
            real_fstat(duplicate)
    finally:
        lease.release()


def test_forked_child_cannot_use_or_unlock_inherited_lease(tmp_path: Path) -> None:
    if lease_module.fcntl is None or not hasattr(os, "fork"):
        pytest.skip("fork-based POSIX advisory locking is unavailable")
    package = tmp_path / "forked.nova"
    lease = ProjectPackageLease.acquire(package)

    child_pid = os.fork()
    if child_pid == 0:  # pragma: no cover - assertions are reported by exit status
        ok = not lease.active
        try:
            with lease.borrow(package):
                ok = False
        except ProjectPackageLeaseError:
            pass
        except BaseException:
            ok = False

        # This must close only the child's inherited descriptors. An explicit
        # LOCK_UN here would also release the parent's shared open-file lock.
        lease.release()
        try:
            acquired = ProjectPackageLease.acquire(package)
        except ProjectPackageBusyError as exc:
            # The child registry must have been reset; this rejection must come
            # from the parent's still-held kernel lock, not stale local state.
            if "this process" in str(exc):
                ok = False
        except BaseException:
            ok = False
        else:
            ok = False
            acquired.release()
        os._exit(0 if ok else 1)

    _, status = os.waitpid(child_pid, 0)
    try:
        assert os.WIFEXITED(status)
        assert os.WEXITSTATUS(status) == 0
        assert lease.active
    finally:
        lease.release()

    with ProjectPackageLease.acquire(package) as reacquired:
        assert reacquired.active
