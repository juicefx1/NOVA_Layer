from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from test_domain import make_project

from nova_layer.adapters.persistence.directory_lease import (
    ACTIVE_DIRECTORY_LOCK_NAME,
    ActiveDirectoryLease,
)
from nova_layer.adapters.persistence.json_store import JsonProjectStore, ProjectStoreError

_BACKUP_RETIREMENT_PURPOSES = frozenset({"project_recovery_publish", "project_backup_deletion"})


def _interrupt_save(package: Path) -> None:
    script = """
import os
import sys
from pathlib import Path
import nova_layer.adapters.persistence.json_store as json_store_module
from nova_layer.adapters.persistence.json_store import JsonProjectStore

package = Path(sys.argv[1])
store = JsonProjectStore()
project = store.load(package)
project.name = 'Uncommitted edit'
rename_no_replace = json_store_module.rename_no_replace
def crash_after_backup(
    source,
    destination,
    *,
    source_dir_fd=None,
    destination_dir_fd=None,
):
    rename_no_replace(
        source,
        destination,
        source_dir_fd=source_dir_fd,
        destination_dir_fd=destination_dir_fd,
    )
    if Path(destination).name == package.name + '.backup':
        os._exit(73)
json_store_module.rename_no_replace = crash_after_backup
store.save(project, package)
"""
    result = subprocess.run([sys.executable, "-c", script, str(package)], check=False)
    assert result.returncode == 73
    assert not package.exists()


@pytest.mark.parametrize("operation", ["load", "save"])
def test_process_exit_between_renames_preserves_committed_assets(
    tmp_path: Path, operation: str
) -> None:
    store = JsonProjectStore()
    project = make_project()
    package = tmp_path / project.package_name
    store.save(project, package)
    asset = package / "masks" / "accepted.png"
    asset.write_bytes(b"committed artist asset")
    _interrupt_save(package)

    if operation == "load":
        restored = store.load(package)
        assert restored.name == project.name
        assert store.load_recovery(package).name == "Uncommitted edit"
        assert store.has_recovery(package)
    else:
        project.name = "Next explicit save"
        store.save(project, package)
        assert store.load(package).name == "Next explicit save"
        assert not store.has_recovery(package)
    assert asset.read_bytes() == b"committed artist asset"


def test_invalid_backup_is_preserved_and_not_silently_loaded(tmp_path: Path) -> None:
    package = tmp_path / "Broken.nova"
    backup = tmp_path / "Broken.nova.backup"
    backup.mkdir()
    (backup / "manifest.json").write_text("broken", encoding="utf-8")
    store = JsonProjectStore()
    with pytest.raises(ProjectStoreError, match="interrupted save backup"):
        store.load(package)
    with pytest.raises(ProjectStoreError, match="interrupted save backup"):
        store.save(make_project(), package)
    assert not package.exists()
    assert (backup / "manifest.json").read_text(encoding="utf-8") == "broken"


def test_existing_committed_package_takes_precedence_over_backup(tmp_path: Path) -> None:
    store = JsonProjectStore()
    project = make_project()
    package = tmp_path / project.package_name
    store.save(project, package)
    backup = package.with_name(package.name + ".backup")
    backup.mkdir()
    (backup / "manifest.json").write_text("old corrupt backup", encoding="utf-8")
    assert store.load(package).name == project.name
    assert backup.exists()


def test_cleanup_failure_after_directory_swap_does_not_report_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    project = make_project()
    package = tmp_path / project.package_name
    store.save(project, package)
    backup = package.with_name(package.name + ".backup")
    real_remove_directory = ActiveDirectoryLease.remove_directory

    def fail_backup_cleanup(
        self: ActiveDirectoryLease,
        directory: Path | None = None,
    ) -> bool:
        target = self.directory if directory is None else Path(directory)
        if target.name.startswith(f"{package.name}.backup.") and target.name.endswith(".tombstone"):
            raise PermissionError("simulated committed-backup cleanup failure")
        return real_remove_directory(self, directory)

    monkeypatch.setattr(ActiveDirectoryLease, "remove_directory", fail_backup_cleanup)
    project.name = "Committed despite cleanup failure"

    assert store.save(project, package) == package
    assert store.load(package).name == "Committed despite cleanup failure"
    assert not backup.exists()
    tombstones = list(tmp_path.glob(f"{package.name}.backup.*.tombstone"))
    assert len(tombstones) == 1
    assert (tombstones[0] / ACTIVE_DIRECTORY_LOCK_NAME).is_file()
    claim = ActiveDirectoryLease.try_claim_existing(
        tombstones[0],
        required_purposes=_BACKUP_RETIREMENT_PURPOSES,
    )
    assert claim is not None
    claim.release(remove_marker=False)
    assert not store.has_recovery(package)


def test_post_commit_maintenance_failure_does_not_report_save_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = JsonProjectStore()
    project = make_project()
    package = tmp_path / project.package_name
    store.save(project, package)

    def fail_temporary_cleanup(
        _package_path: Path,
        *,
        validate_package: bool = False,
        parent_descriptor: int | None = None,
    ) -> None:
        del validate_package, parent_descriptor
        raise OSError("simulated post-commit marker cleanup failure")

    monkeypatch.setattr(
        store,
        "_cleanup_orphaned_package_temporaries",
        fail_temporary_cleanup,
    )
    project.name = "Committed before maintenance failure"

    assert store.save(project, package) == package
    assert JsonProjectStore().load(package).name == "Committed before maintenance failure"
    assert not store.has_recovery(package)
