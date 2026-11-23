"""A collected lease may finalize while another acquisition holds the registry lock."""

import subprocess
import sys


def test_finalizer_can_release_during_registry_operation(tmp_path):
    script = """
import sys
from pathlib import Path
from nova_layer.adapters.persistence.project_package_lease import (
    ProjectPackageLease, _registry_guard,
)
path = Path(sys.argv[1]) / 'Finalizer.nova'
lease = ProjectPackageLease.acquire(path)
with _registry_guard:
    del lease
with ProjectPackageLease.acquire(path):
    pass
"""
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True, text=True, timeout=5,
    )
    assert result.returncode == 0, result.stderr
