# NOVA stabilization — 2026-09-13

User authorized Codex to direct Cursor to finish NOVA Layer. Preserve all existing
D3.12/D3.13 uncommitted work and the user's projects, environments and weights.
Do not commit, push, publish, or claim GA approval.

## Cursor ownership for this pass

Fix Ruff and CI only. Codex independently examines functional paths and real-model
execution; avoid broad architectural or algorithm changes.

Baseline from `02_Source`:

- `QT_QPA_PLATFORM=offscreen .venv/bin/python -m pytest`: 1109 passed,
  27 skipped, 3 deselected (25.75 seconds).
- `.venv/bin/python -m ruff check src tests`: 229 errors;
  excluding `**/_vendor/**`: 121 errors.

Resolve the actual violations. Limit formatting to violating files. Do not hide
first-party violations with global ignores, delete tests, weaken assertions, or
use indiscriminate unsafe fixes. Preserve public exports and enum serialization.
Upstream `_vendor` sources may be excluded from first-party Ruff style checking
with an explanatory comment; preserve licenses and source text.

Known issues include `preview_pipeline.py`'s unresolved `ColorPipelineDiagnostics`
annotation (use TYPE_CHECKING to avoid the circular import), and
`adapters/media/__init__.py`'s intentional `ImageSequenceReader` public re-export.

Inspect `.github/workflows/ci.yml` and include offscreen UI regression in required
CI using `QT_QPA_PLATFORM=offscreen`. Keep optional real-model/host tests separate.
Run Ruff and complete offline pytest after changes. Report exact results and
limitations. Continue through implementation and verification.
