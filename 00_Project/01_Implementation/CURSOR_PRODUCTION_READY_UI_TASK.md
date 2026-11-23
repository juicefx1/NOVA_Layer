# Cursor task — Production Ready UI readiness

Status: prepared for Cursor; **not dispatched or implemented by Cursor yet**.

Codex owns the shared readiness, render-integrity, controller and headless-session
code. Cursor owns only `02_Source/src/nova_layer/ui/workspace.py` and focused UI
tests under `02_Source/tests/ui/` for this task. Do not edit Codex-owned core files
or unrelated changes in this already-dirty worktree. Coordinate before changing
any other file. Do not commit, push, publish, or delete user data.

## Problem

`WorkspaceWindow._refresh_production_ready_button` currently enables **Mark
Production Ready** for any validated layer with at least one render. The shared
readiness policy is stricter: the current render must match the layer revision,
Shot range, alpha recipe, approved validation masks and complete frame/checksum
metadata. The controller additionally checks saved render-file integrity when
promotion is requested. The button can therefore suggest eligibility when the
current render is historical or otherwise metadata-ineligible.

## Requested UI change

- Use `nova_layer.app.maturity.production_ready_blockers(layer, shot=shot)` to
  decide whether the button is enabled for a validated layer. Keep the existing
  **Production Ready** display for an already-promoted layer and preserve the
  current visibility convention unless a focused test establishes a better one.
- Give a disabled button an actionable tooltip or nearby explanation from the
  blocker text; do not make artist approval automatic.
- Do **not** hash every render frame during ordinary UI refresh. The controller's
  `promote_to_production_ready()` remains the final file-integrity gate after the
  artist clicks and confirms. Do not duplicate this validation in UI code.
- Add focused Qt tests for: current eligible render; historical range/version;
  and a changed approved mask. Verify that the button is disabled for stale
  metadata and that confirmation still precedes an eligible promotion.
- Run the focused UI tests and Ruff on touched files. Report exact results and
  any unsupported cases. Do not weaken existing tests or claim render/matte
  quality from UI checks.

Core source references: `app/maturity.py::production_ready_blockers`,
`app/project_controller.py::promote_to_production_ready`, and
`app/render_integrity.py::verify_render_assets`.
