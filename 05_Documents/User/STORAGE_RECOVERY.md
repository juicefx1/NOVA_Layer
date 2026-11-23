# Preserved storage recovery

NOVA Layer normally removes abandoned save and render-staging directories after a
grace period. If another process changes a directory while cleanup is running,
NOVA Layer keeps the directory and records why. Preservation is intentional: the
remaining files may belong to another save or may be the only copy of interrupted
work.

## Lifecycle states

| State | Meaning | Action |
|---|---|---|
| `retryable` | A valid lease marker remains. | Leave it in place; a later cleanup may retry. |
| `empty` | A recognizable retirement is empty. | Leave it in place; NOVA Layer may safely reseed and remove it. |
| `preserved_conflict` | Cleanup observed data it could not prove it owned. | Review the directory and copy needed files to a separate recovery location. |
| `preserved_nonempty` | A markerless retirement contains payload files. | Review and recover the payload manually. |
| `preserved_authority` | Cleanup authority was deliberately retired after a persistence failure. | Preserve it until an operator has reviewed the surrounding save. |
| `unsafe` | The path changed, could not be inspected, or contains a link/special entry. | Inspect it manually; do not ask automatic cleanup to follow it. |

When a project save, Object Workflow save, backup cleanup, or render-staging
cleanup preserves a recognized directory, the application log includes the path,
typed state, recommended action, and explanation.

Completed render folders may contain an inert lease marker left by an earlier
crash-safe publication. NOVA Layer removes it only after the grace period when the
name is exact, its schema-versioned contents are valid, it has one filesystem link,
and its advisory lock can be acquired. Recent, active, malformed, linked, or
unreadable marker candidates remain untouched.

A render deletion also leaves a canonical lease marker until its manifest update
and physical cleanup complete. After a crash, NOVA Layer removes that render folder
only when the authoritative manifest no longer references anything inside it and
the exact inactive marker can be claimed. The schema-1 marker must also declare a
recognized `render_publish` or `render_deletion` purpose with valid PID, timestamp,
and token fields. An unreferenced `renders/vNNNN` folder without this typed
authority is preserved for manual review.

Object Workflow uses the same fail-closed rule with its own marker purposes:
`object_workflow_save_publish` for an unpublished save tree,
`object_workflow_recovery_publish` for a backup being restored, and
`object_workflow_backup_deletion` for a retired backup. A temporary directory,
recovered package, or backup tombstone is acted on only when its exact role is
authorized. A purpose-free legacy marker or a marker from another subsystem is
reported as `preserved_authority` and left untouched. Ordinary `.nova` packages
without a marker are unaffected.

The main project store uses a separate purpose namespace:
`project_save_publish` for a pending `.nova` save,
`project_recovery_publish` for an interrupted backup restore, and
`project_backup_deletion` for a backup being retired. A valid backup is first
moved to an exact `.nova.backup.<uuid>.tombstone` name and only then removed through
its marker-held directory handle. If the marker is active, untyped, malformed, or
belongs to another role, NOVA Layer preserves the complete backup or tombstone for
review. It does not treat that directory as disposable merely because its pathname
resembles a NOVA temporary or backup.

Main-project and Object Workflow maintenance are also bound to the parent directory
that was opened when the operation began. Their forward publication moves and
cleanup decisions remain relative to that pinned directory. If the visible folder
or a package name is replaced while a save, load, or cleanup is running, NOVA Layer
stops rather than following the replacement, and it does not report a swapped final
package as a successful commit. The foreign package or recovery temporary is
preserved. If a backup replacement was already moved to a tombstone before the
mismatch became observable, NOVA Layer first returns that exact replacement to the
`.backup` name without overwriting another entry, then reports the failed save.

## Recovery procedure

1. Close every NOVA Layer window or process that could be using the affected
   project.
2. Copy the complete preserved directory to a separate recovery location. Keep the
   original until the copy has been checked.
3. Inspect its manifest and asset files together. Do not merge individual files
   into a working `.nova` package unless their references and versions agree.
4. Open the authoritative project normally and confirm its visible content before
   removing any preserved directory.
5. Remove the preserved copy only after the recovered files are no longer needed.

NOVA Layer does not automatically merge a preserved retirement into a project.
Choosing between two conflicting save trees is an artist or operator decision.

If Restore or Discard reports an error, retry that recovery action before making
more project changes. NOVA Layer retains the state you selected, and while the
journal still exists it blocks ordinary saves so an older in-memory snapshot
cannot overwrite the pending choice. A Discard whose file removal became visible
but whose durability check failed keeps the committed project selected even if the
journal is already absent.

This protection also covers the narrow moment between checking for a recovery
journal and publishing a new save. If another NOVA process creates a journal in
that interval, an ordinary application or headless-host save stops without
replacing it and rolls back the unsaved in-memory edit. Restore reuses a journal
only after confirming that its exact file and contents still match the recovery
choice. After a successful save, cleanup first moves the journal to a unique
quarantine name and removes it only when its identity belongs to that transaction.
A last-moment replacement is restored to the normal journal name. If another
journal appears before it can be restored, both files are preserved for review.
