from __future__ import annotations

import argparse
import json
from pathlib import Path
from uuid import UUID

from nova_layer.export.smart_layer import ExportFormat
from nova_layer.host.adapters import AfterEffectsHostAdapter, NukeHostAdapter
from nova_layer.host.session import HOST_API_VERSION, HeadlessHostSession, HostSessionError
from nova_layer.host.snapshot_export import inspect_layer_snapshot
from nova_layer.host.vfx_delivery import inspect_vfx_delivery


def _print(payload: object) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Headless NOVA host session for DCC and automation integrations."
    )
    parser.add_argument("project", type=Path, help="Path to a .nova project package")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("status", help="Print a JSON status snapshot")
    subparsers.add_parser(
        "list-render-targets", help="List all shot/layer IDs without running render preflight",
    )
    render_list = subparsers.add_parser(
        "list-renders", help="List registered renders for an explicit shot/layer target",
    )
    render_list.add_argument("--shot-id", type=UUID, required=True)
    render_list.add_argument("--layer-id", type=UUID, required=True)
    subparsers.add_parser("validate-media", help="Re-check the linked source media")
    preflight = subparsers.add_parser(
        "render-preflight", help="Check a selected render target without rendering or saving",
    )
    preflight.add_argument("--shot-id", type=UUID, required=True)
    preflight.add_argument("--layer-id", type=UUID, required=True)
    preflight.add_argument(
        "--verify-masks", action="store_true",
        help="Decode every referenced PNG mask and verify source dimensions (slower)",
    )
    preview = subparsers.add_parser(
        "preview-frame", help="Compute one source-RGB8 preview into a new external PNG",
    )
    preview.add_argument("--shot-id", type=UUID, required=True)
    preview.add_argument("--layer-id", type=UUID, required=True)
    preview.add_argument("--frame", type=int, required=True)
    preview.add_argument("--output", type=Path, required=True)
    clip = subparsers.add_parser(
        "render-clip", help="Render and register a full-range Smart Layer clip",
    )
    clip.add_argument("--shot-id", type=UUID, required=True)
    clip.add_argument("--layer-id", type=UUID, required=True)
    clip.add_argument("--operation-id", type=UUID)
    clip.add_argument("--expected-revision")
    snapshot = subparsers.add_parser(
        "export-snapshot", help="Export one editable Layer and its assets as a new bundle",
    )
    snapshot.add_argument("--shot-id", type=UUID, required=True)
    snapshot.add_argument("--layer-id", type=UUID, required=True)
    snapshot.add_argument("--output", type=Path, required=True)
    subparsers.add_parser(
        "inspect-snapshot", help="Verify a Layer snapshot bundle without importing it",
    )
    delivery = subparsers.add_parser(
        "inspect-vfx-delivery", help="Describe verified RGBA frames for NOVA VFX integration",
    )
    delivery.add_argument("--render-version", type=int)
    import_preflight = subparsers.add_parser(
        "snapshot-import-preflight", help="Check an incoming snapshot against this project",
    )
    import_preflight.add_argument("--input", type=Path, required=True)
    snapshot_import = subparsers.add_parser(
        "import-snapshot", help="Apply a conflict-free returned Layer snapshot",
    )
    snapshot_import.add_argument("--input", type=Path, required=True)
    subparsers.add_parser(
        "promote-production-ready",
        help="Promote a validated Smart Layer with renders to production_ready",
    )
    subparsers.add_parser("menu-nuke", help="Print the Nuke adapter menu skeleton")
    subparsers.add_parser("menu-ae", help="Print the After Effects adapter menu skeleton")

    relink_parser = subparsers.add_parser("relink", help="Relink source media")
    relink_parser.add_argument("media", type=Path)
    relink_parser.add_argument(
        "--accept-changed",
        action="store_true",
        help="Allow a replacement whose fingerprint differs from the original",
    )

    export_parser = subparsers.add_parser(
        "export-render", help="Export a Smart Layer render through the host session"
    )
    export_parser.add_argument("--output", type=Path, required=True)
    export_parser.add_argument("--version", type=int, default=None)
    export_parser.add_argument("--shot-id", type=UUID)
    export_parser.add_argument("--layer-id", type=UUID)
    export_parser.add_argument(
        "--format",
        choices=[item.value for item in ExportFormat],
        default=ExportFormat.PNG_SEQUENCE.value,
    )

    args = parser.parse_args()
    if args.command == "menu-nuke":
        _print(NukeHostAdapter().install_menu())
        return 0
    if args.command == "menu-ae":
        _print(AfterEffectsHostAdapter().install_menu())
        return 0
    if args.command == "inspect-snapshot":
        try:
            _print(inspect_layer_snapshot(args.project))
            return 0
        except (OSError, ValueError, RuntimeError) as exc:
            _print({"error": str(exc)})
            return 1
    if args.command == "inspect-vfx-delivery":
        try:
            _print(inspect_vfx_delivery(args.project, render_version=args.render_version))
            return 0
        except (OSError, ValueError, RuntimeError) as exc:
            _print({"error": str(exc)})
            return 1

    try:
        with HeadlessHostSession() as session:
            session.open_project(args.project)
            if args.command == "status":
                _print(session.status())
                return 0
            if args.command == "list-render-targets":
                _print(session.list_render_targets())
                return 0
            if args.command == "list-renders":
                _print({
                    "host_api_version": HOST_API_VERSION, "shot_id": str(args.shot_id),
                    "layer_id": str(args.layer_id),
                    "renders": session.list_renders(
                        shot_id=args.shot_id, layer_id=args.layer_id,
                    ),
                })
                return 0
            if args.command == "preview-frame":
                _print(session.export_frame_preview(
                    args.output, shot_id=args.shot_id, layer_id=args.layer_id,
                    frame_number=args.frame,
                ))
                return 0
            if args.command == "render-clip":
                _print(session.render_clip(
                    shot_id=args.shot_id, layer_id=args.layer_id,
                    operation_id=args.operation_id,
                    expected_project_revision=args.expected_revision,
                ))
                return 0
            if args.command == "export-snapshot":
                _print(session.export_snapshot(
                    args.output, shot_id=args.shot_id, layer_id=args.layer_id,
                ))
                return 0
            if args.command == "snapshot-import-preflight":
                report = session.snapshot_import_preflight(args.input)
                _print(report)
                return 0 if report["ready"] else 2
            if args.command == "import-snapshot":
                _print(session.import_snapshot(args.input))
                return 0
            if args.command == "render-preflight":
                report = session.render_preflight(
                    shot_id=args.shot_id, layer_id=args.layer_id, verify_masks=args.verify_masks,
                )
                _print(report)
                return 0 if report["ready"] else 2
            if args.command == "validate-media":
                _print(session.validate_media_link())
                return 0
            if args.command == "relink":
                _print(session.relink_media(args.media, accept_changed=args.accept_changed))
                return 0
            if args.command == "promote-production-ready":
                _print(session.promote_production_ready())
                return 0
            if args.command == "export-render":
                _print(
                    session.export_render(
                        args.output,
                        version=args.version,
                        format=args.format,
                        shot_id=args.shot_id,
                        layer_id=args.layer_id,
                    )
                )
                return 0
    except HostSessionError as exc:
        _print({"error": str(exc)})
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
