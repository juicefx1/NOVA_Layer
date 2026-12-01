"""Nuke menu registration for NOVA Layer. Loaded automatically from NUKE_PATH."""

import nova_nuke
import nova_roto
import nuke

_menu = nuke.menu("Nuke").addMenu("NOVA Layer")
_menu.addCommand(
    "Import Smart Layer Export...",
    nova_nuke.import_export_interactive,
)
_menu.addCommand(
    "Import Smart Layer Export over Plate...",
    lambda: nova_nuke.import_export_interactive(with_plate=True),
)
_menu.addCommand(
    "Verify Selected NOVA Read",
    nova_nuke.verify_selected_interactive,
)
_menu.addCommand(
    "Import NOVA Roto Shapes...",
    nova_roto.import_shapes_interactive,
)
