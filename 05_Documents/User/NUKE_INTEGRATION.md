# Nuke Integration

## Status

Draft. Node building is covered by automated tests with a simulated Nuke API.
It has not yet been run inside a licensed Nuke session.

## Audience

Compositor, Pipeline TD, Developer

## What it does

Brings a NOVA Layer Smart Layer export (the folder written by **Export** or
`nova-host-session export`) into Nuke as a ready node tree:

```
Read (NOVA RGBA, straight alpha) ─► Premult ─► Merge (over) ◄─ Read (source plate)
```

- Frame range, padding and QuickTime start frame come from the export `manifest.json`.
- `premultiplied` stays off on the Read because NOVA files store straight alpha.
  A Premult node follows the Read. If a future export is premultiplied, Premult is skipped.
- Missing frames raise an error (`on_error error`). Nothing is silently held or black-filled.
- A **NOVA Layer** tab on the Read records the manifest path and SHA-256, project/shot/layer IDs,
  render version, alpha algorithm and model fingerprint.
- Import re-hashes every exported file against the manifest before creating nodes.

Supported exports: RGBA PNG sequence, RGBA OpenEXR (current render look),
scene-linear OpenEXR, RGBA QuickTime.

## Color

PNG, current-look EXR and QuickTime exports keep the **source RGB values** of the plate
(8-bit). They must be read with the **same colorspace as the plate**, so one setting
(`Source RGB colorspace`, default `sRGB`) applies to both Reads.

- nuke-default config: usually `sRGB`, or `rec709` for video plates.
- OCIO/ACES config: use the config's name for the plate's encoding (for example `Output - Rec.709`).
- Leave it empty to use Nuke's per-file default.

Scene-linear EXR exports use their recorded source colorspace tag. If the tag is
`unspecified`, the EXR is read with Nuke's default (linear).

## Install inside Nuke

1. Find the plug-in folder in your NOVA installation:
   ```bash
   python -c "import nova_layer.host.nuke_plugin as p, os; print(os.path.dirname(p.__file__))"
   ```
2. Add that folder to `NUKE_PATH`, or add this to `~/.nuke/init.py`:
   ```python
   nuke.pluginAddPath("/path/to/nova_layer/host/nuke_plugin")
   ```
3. Restart Nuke. A **NOVA Layer** menu appears in the main menu bar:
   - **Import Smart Layer Export...**: choose `manifest.json`
   - **Import Smart Layer Export over Plate...**: also choose the source plate
   - **Verify Selected NOVA Read**: re-checks the files behind a NOVA Read against their checksums

The plug-in uses only the Python standard library (Python 3.7+, Nuke 13 and later)
and does not need NOVA's dependencies inside Nuke.

## Command line (no Nuke needed)

`nova-nuke-script` writes a `.nk` file for batch or farm setups:

```bash
nova-nuke-script exports/sh010/NOVA_Smart_Layer_1_v0003_png_sequence \
  --plate /plates/sh010.mov --source-colorspace rec709 \
  -o comps/sh010_nova.nk
```

| Option | Meaning |
|---|---|
| `--plate` | Source plate to composite under the Smart Layer |
| `--plate-start-frame` | Movie: Nuke frame of the plate's first frame (default 0, matching NOVA's 0-based source frames). Sequence: frame offset (normally not needed, see below) |
| `--source-colorspace` | Colorspace of the source RGB (default `sRGB`; `''` = Nuke default) |
| `--snippet` | Nodes only, without a Root node, for pasting into an open script |
| `--no-verify` | Skip SHA-256 checks (not recommended) |

Without `-o`, the script is written next to the export as `nova_import.nk`.

## Known limits

- First-run check in Nuke is still pending. Confirm the Merge in a `.nk` from the command line
  has the plate on **B** and NOVA on **A**. The in-Nuke menu wires inputs explicitly by name.
- One Smart Layer per import. Multiple layers are imported one after another.
- Image-sequence plates numbered contiguously (e.g. `plate_0180.exr` …) are exported with
  the plate's own frame numbers (`frame_000180.exr` …, manifest range 180–…; the 0-based
  indices are kept as `index_frame_start`/`index_frame_end`), so the layer and the plate
  line up in Nuke without `--plate-start-frame`. Movie plates and sequences with gaps
  keep 0-based numbering; use `--plate-start-frame` for those.
- Sending corrected mattes from Nuke back into NOVA is not implemented yet.

## Roto shapes (editable Bezier)

`nova-roto-shapes MASK_DIR OUT.json [--frame-offset N]` turns a mask PNG sequence into one animated
Bezier shape with few points (corners, plus a point only where a segment misses the outline by more
than `--tolerance` px; fitted handles). **NOVA Layer → Import NOVA Roto Shapes...** builds a `Roto`
node (`NOVA_Roto`) from it: every point keyed on every frame (`--key-tolerance` drops keys that linear
interpolation reproduces), tangents keyed as offsets, a **NOVA Layer** tab with the algorithm and
settings. Coordinates are Nuke pixels with the origin bottom-left. Status: simulated-API tests only;
not yet run in a licensed Nuke session.

