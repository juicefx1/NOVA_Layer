# macOS Development Launcher

Development-only Finder/Dock launcher for the **current checkout**. It is not a standalone release, PyInstaller bundle, or signed installer.

## Create

From the repository root:

```bash
./tools/macos/create_dev_app.sh ~/Desktop
```

Default destination is `~/Desktop` (does not require `/Applications` admin rights).

## Launch

Double-click **NOVA Layer.app**, or:

```bash
open ~/Desktop/"NOVA Layer.app"
```

The app runs `02_Source/.venv/bin/nova-layer` with working directory `02_Source`. It does not `source .venv/bin/activate` and does not depend on `~/.zshrc` / Homebrew PATH.

## Recreate after moving the repository

The generated `.app` records the checkout path at create time. If you move this tree, run `create_dev_app.sh` again.

## Logs

`~/Library/Logs/NOVA Layer/nova-layer-launcher.log`

## Not included

- Official icon (none in-repo; macOS generic app icon)
- Code signing / notarization / DMG
- Bundled Python, models, or wheels
