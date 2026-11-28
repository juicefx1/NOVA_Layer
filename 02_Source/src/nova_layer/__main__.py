from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication

from nova_layer.app.inference_runtime import apply_saved_matting_runtime
from nova_layer.ui.main_window import MainWindow, apply_app_theme


def main() -> int:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    apply_saved_matting_runtime()
    app = QApplication(sys.argv)
    apply_app_theme()
    app.setApplicationName("NOVA Layer")
    app.setOrganizationName("Supernova Studios")
    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
