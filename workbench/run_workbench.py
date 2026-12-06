#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from PySide6 import QtWidgets

from iroha_workbench.client import StudioClient
from iroha_workbench.main_window import IrohaWorkbenchWindow
from iroha_workbench.theme import apply_theme


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    apply_theme(app)
    client = StudioClient(workspace_root=ROOT.parent)
    win = IrohaWorkbenchWindow(client=client)
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
