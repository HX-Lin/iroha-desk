from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

WORKBENCH_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = WORKBENCH_ROOT.parent
if str(WORKBENCH_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKBENCH_ROOT))

from PySide6 import QtCore, QtWidgets

from iroha_workbench.client import StudioClient
from iroha_workbench.main_window import IrohaWorkbenchWindow
from iroha_workbench.theme import apply_theme


class WorkbenchUITest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)

    def test_all_tabs_render_and_probe_interactions(self) -> None:
        client = StudioClient(workspace_root=REPO_ROOT)
        win = IrohaWorkbenchWindow(client=client)
        win.show()

        # Wait briefly for background workers to populate UI
        for _ in range(30):
            self.app.processEvents()
            QtCore.QThread.msleep(40)

        out_dir = Path("/tmp/iroha-workbench-verify")
        out_dir.mkdir(parents=True, exist_ok=True)

        for idx, name in enumerate(["overview", "tts", "jepa", "probe"]):
            win.switch_page(idx)
            for _ in range(5):
                self.app.processEvents()
                QtCore.QThread.msleep(20)
            pix = win.grab()
            self.assertGreaterEqual(pix.width(), 1200)
            self.assertGreaterEqual(pix.height(), 800)
            pix.save(str(out_dir / f"{name}.png"))

        # Test probe dropdown & modality chip interactions
        pp = win.probe_page
        pp.cb_proj.setCurrentIndex(1)  # Cosine PCA
        pp.cb_matrix.setCurrentIndex(1)  # Paired Cosine
        pp.cb_regime.setCurrentIndex(1)  # Audio Speech
        pp.cb_step.setCurrentIndex(2)  # ODE Step 1
        self.app.processEvents()
        for btn in pp._chips.values():
            btn.setChecked(False)
            self.app.processEvents()
            btn.setChecked(True)
            self.app.processEvents()

        # Save final probe screenshot after interactions
        pp.cb_regime.setCurrentIndex(0)
        pp.cb_proj.setCurrentIndex(0)
        pp.cb_matrix.setCurrentIndex(0)
        pp.cb_step.setCurrentIndex(0)
        self.app.processEvents()
        win.grab().save(str(out_dir / "probe_final.png"))
        win.close()


if __name__ == "__main__":
    unittest.main()
