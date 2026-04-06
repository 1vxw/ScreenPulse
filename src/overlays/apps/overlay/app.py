import sys

from PyQt6.QtWidgets import QApplication

from .controller import OverlayController
from ...utils.platform_utils import apply_dpi_awareness
from .ui import ControlPanel, OverlayWindow

def main() -> None:
    apply_dpi_awareness()
    app = QApplication(sys.argv)
    overlay = OverlayWindow()
    panel = ControlPanel()
    controller = OverlayController(overlay, panel)
    panel.controller = controller
    panel.refresh()
    panel.show()
    panel.activateWindow()
    panel.setFocus()
    overlay.show()
    overlay.raise_()
    overlay.activateWindow()
    panel.raise_()
    panel.activateWindow()
    sys.exit(app.exec())
