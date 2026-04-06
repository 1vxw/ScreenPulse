from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPoint, QRect, QTimer, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import QApplication, QLabel, QPushButton, QVBoxLayout, QWidget

from ...core.models import Region
from ...utils.paths import get_project_root
from ...utils.platform_utils import set_click_through

if TYPE_CHECKING:
    from .controller import OverlayController

INSTRUCTIONS = ""

class OverlayWindow(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.base_alpha = 0.25
        self.virtual_left = 0
        self.virtual_top = 0
        self.regions: list[Region] = []
        self.current_region: Region | None = None
        self._drag_start: QPoint | None = None
        self.click_through = False
        self.controller: OverlayController | None = None

        self.setWindowTitle("Overlay OCR")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setWindowOpacity(1.0)
        self.fit_to_virtual_screen()
        self.show()
        self.activateWindow()
        self.raise_()
        
        self.click_through = False
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
        set_click_through(self, False)
        QTimer.singleShot(0, lambda: set_click_through(self, self.click_through))

        self.status_text = INSTRUCTIONS

    def fit_to_virtual_screen(self) -> None:
        left = None
        top = None
        right = None
        bottom = None
        for screen in QApplication.screens():
            g = screen.geometry()
            if left is None:
                left = g.left()
                top = g.top()
                right = g.right()
                bottom = g.bottom()
            else:
                left = min(left, g.left())
                top = min(top, g.top())
                right = max(right, g.right())
                bottom = max(bottom, g.bottom())
        if left is None:
            left, top, right, bottom = 0, 0, 1919, 1079
        width = (right - left) + 1
        height = (bottom - top) + 1
        self.virtual_left = left
        self.virtual_top = top
        self.setGeometry(left, top, width, height)
        set_click_through(self, self.click_through)
        self.update()

    def fit_to_regions(self, regions: list[Region], padding: int = 8) -> None:
        if not regions:
            self.fit_to_virtual_screen()
            return
        left = min(r.normalized().x0 for r in regions) - padding
        top = min(r.normalized().y0 for r in regions) - padding
        right = max(r.normalized().x1 for r in regions) + padding
        bottom = max(r.normalized().y1 for r in regions) + padding
        width = max(40, (right - left) + 1)
        height = max(40, (bottom - top) + 1)
        self.virtual_left = left
        self.virtual_top = top
        self.setGeometry(left, top, width, height)
        set_click_through(self, self.click_through)
        self.update()

    def absolute_region(self, region: Region) -> Region:
        n = region.normalized()
        return Region(
            n.x0 + self.virtual_left,
            n.y0 + self.virtual_top,
            n.x1 + self.virtual_left,
            n.y1 + self.virtual_top,
        )

    def local_region(self, region: Region) -> Region:
        n = region.normalized()
        return Region(
            n.x0 - self.virtual_left,
            n.y0 - self.virtual_top,
            n.x1 - self.virtual_left,
            n.y1 - self.virtual_top,
        )

    def paintEvent(self, _event) -> None:
        painter = QPainter(self)

        
        is_live = bool(self.controller is not None and self.controller.live)
        if not is_live:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            painter.fillRect(self.rect(), QColor(0, 0, 0, 40))
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceOver)

        pen = QPen(QColor("lime"))
        pen.setWidth(2)
        painter.setPen(pen)

        for region in self.regions:
            n = self.local_region(region)
            painter.drawRect(QRect(n.x0, n.y0, n.x1 - n.x0, n.y1 - n.y0))

        if self.current_region is not None:
            n = self.current_region.normalized()
            painter.drawRect(QRect(n.x0, n.y0, n.x1 - n.x0, n.y1 - n.y0))

        if self.status_text:
            painter.setPen(QColor("white"))
            painter.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            painter.drawText(QRect(20, 20, self.width() - 40, 100), Qt.AlignmentFlag.AlignLeft, self.status_text)

    def mousePressEvent(self, event) -> None:
        if not self.click_through:
            
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
            set_click_through(self, False)
        if event.button() != Qt.MouseButton.LeftButton or self.click_through:
            return
        p = event.position().toPoint()
        self._drag_start = p
        self.current_region = Region(p.x(), p.y(), p.x(), p.y())
        self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._drag_start is None or self.current_region is None or self.click_through:
            return
        p = event.position().toPoint()
        self.current_region.x1 = p.x()
        self.current_region.y1 = p.y()
        self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag_start is None or self.current_region is None or self.click_through:
            return
        p = event.position().toPoint()
        self.current_region.x1 = p.x()
        self.current_region.y1 = p.y()
        n = self.current_region.normalized()
        if n.width() >= 5 and n.height() >= 5:
            self.regions.append(self.absolute_region(n))
        self.current_region = None
        self._drag_start = None
        self.update()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            QApplication.instance().quit()
            return
        if key == Qt.Key.Key_Backspace:
            if self.regions:
                self.regions.pop()
                self.update()
            return
        if key == Qt.Key.Key_C:
            self.regions.clear()
            self.update()
            return
        if key == Qt.Key.Key_T:
            self.toggle_click_through()
            return
        if self.controller is None:
            return
        if key == Qt.Key.Key_R:
            self.controller.toggle_live()
            return
        if key == Qt.Key.Key_M:
            self.controller.toggle_mode()
            return
        if key == Qt.Key.Key_N:
            self.controller.toggle_numeric_mode()
            return
        if key == Qt.Key.Key_L:
            self.controller.toggle_compact_log()
            return
        if key in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
            self.controller.capture_once()
            return

    def toggle_click_through(self) -> None:
        self.click_through = not self.click_through
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, self.click_through)
        set_click_through(self, self.click_through)
        if self.click_through:
            self.status_text = "Click-through: ON"
        else:
            self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
            set_click_through(self, False)
            self.status_text = "Click-through: OFF"
            self.show()
            self.raise_()
            self.activateWindow()
            self.setFocus()
        self.update()

    def flash_status(self, text: str, ms: int = 1500) -> None:
        self.status_text = text
        self.update()
        QTimer.singleShot(ms, self.reset_status)

    def reset_status(self) -> None:
        self.status_text = INSTRUCTIONS
        self.update()


class ControlPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.controller: OverlayController | None = None
        self.setWindowTitle("Control Panel")
        self.setWindowFlags(Qt.WindowType.WindowStaysOnTopHint | Qt.WindowType.Tool)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self.status = QLabel("Live: OFF | Click-through: OFF")
        self.live_stats = QLabel("Captures: 0 | Last Capture: -")
        self.btn_capture = QPushButton("Capture Once (Enter)")
        self.btn_live = QPushButton("Toggle Live (R)")
        self.btn_mode = QPushButton("Toggle Mode (M)")
        self.btn_numeric = QPushButton("Toggle Numeric (N)")
        self.btn_compact = QPushButton("Toggle Compact Log (L)")
        self.btn_click = QPushButton("Toggle Click-through (T)")
        self.btn_clear = QPushButton("Clear Regions (C)")
        self.btn_quit = QPushButton("Quit (Esc)")

        layout = QVBoxLayout()
        layout.addWidget(self.status)
        layout.addWidget(self.live_stats)
        layout.addWidget(self.btn_capture)
        layout.addWidget(self.btn_live)
        layout.addWidget(self.btn_mode)
        layout.addWidget(self.btn_numeric)
        layout.addWidget(self.btn_compact)
        layout.addWidget(self.btn_click)
        layout.addWidget(self.btn_clear)
        layout.addWidget(self.btn_quit)
        self.setLayout(layout)

        self.btn_capture.clicked.connect(self._on_capture)
        self.btn_live.clicked.connect(self._on_live)
        self.btn_mode.clicked.connect(self._on_mode)
        self.btn_numeric.clicked.connect(self._on_numeric)
        self.btn_compact.clicked.connect(self._on_compact)
        self.btn_click.clicked.connect(self._on_click)
        self.btn_clear.clicked.connect(self._on_clear)
        self.btn_quit.clicked.connect(QApplication.instance().quit)

        self.resize(300, 200)

    def refresh(self) -> None:
        if self.controller is None:
            self.status.setText("Live: OFF | Click-through: OFF")
            self.live_stats.setText("Logs: 0 | Last log: -")
            return
        live = "ON" if self.controller.live else "OFF"
        click = "ON" if self.controller.overlay.click_through else "OFF"
        mode = "Realtime" if self.controller.realtime_mode else "Stable"
        numeric = "ON" if self.controller.numeric_mode else "OFF"
        compact = "ON" if self.controller.compact_log else "OFF"
        self.status.setText(f"Live: {live} | Mode: {mode} | Numeric: {numeric} | Click-through: {click}")
        last_log = self.controller.last_log_time or "-"
        log_path = get_project_root() / "overlay.log"
        self.live_stats.setText(
            f"Logs: {self.controller.log_count} | Last log: {last_log} | File: {log_path.name} | Compact: {compact}"
        )

    def _on_capture(self) -> None:
        if self.controller is not None:
            self.controller.capture_once()

    def _on_live(self) -> None:
        if self.controller is not None:
            self.controller.toggle_live()

    def _on_click(self) -> None:
        if self.controller is not None:
            self.controller.toggle_click_through()

    def _on_mode(self) -> None:
        if self.controller is not None:
            self.controller.toggle_mode()

    def _on_numeric(self) -> None:
        if self.controller is not None:
            self.controller.toggle_numeric_mode()

    def _on_compact(self) -> None:
        if self.controller is not None:
            self.controller.toggle_compact_log()

    def _on_clear(self) -> None:
        if self.controller is not None:
            self.controller.clear_regions()

    def keyPressEvent(self, event) -> None:
        if self.controller is None:
            return
        key = event.key()
        if key == Qt.Key.Key_R:
            self.controller.toggle_live()
            return
        if key == Qt.Key.Key_M:
            self.controller.toggle_mode()
            return
        if key == Qt.Key.Key_N:
            self.controller.toggle_numeric_mode()
            return
        if key == Qt.Key.Key_L:
            self.controller.toggle_compact_log()
            return
        if key in (Qt.Key.Key_Enter, Qt.Key.Key_Return):
            self.controller.capture_once()
            return
        if key == Qt.Key.Key_C:
            self.controller.clear_regions()
            return
        if key == Qt.Key.Key_T:
            self.controller.toggle_click_through()
            return
        if key in (Qt.Key.Key_Q, Qt.Key.Key_Escape):
            QApplication.instance().quit()
            return
        super().keyPressEvent(event)
