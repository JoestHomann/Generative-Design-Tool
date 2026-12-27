"""Starts the app: gdt-app [SETUP.json]"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import QStandardPaths, Qt
from PySide6.QtWidgets import QApplication

from .window import MainWindow

STYLE = """
QToolBar { spacing: 4px; padding: 6px 8px; border-bottom: 1px solid #cfd6dd; }
QToolBar QToolButton { padding: 6px 18px; border: 0; border-bottom: 2px solid transparent; }
QToolBar QToolButton:checked { font-weight: 600; border-bottom-color: #1d6a86; }
QToolBar QToolButton:hover { background: #e4eaef; }
QPushButton { padding: 6px 12px; }
QPushButton#primary { background: #1d6a86; color: white; border: 0; border-radius: 3px;
                      padding: 7px 18px; font-weight: 600; }
QPushButton#primary:hover { background: #17566d; }
QPushButton#primary:disabled { background: #b8c4cc; color: #f4f6f8; }
QLabel#title { font-size: 17px; font-weight: 600; }
QLabel#muted { color: #5a6775; }
QLabel#good { color: #1f7a45; font-weight: 600; }
QLabel#warn { color: #8a5a00; font-weight: 600; }
QLabel#bad { color: #b3261e; font-weight: 600; }
"""


def prepare(app: QApplication) -> None:
    app.setApplicationName("Generative Design Tool")
    app.setStyle("Fusion")
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)  # the drawing is made for light paper
    app.setStyleSheet(STYLE)


def main() -> int:
    app = QApplication(sys.argv)
    prepare(app)
    data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppDataLocation)
    window = MainWindow(Path(data) / "recovered-setup.json")
    window.show()
    window.offer_recovery()
    if len(app.arguments()) > 1:
        window.open_setup(Path(app.arguments()[1]))
    return app.exec()
