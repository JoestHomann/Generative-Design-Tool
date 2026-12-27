"""What a run is doing: phase, mesh, iterations, compliance and the buttons to end it."""

from __future__ import annotations

import math

from PySide6.QtCore import QElapsedTimer, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PySide6.QtWidgets import (QFormLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget)

LINE = QColor(29, 106, 134)
AXIS = QColor(96, 108, 122)
GUIDE = QColor(221, 226, 231)


def _short(value: float) -> str:
    return f"{value:.0f}" if 100 <= value < 1e6 else f"{value:.3g}"


class CompliancePlot(QWidget):
    """Compliance per iteration on a logarithmic axis. Vertical lines mark a finer mesh."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumHeight(170)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.points: list[tuple[int, float]] = []
        self.meshes: list[int] = []

    def clear(self) -> None:
        self.points, self.meshes = [], []
        self.update()

    def add(self, iteration: int, compliance: float) -> None:
        if compliance > 0 and math.isfinite(compliance):
            self.points.append((iteration, compliance))
            self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setFont(QFont(self.font().family(), 8))
        area = QRectF(self.rect()).adjusted(52, 22, -10, -20)
        painter.setPen(AXIS)
        painter.drawText(QPointF(0, 11), self.tr("Compliance in N mm (lower is stiffer)"))
        if len(self.points) < 2:
            return
        logs = [math.log10(c) for _, c in self.points]
        low, high = min(logs), max(logs)
        high = max(high, low + 0.02)
        last = self.points[-1][0]

        def at(iteration: float, log: float) -> QPointF:
            return QPointF(area.left() + area.width() * iteration / last,
                           area.bottom() - area.height() * (log - low) / (high - low))
        for share in (0.0, 0.5, 1.0):
            log = low + share * (high - low)
            y = at(0, log).y()
            painter.setPen(QPen(GUIDE, 1))
            painter.drawLine(QPointF(area.left(), y), QPointF(area.right(), y))
            painter.setPen(AXIS)
            painter.drawText(QRectF(0, y - 7, 46, 14), Qt.AlignmentFlag.AlignRight
                             | Qt.AlignmentFlag.AlignVCenter, _short(10 ** log))
        painter.setPen(QPen(AXIS, 1, Qt.PenStyle.DotLine))
        for iteration in self.meshes:
            x = at(iteration, low).x()
            painter.drawLine(QPointF(x, area.top()), QPointF(x, area.bottom()))
        painter.setPen(QPen(LINE, 1.8))
        painter.drawPolyline(QPolygonF([at(i, g) for (i, _), g in zip(self.points, logs)]))
        painter.setPen(AXIS)
        painter.drawText(QRectF(area.right() - 120, area.bottom() + 4, 120, 14),
                         Qt.AlignmentFlag.AlignRight, self.tr("iteration {n}").format(n=last))


class RunPanel(QWidget):
    stop = Signal()
    cancel = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.phase = QLabel()
        self.phase.setObjectName("title")
        self.phase.setWordWrap(True)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.mesh, self.iteration, self.elapsed = QLabel("–"), QLabel("–"), QLabel("–")
        self.plot = CompliancePlot()
        self.ruled_out = QLabel("–")
        self.form = form = QFormLayout()
        form.addRow(self.tr("Mesh"), self.mesh)
        self.count_label = QLabel(self.tr("Iteration"))
        form.addRow(self.count_label, self.iteration)
        form.addRow(self.tr("No part below"), self.ruled_out)
        form.addRow(self.tr("Time"), self.elapsed)
        self.stop_button = QPushButton(self.tr("Stop and certify"))
        self.stop_button.setToolTip(self.tr("Ends the search and proves how good the best part "
                                            "so far is"))
        self.stop_button.clicked.connect(self._stop)
        self.cancel_button = QPushButton(self.tr("Cancel"))
        self.cancel_button.setToolTip(self.tr("Ends the run at once and keeps nothing"))
        self.cancel_button.clicked.connect(self.cancel)
        layout.addWidget(self.phase)
        layout.addWidget(self.detail)
        layout.addLayout(form)
        layout.addWidget(self.plot)
        layout.addWidget(self.stop_button)
        layout.addWidget(self.cancel_button)
        layout.addStretch(1)
        self._clock = QElapsedTimer()
        self._tick = QTimer(self)
        self._tick.setInterval(500)
        self._tick.timeout.connect(self._show_time)
        self._last_mesh: tuple[int, int] | None = None
        self.fabrication = False
        self._show_rows()
        self.idle()

    def _show_rows(self) -> None:
        for widget in (self.mesh, self.form.labelForField(self.mesh), self.plot):
            widget.setVisible(not self.fabrication)
        for widget in (self.ruled_out, self.form.labelForField(self.ruled_out)):
            widget.setVisible(self.fabrication)
        self.count_label.setText(self.tr("Tested") if self.fabrication else self.tr("Iteration"))


    def idle(self, title: str = "", detail: str = "") -> None:
        self._tick.stop()
        self.phase.setText(title or self.tr("No run yet"))
        self.detail.setText(detail)
        self.stop_button.setEnabled(False)
        self.cancel_button.setEnabled(False)

    def begin(self, fabrication: bool = False) -> None:
        self.fabrication = fabrication
        self._show_rows()
        self.plot.clear()
        self._last_mesh = None
        for label in (self.mesh, self.iteration, self.ruled_out):
            label.setText("–")
        self.phase.setText(self.tr("Starting"))
        self.detail.setText("")
        self.stop_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self._clock.start()
        self._show_time()
        self._tick.start()

    @property
    def seconds(self) -> float:
        return self._clock.elapsed() / 1000

    def _show_time(self) -> None:
        s = int(self.seconds)
        self.elapsed.setText(f"{s // 60}:{s % 60:02d} min")

    def show_phase(self, name: str) -> None:
        texts = {
            "optimizing": (self.tr("Optimizing"), self.tr(
                "The app starts on a coarse mesh and refines it. Dark is solid.")),
            "proof on the mesh": (self.tr("Proving, step 1 of 2"), self.tr(
                "The part is final. Now the best possible stiffness on this mesh is bounded.")),
            "stress check": (self.tr("Checking stresses"), ""),
            "proof against every shape": (self.tr("Proving, step 2 of 2"), self.tr(
                "The best possible stiffness of any shape is bounded. On fine meshes this takes "
                "minutes.")),
            "one-piece parts": (self.tr("Testing parts in one piece"), self.tr(
                "From the cheapest up, until one is strong enough.")),
            "welded strips": (self.tr("Searching welded frames"), self.tr(
                "Good frames first, then the proof that none is much cheaper.")),
            "finer mesh": (self.tr("Checking the part on a finer mesh"), "")}
        title, detail = texts.get(name, (name, ""))
        self.phase.setText(title)
        self.detail.setText(detail)
        self.stop_button.setEnabled(name in ("optimizing", "one-piece parts",
                                                 "welded strips"))

    def show_progress(self, iteration: int, compliance: float) -> None:
        self.iteration.setText(str(iteration))
        if self.fabrication:
            self.ruled_out.setText(f"{compliance:.2f} €")
        else:
            self.plot.add(iteration, compliance)

    def show_mesh(self, nx: int, ny: int) -> None:
        self.mesh.setText(self.tr("{nx} × {ny} elements").format(nx=nx, ny=ny))
        if self._last_mesh not in (None, (nx, ny)) and self.plot.points:
            self.plot.meshes.append(self.plot.points[-1][0])
        self._last_mesh = (nx, ny)

    def _stop(self) -> None:
        self.stop_button.setEnabled(False)
        self.phase.setText(self.tr("Stopping"))
        self.detail.setText(self.tr("The current iteration finishes first. The proof still has "
                                    "to run after that."))
        self.stop.emit()
