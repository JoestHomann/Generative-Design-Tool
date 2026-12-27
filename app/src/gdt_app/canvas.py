"""Drawing of the part: envelope, regions, supports, loads and the design. In the setup mode the
user draws and moves items with the mouse. All lengths are mm with y up, as in the setup file."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (QBrush, QColor, QFont, QImage, QKeyEvent, QMouseEvent, QPainter,
                           QPainterPath, QPaintEvent, QPen, QPolygonF, QResizeEvent, QWheelEvent)
from PySide6.QtWidgets import QWidget

from gdt.fabrication.report import Shape

from .document import Document, Item, Kind, Setup, element_size

BACKGROUND = QColor(236, 239, 242)
PAPER = QColor(255, 255, 255)
GRID = QColor(231, 235, 239)
INK = QColor(24, 33, 43)
MUTED = QColor(96, 108, 122)
PIECE = QColor(166, 181, 195)  # light enough for the loads on top
PRESERVED = QColor(29, 106, 134)
KEEP_OUT = QColor(190, 82, 92)
SUPPORT = QColor(70, 82, 97)
LOAD = QColor(210, 70, 27)
SELECTED = QColor(20, 110, 220)

GRAB = 9          # px
ARROW = 46        # px
EDGE_REACH = 24   # px: a support drawn from this close to an edge lies on it
MARGIN = 58       # px around the envelope when it is fitted
SELECT = "select"
TOOLS = (SELECT, "preserved", "keep_out", "keep_out_circle", "support", "edge_load", "point_load")
DEFAULT_FORCE = -1000.0


def edge_line(load: dict[str, Any], width: float, height: float
              ) -> tuple[tuple[float, float], tuple[float, float]]:
    a, b = load["from_mm"], load["to_mm"]
    return {"left": ((0.0, a), (0.0, b)), "right": ((width, a), (width, b)),
            "bottom": ((a, 0.0), (b, 0.0)), "top": ((a, height), (b, height))}[load["edge"]]


@dataclass
class _Drag:
    start: tuple[float, float]              # mm, snapped
    item: Item | None = None                # None while drawing a new one
    handle: int | None = None               # None moves the whole item
    original: dict[str, Any] | None = None
    value: dict[str, Any] | None = None     # what releasing the mouse would give
    kind: Kind = "preserved"


class Canvas(QWidget):
    selected = Signal(object)  # Item or None
    tool_used = Signal()       # a new item was drawn

    def __init__(self, document: Document, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(420, 300)
        self.document = document
        self.editable = True
        self.tool = SELECT
        self.case = 0
        self.selection: Item | None = None
        self._shown: Setup | None = None  # a setup other than the document's
        self._image: QImage | None = None
        self._pieces: list[Shape] = []
        self._drag: _Drag | None = None
        self._pan: QPointF | None = None
        self._scale = 1.0
        self._origin = QPointF()          # px position of the envelope's lower left corner
        self._fitted = True

    # ------------------------------------------------------------ what is shown

    @property
    def setup(self) -> Setup:
        return self._shown if self._shown is not None else self.document.setup

    def _size(self) -> tuple[float, float, float]:
        """Width and height of the envelope and the element size."""
        env = self.setup["envelope"]
        width, height = float(env["width_mm"]), float(env["height_mm"])
        return width, height, element_size(self.setup)

    def show_setup(self) -> None:
        """Show and edit the document."""
        self._shown, self._image, self._pieces = None, None, []
        self.refresh()

    def show_design(self, setup: Setup, grey: NDArray[np.uint8] | None) -> None:
        """Show a design (0 empty, 255 solid, bottom row first) on top of a fixed setup."""
        self._shown = setup
        self._image, self._pieces = None, []
        if grey is not None:
            ink = np.array([INK.red(), INK.green(), INK.blue()], dtype=np.uint16)
            share = grey[::-1, :, None].astype(np.uint16)
            rgb = np.ascontiguousarray((255 - (255 - ink) * share // 255).astype(np.uint8))
            rows, columns = grey.shape
            self._image = QImage(rgb.tobytes(), columns, rows, 3 * columns,
                                 QImage.Format.Format_RGB888).copy()
        self.refresh()

    def show_pieces(self, setup: Setup, pieces: list[Shape]) -> None:
        """Show a part made of plates on top of a fixed setup."""
        self._shown, self._image, self._pieces = setup, None, pieces
        self.refresh()

    def refresh(self) -> None:
        if self.selection is not None and not self.document.exists(self.selection):
            self.select(None)
        if self.case >= len(self.setup["load_cases"]):
            self.case = 0
        if self._fitted:
            self.fit()
        self.update()

    def set_tool(self, tool: str) -> None:
        self.tool = tool
        self._drag = None
        self.setCursor(Qt.CursorShape.ArrowCursor if tool == SELECT
                       else Qt.CursorShape.CrossCursor)
        self.update()

    def set_case(self, case: int) -> None:
        self.case = case
        if self.selection is not None and self.selection.kind == "load" \
                and self.selection.case != case:
            self.select(None)
        self.update()

    def select(self, item: Item | None) -> None:
        if item is not None and item.kind == "load":
            self.case = item.case
        if item != self.selection:
            self.selection = item
            self.selected.emit(item)
        self.update()

    # ------------------------------------------------------------ view

    def fit(self) -> None:
        width, height, _ = self._size()
        if width <= 0 or height <= 0:
            return
        self._scale = max(1e-6, min((self.width() - 2 * MARGIN) / width,
                                    (self.height() - 2 * MARGIN) / height))
        self._origin = QPointF((self.width() - width * self._scale) / 2,
                               (self.height() + height * self._scale) / 2)
        self._fitted = True
        self.update()

    def zoom(self, factor: float, at: QPointF | None = None) -> None:
        at = at or QPointF(self.width() / 2, self.height() / 2)
        factor = min(max(self._scale * factor, 1e-3), 1e4) / self._scale
        self._origin = at + (self._origin - at) * factor
        self._scale *= factor
        self._fitted = False
        self.update()

    def to_px(self, x: float, y: float) -> QPointF:
        return QPointF(self._origin.x() + x * self._scale, self._origin.y() - y * self._scale)

    def to_mm(self, p: QPointF) -> tuple[float, float]:
        return ((p.x() - self._origin.x()) / self._scale, (self._origin.y() - p.y()) / self._scale)

    def _snap(self, value: float, limit: float) -> float:
        """To the nearest element border inside the envelope."""
        h = self._size()[2]
        return round(min(max(round(value / h) * h, 0.0), limit), 9)

    def _snapped(self, p: QPointF) -> tuple[float, float]:
        width, height, _ = self._size()
        x, y = self.to_mm(p)
        return self._snap(x, width), self._snap(y, height)

    def _nearest_edge(self, x: float, y: float) -> tuple[str, float]:
        width, height, _ = self._size()
        return min((("left", abs(x)), ("right", abs(width - x)), ("bottom", abs(y)),
                    ("top", abs(height - y))), key=lambda e: e[1])

    def resizeEvent(self, event: QResizeEvent) -> None:
        if self._fitted:
            self.fit()

    # ------------------------------------------------------------ geometry of the items

    def _value(self, item: Item) -> dict[str, Any]:
        if self._drag is not None and self._drag.item == item and self._drag.value is not None:
            return self._drag.value
        return self.document.get(item)

    def _handles(self, item: Item) -> list[QPointF]:
        v = self._value(item)
        width, height, _ = self._size()
        if item.kind == "load":
            if v["type"] == "point":
                return []
            return [self.to_px(*p) for p in edge_line(v, width, height)]
        if v.get("shape") == "circle":
            return [self.to_px(v["cx_mm"] + v["r_mm"], v["cy_mm"])]
        x, y, w, h = v["x_mm"], v["y_mm"], v["width_mm"], v["height_mm"]
        return [self.to_px(*p) for p in ((x, y), (x + w, y), (x + w, y + h), (x, y + h))]

    def _shape(self, v: dict[str, Any]) -> QRectF:
        """Bounding box in px of a rectangle or circle."""
        if v.get("shape") == "circle":
            r = v["r_mm"] * self._scale
            c = self.to_px(v["cx_mm"], v["cy_mm"])
            return QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)
        return QRectF(self.to_px(v["x_mm"], v["y_mm"] + v["height_mm"]),
                      self.to_px(v["x_mm"] + v["width_mm"], v["y_mm"]))

    def _hit(self, item: Item, p: QPointF) -> bool:
        v = self._value(item)
        if item.kind != "load":
            box = self._shape(v)
            if v.get("shape") == "circle":
                d = p - box.center()
                return math.hypot(d.x(), d.y()) <= max(box.width() / 2 + 2, GRAB)
            grab = GRAB if item.kind == "support" else 2
            return box.adjusted(-grab, -grab, grab, grab).contains(p)
        if v["type"] == "point":
            a = b = self.to_px(v["x_mm"], v["y_mm"])
        else:
            a, b = self._handles(item)
        tail = self._tail(v)
        middle = (a + b) / 2
        return min(_distance(p, a, b), _distance(p, middle, middle + tail)) <= GRAB

    def item_at(self, p: QPointF) -> Item | None:
        order: dict[Kind, int] = {"load": 0, "support": 1, "keep_out": 2, "preserved": 3}
        items = sorted(self.document.items(self.case), key=lambda i: (order[i.kind], -i.index))
        return next((i for i in items if self._hit(i, p)), None)

    @staticmethod
    def _tail(load: dict[str, Any]) -> QPointF:
        """From the arrow's tip to its tail, in px."""
        size = math.hypot(load["fx_N"], load["fy_N"])
        if size == 0:
            return QPointF(0, 0)
        return QPointF(-load["fx_N"] / size * ARROW, load["fy_N"] / size * ARROW)

    # ------------------------------------------------------------ mouse and keys

    def mousePressEvent(self, event: QMouseEvent) -> None:
        p = event.position()
        if event.button() in (Qt.MouseButton.MiddleButton, Qt.MouseButton.RightButton):
            self._pan = p
            return
        if event.button() != Qt.MouseButton.LeftButton or not self.editable:
            return
        start = self._snapped(p)
        if self.tool != SELECT:
            kind: Kind = {"keep_out_circle": "keep_out", "edge_load": "load",
                          "point_load": "load"}.get(self.tool, self.tool)  # type: ignore[assignment]
            self._drag = _Drag(start, kind=kind)
            self._drag.value = self._drawn(p)
            self.update()
            return
        if self.selection is not None:
            for k, handle in enumerate(self._handles(self.selection)):
                if math.hypot(handle.x() - p.x(), handle.y() - p.y()) <= GRAB:
                    self._begin(self.selection, start, k)
                    return
        hit = self.item_at(p)
        self.select(hit)
        if hit is not None:
            self._begin(hit, start, None)

    def _begin(self, item: Item, start: tuple[float, float], handle: int | None) -> None:
        self._drag = _Drag(start, item, handle, dict(self.document.get(item)), kind=item.kind)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        p = event.position()
        if self._pan is not None:
            self._origin += p - self._pan
            self._pan = p
            self._fitted = False
            self.update()
        elif self._drag is not None:
            self._drag.value = self._drawn(p) if self._drag.item is None else self._moved(p)
            self.update()
        elif self.editable and self.tool == SELECT:
            self.setCursor(Qt.CursorShape.ArrowCursor if self.item_at(p) is None
                           else Qt.CursorShape.SizeAllCursor)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        self._pan = None
        drag, self._drag = self._drag, None
        if drag is None or drag.value is None:
            return
        if drag.item is not None:
            self.document.update(drag.item, drag.value)
        elif self._big_enough(drag.value):
            item = self.document.add(drag.kind, drag.value, self.case)
            self.select(item)
            self.tool_used.emit()
        self.update()

    def _big_enough(self, v: dict[str, Any]) -> bool:
        if "shape" in v:
            return bool(v["r_mm"] > 0 if v["shape"] == "circle"
                        else v["width_mm"] > 0 and v["height_mm"] > 0)
        return bool(v["to_mm"] > v["from_mm"]) if v.get("type") == "edge" else True

    def _drawn(self, p: QPointF) -> dict[str, Any]:
        """The new item for a drag from the start to p."""
        assert self._drag is not None
        width, height, h = self._size()
        (x0, y0), (x1, y1) = self._drag.start, self._snapped(p)
        rect = {"x_mm": min(x0, x1), "y_mm": min(y0, y1),
                "width_mm": round(abs(x1 - x0), 9), "height_mm": round(abs(y1 - y0), 9)}
        if self.tool in ("preserved", "keep_out"):
            return {"shape": "rect", **rect}
        if self.tool == "keep_out_circle":
            r = round(math.hypot(x1 - x0, y1 - y0) / h) * h
            return {"shape": "circle", "cx_mm": x0, "cy_mm": y0, "r_mm": round(r, 9)}
        if self.tool == "point_load":
            return {"type": "point", "x_mm": x1, "y_mm": y1, "fx_N": 0.0, "fy_N": DEFAULT_FORCE}
        edge, distance = self._nearest_edge(x0, y0)
        upright = edge in ("left", "right")
        if self.tool == "edge_load":
            a, b = (y0, y1) if upright else (x0, x1)
            return {"type": "edge", "edge": edge, "from_mm": min(a, b), "to_mm": max(a, b),
                    "fx_N": 0.0, "fy_N": DEFAULT_FORCE}
        if distance * self._scale <= EDGE_REACH:
            # In a corner the support follows the direction of the drag.
            corner = [e for e, d in (("left", x0), ("right", width - x0), ("bottom", y0),
                                     ("top", height - y0)) if d * self._scale <= EDGE_REACH]
            drag_up = abs(y1 - y0) >= abs(x1 - x0)
            edge = next((e for e in corner if (e in ("left", "right")) == drag_up), edge)
            if edge in ("left", "right"):
                rect.update(x_mm=0.0 if edge == "left" else width, width_mm=0.0)
            else:
                rect.update(y_mm=0.0 if edge == "bottom" else height, height_mm=0.0)
        return {**rect, "fix": "xy"}

    def _moved(self, p: QPointF) -> dict[str, Any]:
        """The dragged item with its new position or size."""
        drag = self._drag
        assert drag is not None and drag.original is not None
        width, height, _ = self._size()
        x, y = self._snapped(p)
        dx, dy = x - drag.start[0], y - drag.start[1]
        v = dict(drag.original)
        if dx == 0 and dy == 0:
            return v
        if v.get("type") == "edge":
            upright = v["edge"] in ("left", "right")
            limit, at, shift = (height, y, dy) if upright else (width, x, dx)
            ends = [v["from_mm"], v["to_mm"]]
            if drag.handle is None:
                shift = min(max(shift, -ends[0]), limit - ends[1])
                ends = [ends[0] + shift, ends[1] + shift]
            else:
                ends[drag.handle] = at
            if ends[0] != ends[1]:
                v.update(from_mm=round(min(ends), 9), to_mm=round(max(ends), 9))
        elif v.get("type") == "point":
            v.update(x_mm=x, y_mm=y)
        elif v.get("shape") == "circle":
            if drag.handle is None:
                v.update(cx_mm=round(v["cx_mm"] + dx, 9), cy_mm=round(v["cy_mm"] + dy, 9))
            else:
                r = self._snap(math.hypot(x - v["cx_mm"], y - v["cy_mm"]), max(width, height))
                v["r_mm"] = r or v["r_mm"]
        elif drag.handle is None:
            dx = min(max(dx, -v["x_mm"]), max(width - v["x_mm"] - v["width_mm"], 0.0))
            dy = min(max(dy, -v["y_mm"]), max(height - v["y_mm"] - v["height_mm"], 0.0))
            v.update(x_mm=round(v["x_mm"] + dx, 9), y_mm=round(v["y_mm"] + dy, 9))
        else:
            # The corner opposite to the handle stays. A support drawn as a line stays a line.
            for axis, side, at, far in (("x_mm", "width_mm", x, drag.handle in (1, 2)),
                                        ("y_mm", "height_mm", y, drag.handle in (2, 3))):
                if drag.kind == "support" and v[side] == 0:
                    continue
                fixed = v[axis] if far else v[axis] + v[side]
                if at != fixed:
                    v.update({axis: round(min(at, fixed), 9), side: round(abs(at - fixed), 9)})
        return v

    def wheelEvent(self, event: QWheelEvent) -> None:
        self.zoom(1.0015 ** event.angleDelta().y(), event.position())

    def keyPressEvent(self, event: QKeyEvent) -> None:
        key = event.key()
        steps = {Qt.Key.Key_Left: (-1, 0), Qt.Key.Key_Right: (1, 0), Qt.Key.Key_Up: (0, 1),
                 Qt.Key.Key_Down: (0, -1)}
        if key == Qt.Key.Key_Escape:
            self._drag = None
            self.tool_used.emit()  # back to the selection tool
            self.select(None)
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.delete_selection()
        elif self.editable and self.selection and key in steps:
            h = self._size()[2]
            step = steps[Qt.Key(key)]
            self._begin(self.selection, (0.0, 0.0), None)
            assert self._drag is not None
            v = self._nudged(self._drag.original or {}, step[0] * h, step[1] * h)
            self._drag = None
            self.document.update(self.selection, v)
        else:
            super().keyPressEvent(event)

    def delete_selection(self) -> None:
        if self.editable and self.selection is not None:
            item = self.selection
            self.select(None)
            self.document.remove(item)

    def _nudged(self, v: dict[str, Any], dx: float, dy: float) -> dict[str, Any]:
        width, height, _ = self._size()
        v = dict(v)
        if v.get("type") == "edge":
            upright = v["edge"] in ("left", "right")
            limit, shift = (height, dy) if upright else (width, dx)
            if 0 <= v["from_mm"] + shift and v["to_mm"] + shift <= limit + 1e-9:
                v.update(from_mm=round(v["from_mm"] + shift, 9), to_mm=round(v["to_mm"] + shift, 9))
            return v
        for key, shift, side, limit in (("x_mm", dx, "width_mm", width),
                                        ("y_mm", dy, "height_mm", height),
                                        ("cx_mm", dx, "", width), ("cy_mm", dy, "", height)):
            if key in v and 0 <= v[key] + shift + 1e-9 \
                    and v[key] + v.get(side, 0.0) + shift <= limit + 1e-9:
                v[key] = round(v[key] + shift, 9)
        return v

    # ------------------------------------------------------------ painting

    def paintEvent(self, event: QPaintEvent) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.fillRect(self.rect(), BACKGROUND)
        width, height, h = self._size()
        paper = QRectF(self.to_px(0, height), self.to_px(width, 0))
        painter.fillRect(paper, PAPER)
        if self._image is not None:
            smooth = self._image.width() > paper.width()
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, smooth)
            painter.drawImage(paper, self._image)
        elif not self._pieces and h * self._scale >= 5:
            self._paint_grid(painter, paper, h)
        self._paint_pieces(painter)
        self._paint_rulers(painter, paper, width, height)
        painter.setPen(QPen(INK, 1.4))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(paper)

        if self._shown is None:
            values = [(i, self._value(i)) for i in self.document.items(self.case)]
        else:
            shown = Document(self._shown)
            values = [(i, shown.get(i)) for i in shown.items()]
        for kind in ("preserved", "keep_out", "support", "load"):
            for item, v in values:
                if item.kind == kind:
                    chosen = self._shown is None and item == self.selection
                    self._paint_item(painter, item.kind, v, chosen)
        if self._drag is not None and self._drag.item is None and self._drag.value is not None:
            self._paint_item(painter, self._drag.kind, self._drag.value, True)
        if self.selection is not None and self._shown is None and self.editable:
            painter.setPen(QPen(SELECTED, 1.5))
            painter.setBrush(PAPER)
            for q in self._handles(self.selection):
                painter.drawRect(QRectF(q.x() - 4, q.y() - 4, 8, 8))

    def _paint_pieces(self, painter: QPainter) -> None:
        painter.setPen(QPen(INK, 1.2))
        painter.setBrush(PIECE)
        for piece in self._pieces:
            path = QPainterPath()  # leaves out the inner outlines
            for ring in piece.rings:
                path.addPolygon(QPolygonF([self.to_px(x, y) for x, y in ring]))
                path.closeSubpath()
            painter.drawPath(path)
        painter.setPen(INK)
        painter.setFont(QFont(self.font().family(), 10, QFont.Weight.Bold))
        for piece in self._pieces:
            middle = self.to_px(*piece.middle)
            painter.drawText(QRectF(middle.x() - 20, middle.y() - 10, 40, 20),
                             Qt.AlignmentFlag.AlignCenter, piece.label)

    def _paint_grid(self, painter: QPainter, paper: QRectF, h: float) -> None:
        visible = paper.intersected(QRectF(self.rect()))
        painter.setPen(QPen(GRID, 1))
        step = h * self._scale
        k = math.ceil((visible.left() - paper.left()) / step)
        while (x := paper.left() + k * step) <= visible.right():
            painter.drawLine(QPointF(x, visible.top()), QPointF(x, visible.bottom()))
            k += 1
        k = math.ceil((paper.bottom() - visible.bottom()) / step)
        while (y := paper.bottom() - k * step) >= visible.top():
            painter.drawLine(QPointF(visible.left(), y), QPointF(visible.right(), y))
            k += 1

    def _paint_rulers(self, painter: QPainter, paper: QRectF, width: float,
                      height: float) -> None:
        painter.setPen(MUTED)
        painter.setFont(QFont(self.font().family(), 8))
        spacing = _round_step(64 / self._scale)
        step = spacing * self._scale
        first = max(0, math.floor(-paper.left() / step))
        last = min(int(width / spacing + 1e-9), math.ceil((self.width() - paper.left()) / step))
        for k in range(first, last + 1):
            x = paper.left() + k * step
            painter.drawLine(QPointF(x, paper.bottom()), QPointF(x, paper.bottom() + 5))
            painter.drawText(QRectF(x - 30, paper.bottom() + 16, 60, 14),
                             Qt.AlignmentFlag.AlignCenter, f"{k * spacing:g}")
        first = max(0, math.floor((paper.bottom() - self.height()) / step))
        last = min(int(height / spacing + 1e-9), math.ceil(paper.bottom() / step))
        for k in range(first, last + 1):
            y = paper.bottom() - k * step
            painter.drawLine(QPointF(paper.left() - 5, y), QPointF(paper.left(), y))
            painter.drawText(QRectF(paper.left() - 58, y - 7, 42, 14),
                             Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                             f"{k * spacing:g}")
        painter.drawText(QRectF(paper.right() - 60, paper.bottom() + 32, 60, 14),
                         Qt.AlignmentFlag.AlignRight, "mm")

    def _paint_item(self, painter: QPainter, kind: Kind, v: dict[str, Any],
                    chosen: bool) -> None:
        if kind == "load":
            self._paint_load(painter, v, chosen)
            return
        box = self._shape(v)
        colour = {"preserved": PRESERVED, "keep_out": KEEP_OUT, "support": SUPPORT}[kind]
        pen = QPen(SELECTED if chosen else colour, 2 if chosen else 1.3)
        painter.setPen(pen)
        if kind == "support":
            painter.setBrush(QBrush(colour, Qt.BrushStyle.BDiagPattern))
            band = box.adjusted(-5, -5, 5, 5)
            painter.drawRect(band)
            painter.setPen(colour)
            painter.setFont(QFont(self.font().family(), 8, QFont.Weight.Bold))
            painter.drawText(QPointF(band.left(), band.top() - 4), v["fix"])
            return
        fill = QColor(colour)
        fill.setAlpha(45 if self._image is not None or self._pieces else 70)
        painter.setBrush(fill)
        if v["shape"] == "circle":
            painter.drawEllipse(box)
        else:
            painter.drawRect(box)

    def _paint_load(self, painter: QPainter, v: dict[str, Any], chosen: bool) -> None:
        width, height, _ = self._size()
        colour = SELECTED if chosen else LOAD
        painter.setPen(QPen(colour, 2))
        painter.setBrush(colour)
        tail = self._tail(v)
        if v["type"] == "point":
            tips = [self.to_px(v["x_mm"], v["y_mm"])]
            painter.drawEllipse(tips[0], 3.5, 3.5)
        else:
            a, b = (self.to_px(*p) for p in edge_line(v, width, height))
            painter.setPen(QPen(colour, 4))
            painter.drawLine(a, b)
            painter.setPen(QPen(colour, 2))
            length = math.hypot(b.x() - a.x(), b.y() - a.y())
            tips = [a, (a + b) / 2, b] if length > 36 else [(a + b) / 2]
        size = math.hypot(v["fx_N"], v["fy_N"])
        if size == 0:
            return
        back = tail / ARROW
        side = QPointF(-back.y(), back.x())
        for tip in tips:
            painter.drawLine(tip + back * 6, tip + tail)
            painter.drawPolygon(QPolygonF([tip, tip + back * 10 + side * 4.5,
                                           tip + back * 10 - side * 4.5]))
        at = tips[len(tips) // 2] + tail
        painter.setFont(QFont(self.font().family(), 9, QFont.Weight.Bold))
        left = tail.x() < -1 or at.x() + 90 > self.width()
        painter.drawText(QRectF(at.x() - (126 if left else -6), at.y() - 9, 120, 18),
                         Qt.AlignmentFlag.AlignVCenter | (Qt.AlignmentFlag.AlignRight if left
                                                          else Qt.AlignmentFlag.AlignLeft),
                         f"{size:g} N")


def _distance(p: QPointF, a: QPointF, b: QPointF) -> float:
    """From p to the line segment a to b."""
    d, q = b - a, p - a
    length = d.x() ** 2 + d.y() ** 2
    t = 0.0 if length == 0 else min(max((q.x() * d.x() + q.y() * d.y()) / length, 0.0), 1.0)
    return math.hypot(q.x() - t * d.x(), q.y() - t * d.y())


def _round_step(least: float) -> float:
    """The smallest of 1, 2, 5, 10, 20, ... (times any power of ten) that is at least this."""
    base = 10.0 ** math.floor(math.log10(least))
    return next(f * base for f in (1.0, 2.0, 5.0, 10.0) if f * base >= least * (1 - 1e-9))
