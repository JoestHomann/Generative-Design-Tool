"""The whole app, used with mouse and keyboard."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from gdt_app.canvas import Canvas
from gdt_app.document import Item, read_setup
from gdt_app.window import RESULT, RUN, SETUP, MainWindow
from PySide6.QtCore import QPoint, Qt
from pytestqt.qtbot import QtBot
from setups import cantilever

from gdt import api

LONG = 120_000  # ms
LEFT = Qt.MouseButton.LeftButton
BRACKET = Path(__file__).parents[2] / "examples" / "bracket.json"


@pytest.fixture
def window(qtbot: QtBot, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
           ) -> Iterator[MainWindow]:
    w = MainWindow(tmp_path / "data" / "recovered.json")
    monkeypatch.setattr(w, "_ask", lambda *a: True)
    monkeypatch.setattr(w, "_warn", lambda title, text: pytest.fail(f"{title}: {text}"))
    qtbot.addWidget(w)
    w.show()
    yield w
    w.close()


def _px(canvas: Canvas, x: float, y: float) -> QPoint:
    return canvas.to_px(x, y).toPoint()


def _drag(qtbot: QtBot, w: MainWindow, a: tuple[float, float], b: tuple[float, float],
          tool: str | None = None) -> None:
    if tool:
        qtbot.mouseClick(w.tool_buttons[tool], LEFT)
    qtbot.mousePress(w.canvas, LEFT, pos=_px(w.canvas, *a))
    qtbot.mouseMove(w.canvas, _px(w.canvas, *b))
    qtbot.mouseRelease(w.canvas, LEFT, pos=_px(w.canvas, *b))


def _ready(qtbot: QtBot, w: MainWindow) -> None:
    qtbot.waitUntil(lambda: w.validation is not None, timeout=10_000)


def test_bracket_can_be_built_from_an_empty_window(qtbot: QtBot, window: MainWindow) -> None:
    w, panel = window, window.setup_panel
    wanted = read_setup(BRACKET)
    _ready(qtbot, w)
    assert not w.run_button.isEnabled() and w.problems.count() == 2
    for box, value in ((panel.width_box, 180), (panel.height_box, 90), (panel.thickness_box, 4),
                       (panel.element_box, 2), (panel.budget_box, 35), (panel.member_box, 4)):
        box.setValue(value)
    panel.material_box.setCurrentIndex(panel.material_box.findData("ti-6al-4v"))
    panel.material_box.activated.emit(panel.material_box.currentIndex())

    def exact(**values: float) -> None:
        for key, value in values.items():
            panel._item_boxes[key].setValue(value)  # type: ignore[union-attr]

    _drag(qtbot, w, (0, 0), (14, 14), "preserved")
    exact(width_mm=15, height_mm=15)
    _drag(qtbot, w, (0, 76), (14, 90), "preserved")
    exact(y_mm=75, width_mm=15, height_mm=15)
    _drag(qtbot, w, (166, 38), (180, 52), "preserved")
    exact(x_mm=165, y_mm=37.5, width_mm=15, height_mm=15)
    _drag(qtbot, w, (90, 46), (100, 46), "keep_out_circle")
    exact(cy_mm=45, r_mm=11.25)
    _drag(qtbot, w, (0, 0), (0, 14), "support")
    exact(height_mm=15)
    _drag(qtbot, w, (0, 76), (0, 90), "support")
    exact(y_mm=75, height_mm=15)
    qtbot.mouseClick(w.tool_buttons["point_load"], LEFT)
    qtbot.mouseClick(w.canvas, LEFT, pos=_px(w.canvas, 180, 44))
    exact(y_mm=45, fy_N=-3000)
    panel.case_name.setText("down")
    panel.case_name.editingFinished.emit()
    qtbot.mouseClick(panel.add_case, LEFT)
    panel.case_name.setText("outward")
    panel.case_name.editingFinished.emit()
    panel.case_weight.setValue(0.5)
    qtbot.mouseClick(w.tool_buttons["point_load"], LEFT)
    qtbot.mouseClick(w.canvas, LEFT, pos=_px(w.canvas, 180, 44))
    exact(y_mm=45, fx_N=2000, fy_N=0)

    built = copy.deepcopy(w.document.setup)
    wanted.pop("settings")  # the same as the defaults
    assert built == wanted
    _ready(qtbot, w)
    assert w.run_button.isEnabled() and "without the proof" in w.state.text()


def test_move_resize_nudge_delete_undo(qtbot: QtBot, window: MainWindow) -> None:
    w = window
    _drag(qtbot, w, (10, 10), (30, 30), "preserved")
    item = Item("preserved", 0)
    assert w.canvas.selection == item and w.canvas.tool == "select"
    _drag(qtbot, w, (20, 20), (25, 22))
    value = w.document.get(item)
    assert (value["x_mm"], value["y_mm"], value["width_mm"]) == (15, 12, 20)
    _drag(qtbot, w, (35, 32), (45, 40))
    value = w.document.get(item)
    assert (value["x_mm"], value["width_mm"], value["height_mm"]) == (15, 30, 28)
    qtbot.keyClick(w.canvas, Qt.Key.Key_Left)
    assert w.document.get(item)["x_mm"] == 14
    _drag(qtbot, w, (20, 20), (-300, 20))  # cannot leave the envelope
    assert w.document.get(item)["x_mm"] == 0
    qtbot.keyClick(w.canvas, Qt.Key.Key_Delete)
    assert not w.document.items() and w.canvas.selection is None
    w.undo_action.trigger()
    assert w.document.get(item)["x_mm"] == 0


def test_click_alone_changes_nothing(qtbot: QtBot, window: MainWindow) -> None:
    w = window
    w.open_setup(BRACKET)  # its regions do not lie on element borders
    for x, y in ((90, 45), (7, 7), (180, 45), (0, 80), (101.25, 45)):
        qtbot.mouseClick(w.canvas, LEFT, pos=_px(w.canvas, x, y))
        assert w.canvas.selection is not None, (x, y)
    assert not w.document.modified


def test_edge_load_slides_along_its_edge(qtbot: QtBot, window: MainWindow) -> None:
    w = window
    _drag(qtbot, w, (120, 20), (120, 30), "edge_load")
    item = Item("load", 0)
    assert w.document.get(item)["edge"] == "right"
    _drag(qtbot, w, (120, 25), (100, 500))
    assert (w.document.get(item)["from_mm"], w.document.get(item)["to_mm"]) == (50, 60)


def test_clicking_a_problem_selects_its_item(qtbot: QtBot, window: MainWindow) -> None:
    w = window
    _drag(qtbot, w, (0, 0), (0, 60), "support")
    _drag(qtbot, w, (120, 20), (120, 30), "edge_load")
    _drag(qtbot, w, (110, 10), (120, 40), "keep_out")
    w.canvas.select(None)
    _ready(qtbot, w)
    entry = w.problems.item(0)
    assert "keep-out" in entry.text()
    w.problems.itemClicked.emit(entry)
    assert w.canvas.selection == Item("load", 0)


def test_run_check_save(qtbot: QtBot, window: MainWindow, tmp_path: Path) -> None:
    w = window
    file = tmp_path / "setup.json"
    file.write_text(json.dumps(cantilever()), encoding="utf-8")
    w.open_setup(file)
    _ready(qtbot, w)
    qtbot.mouseClick(w.run_button, LEFT)
    assert w.mode == RUN and not w.setup_panel.isEnabled() and not w.run_button.isEnabled()
    w.show_mode(SETUP)
    assert not w.canvas.editable
    qtbot.waitUntil(lambda: w.certificate is not None, timeout=LONG)
    assert w.mode == RESULT and w.setup_panel.isEnabled()
    panel = w.result_panel
    assert "Not yet" in panel.check_state.text() and "%" not in panel.title.text()
    qtbot.mouseClick(panel.check_button, LEFT)
    qtbot.waitUntil(lambda: w.checker is None, timeout=LONG)
    assert "Confirmed" in panel.check_state.text()
    assert w.save_result(tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "certificate.json").read_text("utf-8"))
    assert saved["bounds"] == api.optimize(cantilever()).certificate["bounds"]
    assert not panel.outdated.isVisible()
    w.document.set("material_budget", 0.3)
    assert panel.outdated.isVisibleTo(panel)


def test_tampered_certificate_fails_the_check(qtbot: QtBot, window: MainWindow,
                                              tmp_path: Path) -> None:
    w = window
    cert: dict[str, Any] = api.optimize(cantilever()).certificate
    cert["bounds"]["lower_bound_Nmm"] *= 1.05
    file = tmp_path / "foreign.json"
    file.write_text(json.dumps(cert), encoding="utf-8")
    w.open_certificate(file)
    assert w.mode == RESULT and "foreign.json" in w.result_panel.source.text()
    w.start_check()
    qtbot.waitUntil(lambda: w.checker is None, timeout=LONG)
    assert "Do not rely" in w.result_panel.check_state.text()


def test_unsaved_setup_survives_a_crash(qtbot: QtBot, window: MainWindow,
                                        monkeypatch: pytest.MonkeyPatch) -> None:
    w = window
    _drag(qtbot, w, (10, 10), (30, 30), "preserved")
    assert w.recovery is not None
    qtbot.waitUntil(w.recovery.exists, timeout=5000)
    again = MainWindow(w.recovery)
    qtbot.addWidget(again)
    monkeypatch.setattr(again, "_ask", lambda *a: True)
    again.offer_recovery()
    assert again.document.setup == w.document.setup and again.document.modified
    again.close()
    assert not w.recovery.exists()
