"""The goal "cheapest part from my plate" in the app."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from gdt_app import fabrication_results, results
from gdt_app.document import Document, new_fabrication_setup
from gdt_app.fabrication_panel import ID, PlateDialog
from gdt_app.fabrication_results import PlateCertificate
from gdt_app.window import RESULT, MainWindow
from PySide6.QtCore import Qt
from pytestqt.qtbot import QtBot

from gdt import fabrication

LONG = 120_000  # ms
FRAME = Path(__file__).parents[2] / "examples" / "welded_frame.json"
RECT = {"shape": "rect", "x_mm": 0.0, "y_mm": 0.0, "width_mm": 10.0, "height_mm": 10.0}


@pytest.fixture
def window(qtbot: QtBot, monkeypatch: pytest.MonkeyPatch) -> Iterator[MainWindow]:
    w = MainWindow()
    monkeypatch.setattr(w, "_ask", lambda *a: True)
    monkeypatch.setattr(w, "_warn", lambda title, text: pytest.fail(f"{title}: {text}"))
    qtbot.addWidget(w)
    w.show()
    yield w
    w.close()


@pytest.fixture(scope="module")
def frame() -> dict[str, Any]:
    return fabrication.optimize(FRAME).certificate


def small() -> dict[str, Any]:
    """200 x 100 mm, held on the left, 10 kN down on the right."""
    raw = new_fabrication_setup()
    raw["envelope"].update(width_mm=200.0, height_mm=100.0)
    raw["element_size_mm"] = 10.0
    raw["supports"] = [{"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 100.0,
                        "fix": "xy"}]
    raw["load_cases"][0]["loads"] = [{"type": "edge", "edge": "right", "from_mm": 40.0,
                                      "to_mm": 60.0, "fx_N": 0.0, "fy_N": -10000.0}]
    raw["catalogue"] = {"outline_step_mm": 20.0}
    return raw


def test_changing_the_goal_keeps_the_part_and_its_own_fields() -> None:
    document = Document()
    document.set_envelope(width_mm=400.0, height_mm=200.0)
    document.add("keep_out", RECT)
    document.set("material_budget", 0.3)
    before = document.setup
    document.set_goal(True)
    assert document.fabrication and not fabrication.format_issues(document.setup)
    assert document.setup["envelope"]["width_mm"] == 400.0
    assert document.setup["keep_out_regions"] == [RECT]
    document.set_option("weighting", "labour_EUR_per_h", value=45.0)
    document.set_goal(False)
    assert document.setup == before
    document.set_goal(True)
    assert document.setup["weighting"] == {"labour_EUR_per_h": 45.0}
    for _ in range(4):
        document.undo()
    assert document.setup == before


def test_elements_stay_square_and_fill_the_envelope() -> None:
    document = Document(new_fabrication_setup())
    document.set_envelope(width_mm=333.0, height_mm=77.0)
    assert not [i for i in fabrication.validate(document.setup).issues
                if i.item == "element_size_mm"]


def test_choosing_plates_times_and_prices(qtbot: QtBot, window: MainWindow) -> None:
    w, panel = window, window.setup_panel
    panel.goal_box.setCurrentIndex(1)
    panel.goal_box.activated.emit(1)
    assert w.document.fabrication and panel.fabrication.isVisibleTo(panel)
    assert not panel.budget_box.isVisibleTo(panel)
    assert not panel.case_weight.isVisibleTo(panel)
    own = panel.fabrication
    items = {own.stock_list.item(i).data(ID): own.stock_list.item(i)
             for i in range(own.stock_list.count())}
    assert w.document.setup["stock"] == ["s235-plate-5"]
    items["s235-plate-8"].setCheckState(Qt.CheckState.Checked)
    assert w.document.setup["stock"] == ["s235-plate-5", "s235-plate-8"]

    dialog = PlateDialog({"id": "", "material": {"id": "s355j2"}, "form": "plate",
                          "thickness_mm": 6.0, "price_EUR_per_kg": 1.5}, own.library)
    qtbot.addWidget(dialog)
    dialog.sheet[0].setValue(1000)
    dialog.sheet[1].setValue(500)
    own.put_plate(dialog.value())
    plate = w.document.setup["stock"][-1]
    assert plate["sheet_mm"] == [1000, 500] and "6 mm" in plate["name"]

    assert "Cut" in own.rates_note.text()
    own.rates["cut", "per_unit_min"].setValue(2.5)
    own.available["weld"].click()
    own.wage_box.setValue(40)
    own.widths_edit.setText("20, 30")
    own.widths_edit.editingFinished.emit()
    setup = w.document.setup
    assert setup["processes"] == {"cut": {"per_unit_min": 2.5}, "weld": {"available": False}}
    assert setup["weighting"] == {"labour_EUR_per_h": 40}
    assert setup["catalogue"]["strips"]["widths_mm"] == [20, 30]
    assert "Cut" not in own.rates_note.text()
    assert not fabrication.format_issues(setup)
    own.available["weld"].click()
    assert w.document.setup["processes"]["weld"] == {}


def test_run_check_save(qtbot: QtBot, window: MainWindow, tmp_path: Path) -> None:
    w = window
    file = tmp_path / "setup.json"
    file.write_text(json.dumps(small()), encoding="utf-8")
    w.open_setup(file)
    qtbot.waitUntil(lambda: w.validation is not None, timeout=10_000)
    assert "catalogue" in w.state.text()
    qtbot.mouseClick(w.run_button, Qt.MouseButton.LeftButton)
    assert not w.run_panel.plot.isVisibleTo(w.run_panel)
    qtbot.waitUntil(lambda: w.run is None, timeout=LONG)
    assert w.mode == RESULT and isinstance(w.certificate, PlateCertificate)
    panel = w.result_panel
    assert "catalogue" in panel.title.text()
    w.start_check()
    qtbot.waitUntil(lambda: w.checker is None, timeout=LONG)
    assert "Confirmed" in panel.check_state.text()
    assert w.save_result(tmp_path / "out")
    saved = json.loads((tmp_path / "out" / "certificate.json").read_text("utf-8"))
    assert saved["part"] == json.loads(json.dumps(
        fabrication.optimize(small()).certificate["part"]))
    assert (tmp_path / "out" / "part.svg").exists()


def test_every_gap_is_said_to_be_within_the_catalogue(frame: dict[str, Any]) -> None:
    cert = results.read(frame)
    assert isinstance(cert, PlateCertificate)
    head = fabrication_results.headline(cert)
    assert f"{frame['proof']['gap_percent']:.2f} %" in head.title
    assert "in the catalogue" in head.title and "within the catalogue" in head.verdict
    assert len(cert.shapes) == len(fabrication_results.cutting_list(cert)) == 6
    minutes = sum(float(row[-1]) for row in fabrication_results.work_steps(cert))
    assert minutes == pytest.approx(frame["part"]["minutes"], abs=0.3)
    assert any("*" in row[0] for row in fabrication_results.work_steps(cert))


def test_a_part_that_fails_on_a_finer_mesh_is_marked(frame: dict[str, Any]) -> None:
    data = copy.deepcopy(frame)
    data["checks"]["finer_mesh"] = {"holds": False, "problem": "not held by the supports"}
    cert = results.read(data)
    assert isinstance(cert, PlateCertificate)
    assert "does not meet" in fabrication_results.warnings(cert)[0]


def test_no_part_makes_no_claim(window: MainWindow, tmp_path: Path) -> None:
    raw = small()
    raw["load_cases"][0]["loads"][0]["fy_N"] = -1e6
    file = tmp_path / "certificate.json"
    file.write_text(json.dumps(fabrication.optimize(raw).certificate), encoding="utf-8")
    window.open_certificate(file)
    panel = window.result_panel
    assert panel.title.text() == "No part found"
    assert not panel.check_group.isVisibleTo(panel)
    assert not panel.facts_group.isVisibleTo(panel)


@pytest.mark.parametrize("path", [("proof", "gap_percent"), ("part", "stock"), ("work_steps",),
                                  ("part", "strips"), ("checks", "finer_mesh"), ("catalogue",),
                                  ("setup", "stock"), ("part",)])
def test_damaged_certificate_is_refused(frame: dict[str, Any], path: tuple[str, ...]) -> None:
    data = copy.deepcopy(frame)
    target = data
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    with pytest.raises(results.UnreadableCertificate):
        results.read(data)
