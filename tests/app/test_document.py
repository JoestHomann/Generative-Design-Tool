"""The setup editor without a window."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from gdt_app.document import Document, Item, UnreadableSetup, new_setup, read_setup, square_mesh

EXAMPLES = sorted((Path(__file__).parents[2] / "examples").glob("*.json"))
RECT = {"shape": "rect", "x_mm": 0.0, "y_mm": 0.0, "width_mm": 10.0, "height_mm": 10.0}


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_open_and_save_keeps_every_value(path: Path, tmp_path: Path) -> None:
    document = Document(read_setup(path), path)
    document.save(tmp_path / "copy.json")
    assert json.loads((tmp_path / "copy.json").read_text("utf-8")) == json.loads(
        path.read_text("utf-8"))


def test_unknown_field_is_refused_and_named(tmp_path: Path) -> None:
    file = tmp_path / "setup.json"
    file.write_text(json.dumps({**new_setup(), "gravity": 9.81}), encoding="utf-8")
    with pytest.raises(UnreadableSetup, match="gravity"):
        read_setup(file)


def test_every_edit_can_be_undone_and_redone() -> None:
    document = Document()
    states = [document.setup]
    item = document.add("preserved", RECT)
    states.append(document.setup)
    document.update(item, {"width_mm": 20.0})
    states.append(document.setup)
    document.set_envelope(width_mm=200.0)
    states.append(document.setup)
    document.add_load_case()
    states.append(document.setup)
    document.remove(item)
    states.append(document.setup)
    for state in reversed(states[:-1]):
        document.undo()
        assert document.setup == state
    assert not document.can_undo and not document.modified
    for state in states[1:]:
        document.redo()
        assert document.setup == state


def test_edit_without_effect_is_no_step() -> None:
    document = Document()
    item = document.add("preserved", RECT)
    document.undo()
    document.redo()
    document.update(item, {"width_mm": 10.0})
    document.undo()
    assert not document.can_undo


def test_loads_belong_to_their_load_case() -> None:
    document = Document()
    case = document.add_load_case()
    load = {"type": "point", "x_mm": 0.0, "y_mm": 0.0, "fx_N": 1.0, "fy_N": 0.0}
    item = document.add("load", load, case)
    assert item == Item("load", 0, 1) and item.path == "load_cases[1].loads[0]"
    assert document.item_at_path(item.path) == item
    assert item not in document.items(0) and item in document.items(1)


@pytest.mark.parametrize("width, height, size, expected", [
    (120.0, 60.0, 1.0, (120, 60)),
    (100.0, 30.0, 3.0, (30, 9)),       # 3.33 is nearer than 2.5
    (0.3, 0.1, 0.1, (3, 1)),
    (120.0, 60.0, 500.0, (2, 1)),      # never fewer than the coarsest square mesh
])
def test_mesh_is_always_square(width: float, height: float, size: float,
                               expected: tuple[int, int]) -> None:
    nx, ny = square_mesh(width, height, size)
    assert (nx, ny) == expected
    assert width / nx == pytest.approx(height / ny, rel=1e-9)
