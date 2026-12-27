"""Checking a setup without running it, and watching a run."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest
from setups import cantilever, tension_bar

from gdt import api, events, fabrication
from gdt.setup import load

EXAMPLES = sorted((Path(__file__).parents[2] / "examples").glob("*.json"))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.stem)
def test_examples_are_solvable(path: Path) -> None:
    from_plate = fabrication.is_fabrication(load(path))
    result = fabrication.validate(path) if from_plate else api.validate(path)
    assert result.solvable and result.readable
    assert (result.no_shape_proof is not None) == (from_plate or path.stem == "bracket")


def test_issue_names_the_item_it_is_about() -> None:
    raw = cantilever()
    raw["supports"].append({"x_mm": 500.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 0.0,
                            "fix": "xy"})
    raw["load_cases"][0]["loads"].append(
        {"type": "point", "x_mm": 900.0, "y_mm": 0.0, "fx_N": 1.0, "fy_N": 0.0})
    result = api.validate(raw)
    assert result.readable and not result.solvable
    assert {i.item for i in result.issues} == {"supports[1]", "load_cases[0].loads[1]"}


def _change(raw: dict[str, Any], path: tuple[str | int, ...], value: Any) -> dict[str, Any]:
    raw = copy.deepcopy(raw)
    target: Any = raw
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    return raw


@pytest.mark.parametrize("path, value, item", [
    (("supports", 0, "x_mm"), "left", "supports[0]"),
    (("supports", 0, "colour"), "red", "supports[0]"),
    (("supports",), 3, "supports"),
    (("load_cases", 0, "loads", 0, "type"), "wind", "load_cases[0].loads[0]"),
    (("load_cases", 0), [], "load_cases[0]"),
    (("material_budget",), float("nan"), "material_budget"),
    (("envelope", "width_mm"), None, "envelope"),
    (("schema_version",), 2, "schema_version"),
])
def test_unreadable_values_are_reported_not_raised(path: tuple[str | int, ...], value: Any,
                                                   item: str) -> None:
    result = api.validate(_change(cantilever(), path, value))
    assert not result.readable
    assert item in {i.item for i in result.issues}


def test_listener_sees_phases_and_designs_and_does_not_change_the_result() -> None:
    seen: list[events.Event] = []

    def listener(event: events.Event) -> None:
        if isinstance(event, events.Design):
            assert event.density.shape == (event.nx * event.ny,)
            assert -1e-9 <= event.density.min() and event.density.max() <= 1 + 1e-9
        seen.append(event)

    watched = api.optimize(cantilever(), listener=listener)
    phases = [e.name for e in seen if isinstance(e, events.Phase)]
    assert phases == ["optimizing", "proof on the mesh", "stress check",
                      "proof against every shape"]
    assert any(isinstance(e, events.Design) for e in seen)
    plain = api.optimize(cantilever())
    assert (plain.design == watched.design).all()
    assert plain.certificate["bounds"] == watched.certificate["bounds"]


def test_listener_is_gone_after_the_run() -> None:
    seen: list[events.Event] = []
    api.optimize(tension_bar(), listener=seen.append)
    count = len(seen)
    api.optimize(tension_bar())
    assert len(seen) == count
