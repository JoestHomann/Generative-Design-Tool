"""Fabrication mode: cheapest part from plate, its work steps, and the independent check."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gdt_check
from gdt import cli, materials
from gdt.fabrication import catalogue, optimize, parse, search, validate
from gdt.fabrication.plate import Buckling
from gdt.setup import SetupError

REPO = Path(__file__).resolve().parents[2]
LIBRARY = REPO / "data" / "materials.json"
E, NU = 210e3, 0.3


def bracket(force: float = 10000.0, **changes: Any) -> dict[str, Any]:
    """200 x 100 mm, left edge held, downward load on the right edge, hole in the middle."""
    return {
        "schema_version": 2, "mode": "fabrication",
        "envelope": {"width_mm": 200.0, "height_mm": 100.0, "max_depth_mm": 20.0},
        "element_size_mm": 10.0, "stock": ["s235-plate-5"],
        "keep_out_regions": [{"shape": "circle", "cx_mm": 100.0, "cy_mm": 50.0, "r_mm": 12.0}],
        "supports": [{"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 100.0, "fix": "xy"}],
        "load_cases": [{"name": "down", "loads": [
            {"type": "edge", "edge": "right", "from_mm": 40.0, "to_mm": 60.0,
             "fx_N": 0.0, "fy_N": -force}]}],
        "catalogue": {"outline_step_mm": 20.0},
        **changes,
    }


@pytest.fixture(scope="module")
def light() -> dict[str, Any]:
    return optimize(bracket()).certificate


@pytest.fixture(scope="module")
def heavy() -> dict[str, Any]:
    return optimize(bracket(force=30000.0)).certificate


def plate_factor(nx: int, ny: int, h: float, stress: tuple[float, float, float],
                 held: Any) -> float:
    node = np.arange((nx + 1) * (ny + 1))
    fixed = held(node % (nx + 1), node // (nx + 1))
    s = np.tile(np.array(stress), (nx * ny, 1))
    return Buckling(nx, ny, h, E, NU, fixed.ravel()).factor(np.ones(nx * ny), [s])


@pytest.mark.parametrize("stress, coefficient", [((-1.0, 0.0, 0.0), 4.0), ((0.0, 0.0, 1.0), 9.34)])
def test_square_plate_buckles_at_the_textbook_load(stress: Any, coefficient: float) -> None:
    """Simply supported on all edges, thickness 1: k pi^2 E / (12 (1 - nu^2) b^2)."""
    n, b = 16, 100.0

    def held(i: Any, j: Any) -> Any:
        edge = (i == 0) | (i == n) | (j == 0) | (j == n)
        return np.stack([edge, np.zeros_like(edge), np.zeros_like(edge)], axis=1)

    exact = coefficient * np.pi ** 2 * E / (12 * (1 - NU ** 2) * b ** 2)
    assert plate_factor(n, n, b / n, stress, held) == pytest.approx(exact, rel=0.02)


def test_tension_does_not_buckle_and_a_loose_plate_is_unsafe() -> None:
    def edge(i: Any, j: Any) -> Any:
        return np.stack([i == 0, i == 0, i == 0], axis=1)

    def hinge(i: Any, j: Any) -> Any:
        return np.stack([i == 0, i < 0, i < 0], axis=1)

    assert plate_factor(8, 4, 10.0, (1.0, 0.0, 0.0), edge) == np.inf
    assert plate_factor(8, 4, 10.0, (-1.0, 0.0, 0.0), hinge) == 0.0


def test_narrow_cantilever_tips_sideways_at_the_textbook_load() -> None:
    """Prandtl: P = 4.013 sqrt(E I_z G I_t) / L^2 for a thin strip with an end load."""
    raw = bracket(force=1.0, keep_out_regions=[],
                  envelope={"width_mm": 400.0, "height_mm": 40.0, "max_depth_mm": 20.0},
                  element_size_mm=5.0, catalogue={"outline_step_mm": 40.0})
    raw["load_cases"][0]["loads"][0].update(from_mm=0.0, to_mm=40.0)
    setup = parse(raw, materials.load_library())
    analyser = search.Analyser(setup, setup.geometry)
    a = analyser.membrane(catalogue.build(setup).pieces[0])
    bending, torsion = E * 40 / 12, E / (2 * (1 + NU)) * 40 / 3
    assert analyser.add_buckling(a) == pytest.approx(
        4.013 * np.sqrt(bending * torsion) / 400 ** 2, rel=0.05)


@pytest.mark.parametrize("force", [10000.0, 30000.0])
def test_result_is_the_best_of_all_parts(force: float) -> None:
    raw = bracket(force=force)
    setup = parse(raw, materials.load_library())
    cat = catalogue.build(setup)
    time, mass = catalogue.labour_and_mass(setup, cat)
    cost = time * 65 / 60 + 2.3 * mass
    finder = search.Search(setup, cat)
    holding = [cost[i, k] for i in range(cost.shape[0]) for k in range(cost.shape[1])
               if finder.reject(i, k) is None]
    assert optimize(raw).certificate["part"]["cost_EUR"] == pytest.approx(min(holding), rel=1e-12)


def test_depth_is_a_multiple_of_the_plate(light: dict[str, Any], heavy: dict[str, Any]) -> None:
    for cert in (light, heavy):
        assert cert["part"]["depth_mm"] == 5.0 * cert["part"]["layers"]
    assert heavy["part"]["layers"] > light["part"]["layers"]


def test_work_steps_follow_the_rates(heavy: dict[str, Any]) -> None:
    part = heavy["part"]
    n = part["layers"]
    rings = [part["outer_mm"], *part["cut_outs_mm"]]
    lengths = [sum(np.hypot(*(np.subtract(a, b))) for a, b in zip(r, r[1:] + r[:1]))
               for r in rings]
    edge = n * sum(lengths) / 1000
    weld = (n - 1) * 0.3 * lengths[0] / 1000
    want = {"cut": 3.0 * n + 1.4 * edge, "deburr": 1.0 * n + 0.4 * edge, "tack": n - 1.0,
            "weld": 3.81 * weld}
    assert {s["process"]: s["minutes"] for s in heavy["work_steps"]} == pytest.approx(want)
    assert part["minutes"] == pytest.approx(sum(want.values()))
    assert part["cost_EUR"] == pytest.approx(part["minutes"] * 65 / 60
                                               + 2.3 * part["material_kg"])


def test_without_welding_there_is_one_layer() -> None:
    cert = optimize(bracket(force=20000.0, stock=["s235-plate-5", "s235-plate-10"],
                            processes={"weld": {"available": False}})).certificate
    assert cert["part"]["layers"] == 1
    assert "weld" not in {s["process"] for s in cert["work_steps"]}
    assert gdt_check.check(cert, material_library=LIBRARY).passed


def test_deflection_limit_is_kept(light: dict[str, Any]) -> None:
    limit = 0.6 * light["checks"]["deflection_mm"]
    cert = optimize(bracket(requirements={"max_deflection_mm": limit})).certificate
    assert cert["checks"]["deflection_mm"] <= limit
    assert cert["part"]["cost_EUR"] > light["part"]["cost_EUR"]
    assert gdt_check.check(cert, material_library=LIBRARY).passed


def test_weighting_moves_the_result() -> None:
    cert = optimize(bracket(stock=["s235-plate-3", "s235-plate-5"])).certificate
    best = {a["label"]: a for a in cert["alternatives"]}
    assert best["least labour, one piece"]["minutes"] <= cert["part"]["minutes"]
    assert best["least material, one piece"]["material_kg"] <= cert["part"]["material_kg"]


def test_checker_confirms(light: dict[str, Any], heavy: dict[str, Any]) -> None:
    for cert in (light, heavy):
        report = gdt_check.check(json.loads(json.dumps(cert)), material_library=LIBRARY)
        assert report.passed, report.summary()


def test_early_stop_gives_an_honest_gap() -> None:
    cert = optimize(bracket(force=30000.0, catalogue={
        "outline_step_mm": 20.0, "max_analyses": 5})).certificate
    assert cert["proof"]["status"] == "certified" and cert["proof"]["gap"] > 0
    report = gdt_check.check(cert, material_library=LIBRARY)
    assert report.passed, report.summary()


def _too_dear(c: dict[str, Any]) -> None:
    for k in ("cost_EUR", "lower_bound_EUR"):
        c["proof"][k] *= 1.5


def _claims_better_bound(c: dict[str, Any]) -> None:
    c["proof"]["lower_bound_EUR"] *= 0.9


def _hides_work(c: dict[str, Any]) -> None:
    c["work_steps"][0]["minutes"] = 0.1


def _thinner(c: dict[str, Any]) -> None:
    c["part"]["layers"] = 1


def _stronger(c: dict[str, Any]) -> None:
    c["stock"][0]["material"]["allowables"]["yield_MPa"] = 900.0


def _lower_safety(c: dict[str, Any]) -> None:
    c["requirements"]["factor_of_safety"] = 1.0


def _buckling(c: dict[str, Any]) -> None:
    c["checks"]["buckling_factor"] *= 1.01


@pytest.mark.parametrize("tamper", [_too_dear, _claims_better_bound, _hides_work, _thinner,
                                    _stronger, _lower_safety, _buckling])
def test_checker_rejects_a_changed_certificate(heavy: dict[str, Any], tamper: Any) -> None:
    cert = copy.deepcopy(heavy)
    tamper(cert)
    assert not gdt_check.check(cert, material_library=LIBRARY).passed


def test_checker_finds_a_skipped_cheaper_part(light: dict[str, Any]) -> None:
    """A dearer part presented as the best one."""
    raw = bracket()
    setup = parse(raw, materials.load_library())
    cat = catalogue.build(setup)
    time, mass = catalogue.labour_and_mass(setup, cat)
    finder = search.Search(setup, cat)
    other = finder.run(np.where(time + 2 * mass > light["part"]["cost_EUR"] * 1.1,
                                time + 2 * mass, np.inf), 10 ** 6)
    assert other.best is not None
    cert = copy.deepcopy(light)
    cert["proof"]["cost_EUR"] = cert["proof"]["lower_bound_EUR"] = other.value
    report = gdt_check.check(cert, material_library=LIBRARY)
    assert not next(c for c in report.checks if c.name == "cheaper parts").passed


def test_no_part_found_makes_no_claim() -> None:
    cert = optimize(bracket(force=1e6)).certificate
    assert cert["proof"]["status"] == "no part found" and "part" not in cert
    assert not gdt_check.check(cert).passed


@pytest.mark.parametrize("change, message", [
    ({"stock": ["wood"]}, "unknown stock 'wood'"),
    ({"stock": []}, "at least one entry"),
    ({"element_size_mm": 7.0}, "multiples of 7 mm"),
    ({"processes": {"laser": {}}}, "unknown process"),
    ({"processes": {"cut": {"available": False}}}, "without cutting"),
    ({"processes": {"cut": {"per_unit_min": -1}}}, "processes.cut.per_unit_min"),
    ({"requirements": {"factor_of_safety": 0.5}}, "at least 1"),
    ({"material_budget": 0.5}, "unknown field"),
    ({"supports": []}, "at least one support"),
    ({"stock": [{"id": "a", "material": {"id": "s235jr"}, "form": "plate", "thickness_mm": 40,
                 "price_EUR_per_kg": 2}]}, "hold for 3 to 16 mm"),
    ({"stock": [{"id": "a", "material": {"id": "s235jr"}, "form": "plate", "thickness_mm": 5,
                 "price_EUR_per_kg": 2, "sheet_mm": [150, 150]}],
      "catalogue": {"kinds": ["one piece"]}}, "no part fits"),
])
def test_invalid_setups_say_why(change: dict[str, Any], message: str) -> None:
    with pytest.raises(SetupError, match=message):
        optimize(bracket(**change))


@pytest.mark.parametrize("change, item", [
    ({"stock": 5}, "stock"), ({"stock": [{"id": "a"}]}, "stock[0]"),
    ({"processes": {"cut": {"per_unit_min": "fast"}}}, "processes"),
    ({"weighting": {"labour_EUR_per_h": None}}, "weighting"),
    ({"catalogue": {"strips": {"columns": "x"}}}, "catalogue"),
    ({"requirements": []}, "requirements"), ({"element_size_mm": 0}, "envelope"),
    ({"supports": [{"fix": "z"}]}, "supports[0]"), ({"load_cases": 1}, "load_cases"),
])
def test_wrong_kinds_of_values_are_named_not_raised(change: dict[str, Any], item: str) -> None:
    result = validate(bracket(**change))
    assert not result.readable and not result.solvable
    assert item in {i.item for i in result.issues}


def test_validate_finds_what_optimize_would_refuse() -> None:
    assert validate(bracket()).solvable
    bad = validate(bracket(supports=[]))
    assert bad.readable and not bad.solvable


@pytest.mark.parametrize("calls", [1, 5])
def test_stopping_early_gives_an_honest_gap(calls: int) -> None:
    seen: list[float] = []

    def stop(tested: int, cost: float) -> None:
        seen.append(cost)
        if len(seen) >= calls:
            raise KeyboardInterrupt
    phases: list[Any] = []
    cert = optimize(bracket(force=30000.0), progress=stop, listener=phases.append).certificate
    assert cert["proof"]["stopped_early"] and cert["proof"]["gap"] > 0
    assert [p.name for p in phases] == ["one-piece parts", "welded strips", "finer mesh"]
    report = gdt_check.check(cert, material_library=LIBRARY)
    assert report.passed, report.summary()


def test_command_line_writes_the_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = tmp_path / "setup.json"
    source.write_text(json.dumps(bracket()), encoding="utf-8")
    assert cli.main([str(source), "--out", str(tmp_path / "out"), "--quiet"]) == 0
    assert "within the catalogue" in capsys.readouterr().out
    text = (tmp_path / "out" / "report.md").read_text(encoding="utf-8")
    assert "Cutting list" in text and "Work steps" in text
    assert (tmp_path / "out" / "part.svg").exists()
