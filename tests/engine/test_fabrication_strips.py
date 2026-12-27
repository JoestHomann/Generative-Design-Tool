"""Parts welded from strips: the search, its proof, and the independent check of both."""

from __future__ import annotations

import base64
import copy
import itertools
import json
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import gdt_check
from gdt import materials
from gdt.fabrication import optimize, parse, strips
from gdt.setup import SetupError
from gdt_check.strips import Welded

REPO = Path(__file__).resolve().parents[2]
LIBRARY = REPO / "data" / "materials.json"


def frame(**changes: Any) -> dict[str, Any]:
    """Too large for one piece of the available plate."""
    options = changes.pop("strips", {})
    raw: dict[str, Any] = {
        "schema_version": 2, "mode": "fabrication",
        "envelope": {"width_mm": 400.0, "height_mm": 300.0, "max_depth_mm": 10.0},
        "element_size_mm": 10.0,
        "stock": [{"id": "small", "material": {"id": "s235jr"}, "form": "plate",
                   "thickness_mm": 5.0, "price_EUR_per_kg": 2.0, "sheet_mm": [500.0, 120.0]}],
        "supports": [{"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 300.0,
                      "fix": "xy"}],
        "load_cases": [{"name": "down", "loads": [
            {"type": "edge", "edge": "right", "from_mm": 130.0, "to_mm": 170.0,
             "fx_N": 0.0, "fy_N": -3000.0}]}],
        "catalogue": {"kinds": ["strips"], "strips": {
            "columns": 2, "rows": 2, "widths_mm": [30.0, 50.0], "gap": 0.001, **options}},
    }
    return {**raw, **changes}


@pytest.fixture(scope="module")
def small() -> dict[str, Any]:
    return optimize(frame()).certificate


@pytest.fixture(scope="module")
def larger() -> dict[str, Any]:
    """Needs a search tree."""
    return optimize(frame(strips={"columns": 3, "rows": 3, "gap": 0.02})).certificate


def passed(cert: dict[str, Any]) -> bool:
    return gdt_check.check(json.loads(json.dumps(cert)), material_library=LIBRARY).passed


def test_no_cheaper_selection_holds(small: dict[str, Any]) -> None:
    """Every selection of strips below the lower bound, one by one, with the checker's rules."""
    welded = Welded(small)
    rules = welded.rules["small"]
    lines = sorted({s[:2] for s in rules.strips})
    choices = [[None, *(k for k, s in enumerate(rules.strips) if s[:2] == e)] for e in lines]
    cost, joint = rules.cost, len(rules.strips)
    bound = small["proof"]["lower_bound_EUR"]
    tried = 0
    for pick in itertools.product(*choices):
        chosen = [k for k in pick if k is not None]
        if not chosen:
            continue
        ends = {joint + j for k in chosen for j in rules.strips[k][:2]}
        if cost[chosen].sum() + cost[list(ends)].sum() + rules.job < bound * (1 - 1e-9):
            tried += 1
            assert rules.broken(chosen) or welded._fails(rules, chosen, 1.0)[0]
    assert tried > 10
    assert small["part"]["cost_EUR"] <= bound * 1.0011


def test_checker_confirms(small: dict[str, Any], larger: dict[str, Any]) -> None:
    assert len(larger["proof"]["strips"][0]["tree"]) > 1
    assert larger["proof"]["gap"] <= 0.021
    for cert in (small, larger):
        report = gdt_check.check(json.loads(json.dumps(cert)), material_library=LIBRARY)
        assert report.passed, report.summary()


def test_engine_and_checker_write_the_same_problem() -> None:
    raw = frame(strips={"columns": 4, "rows": 3}, keep_out_regions=[
        {"shape": "circle", "cx_mm": 200.0, "cy_mm": 150.0, "r_mm": 20.0}])
    setup = parse(raw, materials.load_library())
    _, (model,), _ = strips.candidates(setup)
    rules = Welded(optimize(raw).certificate).rules["small"]
    assert [(s.start, s.end, s.width, s.layers) for s in model.strips] == rules.strips
    difference = abs(model.matrix() - rules._matrix(rules.rows))
    assert difference.max() < 1e-9
    assert np.array_equal(model.low, rules.low) and np.array_equal(model.high, rules.high)


def test_work_steps_by_hand(small: dict[str, Any]) -> None:
    part, steps = small["part"], {s["process"]: s for s in small["work_steps"]}
    edge = sum(2 * s["layers"] * (s["length_mm"] + s["width_mm"]) for s in part["strips"]) / 1000
    assert steps["cut"]["quantity"] == pytest.approx(edge)
    joints = {tuple(s[e]) for s in part["strips"] for e in ("from_mm", "to_mm")}
    assert steps["tack"]["quantity"] == pytest.approx(
        len(joints) + sum(1 + s["layers"] for s in part["strips"]))
    assert part["cost_EUR"] == pytest.approx(part["minutes"] * 65 / 60
                                               + 2 * part["material_kg"])


def test_strip_strength_by_hand() -> None:
    setup = parse(frame(), materials.load_library())
    _, (model,), _ = strips.candidates(setup)
    s = next(s for s in model.strips if s.layers == 1 and s.width == 30.0)
    safety = setup.requirements["factor_of_safety"]
    m = model.stock.material
    assert m.allowables is not None and m.weld_beta is not None
    pull, push = model.strengths(s)
    weld = 2 * 30 * 3.5 * m.allowables.ultimate_MPa / (3 ** 0.5 * 0.8 * 1.25) / safety / 1000
    euler = np.pi ** 2 * m.youngs_modulus_MPa * 30 * 5 ** 3 / 12 / model.length(s) ** 2 / 1000
    assert pull <= weld * (1 + 1e-12)
    assert push == pytest.approx(min(pull, euler / safety))


def _bare_tree(c: dict[str, Any]) -> None:
    c["proof"]["strips"][0]["tree"] = [-1]


def _loose_end(c: dict[str, Any]) -> None:
    c["proof"]["strips"][0]["tree"].append(-1)


def _no_multipliers(c: dict[str, Any]) -> None:
    p = c["proof"]["strips"][0]
    data = zlib.decompress(base64.b64decode(p["multipliers"]))
    p["multipliers"] = base64.b64encode(zlib.compress(bytes(len(data)))).decode()


def _no_proof(c: dict[str, Any]) -> None:
    c["proof"]["strips"] = []


def _better_bound(c: dict[str, Any]) -> None:
    p = c["proof"]
    p["lower_bound_EUR"], p["gap"], p["gap_percent"] = p["cost_EUR"], 0.0, 0.0


def _strip_missing(c: dict[str, Any]) -> None:
    c["part"]["strips"].pop()


def _strip_moved(c: dict[str, Any]) -> None:
    c["part"]["strips"][0]["to_mm"][1] += 5.0


def _strong_weld(c: dict[str, Any]) -> None:
    c["stock"][0]["material"]["weld_beta"] = 0.5


def _wider_angle(c: dict[str, Any]) -> None:
    c["catalogue"]["strip_rules"]["nominal_side_force"] = 0.0


@pytest.mark.parametrize("tamper", [
    _bare_tree, _loose_end, _no_multipliers, _no_proof, _better_bound, _strip_missing,
    _strip_moved, _strong_weld, _wider_angle])
def test_checker_rejects_a_changed_certificate(larger: dict[str, Any], tamper: Any) -> None:
    cert = copy.deepcopy(larger)
    tamper(cert)
    assert not passed(cert)


def test_checker_finds_a_part_the_proof_leaves_out(small: dict[str, Any]) -> None:
    cert = copy.deepcopy(small)
    rules, chosen = Welded(cert)._find(cert["part"])
    proof = cert["proof"]["strips"][0]
    proof["excluded"].append(chosen)
    report = gdt_check.check(cert, material_library=LIBRARY)
    found = next(c for c in report.checks if c.name == "welded parts of small")
    assert not found.passed and "leaves out" in found.detail


def test_strips_just_too_weak_are_no_part() -> None:
    """On sheets of 460 mm only strips 30 mm wide reach the load. Two layers hold 4.92 kN of
    the 5.03 kN needed, although the welded part as one body would hold."""
    raw = frame()
    raw["stock"][0]["sheet_mm"] = [460.0, 120.0]
    cert = optimize(raw).certificate
    assert "part" not in cert and cert["proof"]["status"] == "no part found"


def test_failing_parts_are_left_out_with_a_reason() -> None:
    """A tight deflection limit is not a strip rule, so the whole-part analysis rejects."""
    free = optimize(frame()).certificate
    limit = 0.8 * free["checks"]["deflection_mm"]
    cert = optimize(frame(requirements={"max_deflection_mm": limit})).certificate
    assert cert["proof"]["strips"][0]["excluded"]
    if "part" in cert:
        assert cert["checks"]["deflection_mm"] <= limit
        assert passed(cert)


def test_the_cheaper_kind_wins() -> None:
    stock = ["s235-plate-5"]
    both = optimize(frame(stock=stock, catalogue={
        "outline_step_mm": 60.0, "strips": {"columns": 2, "rows": 2}})).certificate
    other = next(a for a in both["alternatives"] if a["label"].startswith("best "))
    assert {both["part"]["kind"], other["kind"]} == {"one piece", "strips"}
    assert both["part"]["cost_EUR"] <= other["cost_EUR"]
    assert passed(both)


@pytest.mark.parametrize("change, message", [
    ({"processes": {"weld": {"available": False}}}, "need the processes tack and weld"),
    ({"catalogue": {"kinds": []}}, "kinds"),
    ({"strips": {"columns": 1}}, "columns"),
    ({"strips": {"widths_mm": [5.0]}}, "widths_mm"),
])
def test_invalid_setups_say_why(change: dict[str, Any], message: str) -> None:
    with pytest.raises(SetupError, match=message):
        optimize(frame(**change))
