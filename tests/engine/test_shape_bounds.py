"""The shape-independent proof: bounds that hold for every shape in the envelope, not only
for designs on the mesh."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import gdt
from gdt import faded_bound, materials, section_force, setup as problem_setup
from gdt import shape_bounds as sb
from setups import (bridge, cantilever, clamped_panel_on, clamped_shear_panel, rolling_beam,
                    tension_bar)

E_7075 = 10.3e3 * 6.894757


def uncoupled(kappa: np.ndarray, alpha: float) -> faded_bound.Fade:
    """The translation of a single load case of weight 1."""
    return faded_bound.Fade(2 * kappa[:, None], np.array([alpha ** -0.5, alpha ** 0.5]))


def shape_bounds(setup: dict) -> dict:
    b: dict = gdt.optimize(setup).certificate["shape_bounds"]
    return b


def test_solid_tension_bar_is_proven_optimal_exactly() -> None:
    setup = tension_bar()
    setup["supports"][1]["width_mm"] = 100.0  # roller along the whole bottom edge
    b = shape_bounds(setup)
    exact = 1000.0 ** 2 * 100.0 / (E_7075 * 20.0 * 2.0)
    assert b["status"] == "certified"
    assert b["upper_bound_Nmm"] == pytest.approx(exact, rel=1e-8)
    assert b["lower_bound_Nmm"] == pytest.approx(exact, rel=1e-6)
    assert b["target"]["stretch_met"]


@pytest.mark.parametrize("setup", [rolling_beam(), clamped_shear_panel()],
                         ids=["rollers", "clamped, two load cases"])
def test_true_compliance_lies_between_the_bounds(setup: dict) -> None:
    """A displacement FE solution of the final design underestimates its true compliance, so
    the rigorous upper bound must lie above it; the lower bound must lie below."""
    cert = gdt.optimize(setup).certificate
    b = cert["shape_bounds"]
    assert b["status"] == "certified", b
    assert b["lower_bound_Nmm"] < cert["bounds"]["upper_bound_Nmm"] <= b["upper_bound_Nmm"]


def test_solid_part_bounds_tighten_as_the_mesh_is_refined() -> None:
    gaps = [shape_bounds(rolling_beam(nx=n, ny=n // 3, budget=1.0))["gap"] for n in (30, 60, 120)]
    assert gaps[0] > gaps[1] > gaps[2] > 0
    assert gaps[2] < 0.02


def test_translated_bound_beats_the_plain_relaxation() -> None:
    b = shape_bounds(rolling_beam(nx=120, ny=40))
    assert b["lower_bound_Nmm"] > b["untranslated_bound_on_a_coarse_mesh_Nmm"]


def test_changing_poissons_ratio_shifts_compliance_by_the_determinant_integral() -> None:
    """The identity behind the translated bound, on a solid part with an oblique load:
    E t (c(nu1) - c(nu2)) = 2 (nu2 - nu1) B, with B from the loads alone."""
    results = []
    for nu in (0.1, 0.4):
        s = rolling_beam(nx=60, ny=20, budget=1.0)
        s["load_cases"][0]["loads"].append({"type": "edge", "edge": "right", "from_mm": 12.0,
                                            "to_mm": 28.0, "fx_N": 4000.0, "fy_N": 1500.0})
        s["material"] = {"custom": {"name": "m", "youngs_modulus_GPa": 0.001,
                                    "poissons_ratio": nu, "density_kg_m3": 1000.0}}
        s["envelope"]["thickness_mm"] = 1.0  # E t = 1
        results.append(shape_bounds(s))
    problem = problem_setup.parse(s, materials.load_library(None))
    b = sb.determinant_integral(sb.boundary(problem)[0])
    assert b is not None
    assert abs(b) > 1e6
    difference = results[0]["upper_bound_Nmm"] - results[1]["upper_bound_Nmm"]
    assert difference == pytest.approx(2 * (0.4 - 0.1) * b, rel=0.02)


@pytest.mark.slow
def test_gap_target_is_met_on_a_beam_with_seventy_percent_material() -> None:
    b = shape_bounds(rolling_beam(nx=480, ny=160, budget=0.7))
    assert b["target"]["met"], b["gap"]


def test_point_loads_are_reported_as_not_covered() -> None:
    b = shape_bounds(cantilever(nx=20, ny=10))
    assert b["status"] == "not applicable"
    assert "point" in b["reason"]


@pytest.mark.parametrize("side", ["left", "right", "bottom", "top"])
def test_clamped_supports_on_one_side_get_a_translated_bound(side: str) -> None:
    setup = clamped_panel_on(side)
    b = shape_bounds(setup)
    assert b["status"] == "certified", b
    assert b["lower_bound_Nmm"] > 1.02 * b["untranslated_bound_on_a_coarse_mesh_Nmm"]


def test_translated_bound_for_clamped_supports_does_not_depend_on_orientation() -> None:
    values = [shape_bounds(clamped_panel_on(side))["lower_bound_Nmm"]
              for side in ("left", "right", "bottom", "top")]
    assert max(values) == pytest.approx(min(values), rel=2e-3)


def test_clamped_solid_part_keeps_the_bounds_in_order() -> None:
    setup = clamped_panel_on("left", budget=1.0)
    b = shape_bounds(setup)
    assert b["untranslated_bound_on_a_coarse_mesh_Nmm"] <= b["lower_bound_Nmm"] < b["upper_bound_Nmm"]


def test_area_inequality_behind_the_faded_translation() -> None:
    """A closed curve over a line of length H encloses at most what an ellipse does."""
    rng = np.random.default_rng(3)
    t = np.linspace(0.0, 1.0, 2001)

    def ratio(r: np.ndarray) -> float:
        d = np.diff(r) * 2000
        swept = abs(float(np.sum(r[0, :-1] * r[1, 1:] - r[1, :-1] * r[0, 1:])))
        return swept / (2 * float(np.sqrt(np.mean(d[0]**2) * np.mean(d[1]**2))))

    ellipse = np.array([3 * np.sin(2 * np.pi * t), 1 - np.cos(2 * np.pi * t)])
    assert ratio(ellipse) == pytest.approx(1 / (2 * np.pi), rel=1e-5)
    for _ in range(300):
        k = np.arange(1, 7)[:, None]
        waves = np.vstack([np.sin(k * np.pi * t), 1 - np.cos(2 * k * np.pi * t)])
        assert ratio(rng.normal(size=(2, 12)) / np.tile(k.ravel(), 2) @ waves) \
            <= 1 / (2 * np.pi) * (1 + 1e-6)


LAYOUTS = ["pads", "ends", "end and pad"]


@pytest.mark.parametrize("kind", ["ends", "end and pad"])
def test_translation_between_supports_beats_the_plain_bound(
        kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(section_force, "SHORTFALL", 0.01)     # a weaker proof, but faster
    b = shape_bounds(bridge(kind, budget=0.4))
    assert b["status"] == "certified"
    assert b["method"] == "translation for every section force"
    assert b["lower_bound_Nmm"] > 1.01 * b["untranslated_bound_on_a_coarse_mesh_Nmm"]


@pytest.mark.parametrize("kind", LAYOUTS)
@pytest.mark.parametrize("kappa", [0.3, -0.5])
def test_translation_between_supports_is_nearly_exact_for_a_solid_part(kind: str,
                                                                      kappa: float) -> None:
    """With the exact stresses as reference nothing is lost, whatever the translation. This
    checks every term, including those of the unknown section force."""
    problem = problem_setup.parse(bridge(kind, budget=1.0), materials.load_library(None))
    held = [(e.a, e.b) for e in sb.boundary(problem)[0] if e.fix]
    stretch = next(s for s in faded_bound.stretches(problem, held) if not s.free_end)
    relaxation = sb._faded_relaxation(replace(problem, thickness=1.0), stretch)
    assert relaxation is not None
    plain = relaxation.evaluate(uncoupled(np.zeros(problem.nx + 1), 1.0), 1)
    assert plain is not None and relaxation.density is not None
    relaxation.cases.reference = relaxation.cases.field(relaxation.density)
    fade = relaxation.fade(np.array([kappa]), 20, 0.7)
    assert fade is not None
    moved = relaxation.evaluate(fade, 1)
    assert moved is not None
    assert 0.985 * plain.value < moved.value < 1.001 * plain.value


@pytest.mark.parametrize("kind", LAYOUTS)
def test_bound_for_a_given_section_force_is_nearly_exact_for_a_solid_part(kind: str) -> None:
    """At the force the solid part really passes on, its own value must come out. Any other
    force costs energy."""
    problem = replace(problem_setup.parse(bridge(kind, budget=1.0),
                                          materials.load_library(None)), thickness=1.0)
    held = [(e.a, e.b) for e in sb.boundary(problem)[0] if e.fix]
    between = next(s for s in faded_bound.stretches(problem, held) if not s.free_end)
    unknown = sb._faded_relaxation(problem, between)
    plain = unknown.evaluate(uncoupled(np.zeros(problem.nx + 1), 1.0), 1)
    assert plain is not None and unknown.density is not None
    field = unknown.cases.field(unknown.density)
    force = field[-1, between.first]
    given = replace(between, free_end=True, passes=True)
    values = []
    for other in (np.zeros(2), np.array([80.0, 0.0]), np.array([0.0, -300.0])):
        relaxation = sb._faded_relaxation(problem, given, force + other)
        end = relaxation.cases.loads.end
        relaxation.cases.reference = section_force._with_end(field, end)
        fade = relaxation.fade(np.array([0.3]), 20, 0.7)
        assert fade is not None
        bound = relaxation.evaluate(fade, 3)
        assert bound is not None
        values.append(bound.value)
    assert 0.985 * plain.value < values[0] < 1.001 * plain.value
    assert min(values[1:]) > 1.001 * values[0]


def test_bound_for_every_section_force_stays_below_a_solid_part() -> None:
    problem = problem_setup.parse(bridge("ends", budget=1.0), materials.load_library(None))
    cases = sb.boundary(problem)
    bound = sb.best_bound(problem, cases, [problem.material.poissons_ratio], 0)
    framed = replace(problem, thickness=1.0)
    solid = sb._faded_relaxation(framed, faded_bound.Stretch("left", 0, problem.nx, False))
    true = solid.evaluate(uncoupled(np.zeros(problem.nx + 1), 1.0), 1)
    assert bound is not None and true is not None
    assert 0.98 * true.value < bound.value < 1.0005 * true.value


def test_lowest_value_between_points() -> None:
    rng = np.random.default_rng(3)
    for n in (2, 3, 4):
        weights = rng.dirichlet(np.ones(n), 20_000)
        for _ in range(20):
            values, bends = rng.uniform(1.0, 1.3, n), rng.uniform(-0.2, 1.5, (n, n))
            bends = np.triu(bends, 1) + np.triu(bends, 1).T
            sampled = weights @ values - 0.5 * np.einsum("ki,ij,kj->k", weights, bends, weights)
            value, at = section_force.lowest(values, bends)
            assert at.min() >= 0 and at.sum() == pytest.approx(1.0)
            assert value == pytest.approx(at @ values - 0.5 * at @ bends @ at)
            assert sampled.min() - 0.02 < value <= sampled.min() + 1e-12


def test_open_curve_encloses_at_most_a_semicircle() -> None:
    rng = np.random.default_rng(4)
    t = np.linspace(0.0, 1.0, 2001)

    def ratio(r: np.ndarray) -> float:
        d = np.diff(r) * 2000
        swept = abs(float(np.sum(r[0, :-1] * r[1, 1:] - r[1, :-1] * r[0, 1:])))
        return swept / (2 * float(np.sqrt(np.mean(d[0]**2) * np.mean(d[1]**2))))

    assert ratio(np.array([np.sin(np.pi * t), 1 - np.cos(np.pi * t)])) \
        == pytest.approx(1 / np.pi, rel=1e-5)
    k = np.arange(1, 7)[:, None]
    waves = np.vstack([t[None], np.sin(k * np.pi * t), 1 - np.cos(k * np.pi * t)])
    for _ in range(300):
        assert ratio(rng.normal(size=(2, 13)) @ waves) <= 1 / np.pi * (1 + 1e-6)


def test_profile_on_rollers_is_nearly_exact_for_a_solid_part() -> None:
    """The same check for a translation that varies along a beam on rollers with loads on two
    sides: all boundary terms must be right for the value to come out."""
    raw = rolling_beam(nx=60, ny=20, budget=1.0)
    raw["load_cases"][0]["loads"].append({"type": "edge", "edge": "right", "from_mm": 12.0,
                                          "to_mm": 28.0, "fx_N": 4000.0, "fy_N": 1500.0})
    problem = replace(problem_setup.parse(raw, materials.load_library(None)), thickness=1.0)
    relaxation = sb._faded_relaxation(problem, faded_bound.Stretch("left", 0, 60, True, True))
    plain = relaxation.evaluate(uncoupled(np.zeros(61), 1.0), 1)
    assert plain is not None and relaxation.density is not None
    relaxation.cases.reference = relaxation.cases.field(relaxation.density)
    for ends in ((-0.4, 0.4), (0.4, -0.3)):
        profile = np.interp(np.arange(61), [0, 10, 40, 60], [ends[0], ends[0], ends[1], ends[1]])
        moved = relaxation.evaluate(uncoupled(profile, 0.7), 1)
        assert moved is not None
        assert 0.98 * plain.value < moved.value < 1.001 * plain.value


def test_profile_beats_the_constant_translation_on_rollers() -> None:
    problem = problem_setup.parse(rolling_beam(nx=60, ny=20, budget=0.3),
                                  materials.load_library(None))
    cases = sb.boundary(problem)
    constant, _ = sb.best_lower_bound(problem, cases)
    varying = sb.best_bound(problem, cases, constant.nu, 0)
    assert varying is not None and varying.value > 1.005 * constant.scaled_value


def test_area_inequality_for_several_load_cases() -> None:
    """|integral r^T Z r'| <= H / (2 pi) integral r'^T |Z| r' for closed curves in any number of
    dimensions, with |Z| for any scales; H / pi for open ones."""
    rng = np.random.default_rng(6)
    t = np.linspace(0.0, 1.0, 1001)
    k = np.arange(1, 6)[:, None]
    closed = np.vstack([np.sin(k * np.pi * t), 1 - np.cos(2 * k * np.pi * t)])
    opened = np.vstack([t[None], np.sin(k * np.pi * t), 1 - np.cos(k * np.pi * t)])
    for waves, factor in ((closed, 1 / (2 * np.pi)), (opened, 1 / np.pi)):
        for n in (4, 6):
            for _ in range(100):
                z = rng.normal(size=(n, n))
                z -= z.T
                root = np.exp(rng.normal(size=n) / 2)
                _, size, axes = np.linalg.svd(z / np.outer(root, root))
                strength = (axes.T * size) @ axes * np.outer(root, root)
                r = rng.normal(size=(n, len(waves))) @ waves
                d, mid = np.diff(r) * 1000, (r[:, 1:] + r[:, :-1]) / 2
                assert abs(np.mean(np.sum(mid * (z @ d), axis=0))) \
                    <= factor * np.mean(np.sum(d * (strength @ d), axis=0)) * (1 + 1e-5)


def several_loads(raw: dict, *more: tuple[float, float, float]) -> dict:
    """Adds load cases (weight, fx, fy) at the place of the first load."""
    first = raw["load_cases"][0]
    first["weight"] = 1.0
    raw["load_cases"] = [first] + [
        {"name": f"case {k}", "weight": w,
         "loads": [{**first["loads"][0], "fx_N": fx, "fy_N": fy}]}
        for k, (w, fx, fy) in enumerate(more)]
    return raw


@pytest.mark.parametrize("setup", [
    several_loads(clamped_panel_on("left", 1.0), (0.5, 2000.0, 0.0)),
    several_loads(clamped_panel_on("left", 1.0), (0.5, 2000.0, 0.0), (0.8, 1000.0, 800.0)),
    several_loads(bridge("ends", budget=1.0), (0.6, 700.0, 300.0)),
], ids=["free end, two", "free end, three", "between supports, two"])
def test_coupled_translation_is_nearly_exact_for_a_solid_part(setup: dict) -> None:
    """Whatever couples the load cases, a solid part must get back nearly its own value. This
    checks every boundary term between different load cases."""
    problem = replace(problem_setup.parse(setup, materials.load_library(None)), thickness=1.0)
    held = [(e.a, e.b) for e in sb.boundary(problem)[0] if e.fix]
    stretch = faded_bound.stretches(problem, held)[0]
    relaxation = sb._faded_relaxation(problem, stretch)
    cases = relaxation.cases
    index = faded_bound.pairs(cases.count)
    plain = relaxation.evaluate(faded_bound.Fade(np.zeros((problem.nx + 1, len(index))),
                                                 np.ones(2 * cases.count)), 1)
    assert plain is not None and relaxation.density is not None
    cases.reference = cases.field(relaxation.density)
    shape = relaxation.profile(1.0 * problem.ny)
    assert shape is not None
    rng = np.random.default_rng(8)
    size = np.array([np.sqrt(cases.importance[a // 2] * cases.importance[b // 2])
                     for a, b in index])
    found = 0
    for _ in range(12):
        fade = faded_bound.Fade(shape[:, None] * size * rng.uniform(-0.5, 0.5, size.size),
                                np.exp(rng.normal(size=2 * cases.count) / 4))
        moved = relaxation.evaluate(fade, 1)
        if moved is not None:
            found += 1
            assert 0.98 * plain.value < moved.value < 1.001 * plain.value
    assert found >= 4


def test_coupling_the_load_cases_raises_the_bound() -> None:
    setup = several_loads(clamped_panel_on("left", 0.5), (1.0, 2000.0, 0.0))
    problem = problem_setup.parse(setup, materials.load_library(None))
    held = [(e.a, e.b) for e in sb.boundary(problem)[0] if e.fix]
    relaxation = sb._faded_relaxation(problem, faded_bound.stretches(problem, held)[0])
    coupled = relaxation.search([0.0, 0.0])
    across = [k for k, (a, b) in enumerate(faded_bound.pairs(2)) if a // 2 != b // 2]
    assert np.abs(coupled.entries[:, across]).max() > 0.1
    alone = faded_bound.Fade(coupled.entries.copy(), coupled.scales)
    alone.entries[:, across] = 0.0
    values = []
    for fade in (coupled, alone):
        relaxation.restart()
        bound = relaxation.evaluate(fade, faded_bound.REFERENCE_UPDATES)
        assert bound is not None
        values.append(bound.value)
    assert values[0] > 1.01 * values[1]
