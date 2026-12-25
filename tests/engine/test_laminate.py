"""Starting designs drawn from the best micro-structured part."""

from __future__ import annotations

import numpy as np
import pytest

import gdt
from gdt import fem, laminate, materials, multilevel, setup
from setups import bracket, bridge, clamped_shear_panel, mbb_beam, rolling_beam


def parsed(raw: dict) -> setup.Problem:
    return setup.parse(raw, materials.load_library(None))


def test_drawn_design_uses_the_budget_and_respects_the_regions() -> None:
    problem = parsed({**bracket(nx=72, ny=36), "load_cases": bracket()["load_cases"][:1]})
    for design in laminate.starts(problem, problem, [8.0, 12.0]):
        assert set(np.unique(design)) <= {0.0, 1.0}
        assert design.sum() == problem.max_solid
        assert design[problem.preserved].all() and not design[problem.keep_out].any()


def test_smaller_spacing_gives_more_members() -> None:
    problem = parsed(mbb_beam(nx=240, ny=80, budget=0.3))
    coarse = parsed(mbb_beam(nx=60, ny=20, budget=0.3))
    borders = [np.abs(np.diff(d.reshape(80, 240), axis=1)).sum()
               for d in laminate.starts(problem, coarse, [12.0, 32.0])]
    assert borders[0] > 1.3 * borders[1]


def test_several_load_cases_have_no_laminate_start() -> None:
    problem = parsed(clamped_shear_panel())
    assert len(problem.load_cases) > 1
    assert laminate.starts(problem, problem, [8.0]) == []


def test_competing_starts_help_with_little_material(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = rolling_beam(nx=120, ny=40, budget=0.3)
    with_laminates = gdt.optimize(raw).certificate["shape_bounds"]["gap"]
    monkeypatch.setattr(multilevel, "_laminates", lambda *_: [])
    assert with_laminates <= gdt.optimize(raw).certificate["shape_bounds"]["gap"] + 1e-3


def test_inaccurate_solves_are_reported_instead_of_crashing(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(fem, "MAX_RELATIVE_RESIDUAL", 1e-30)
    bounds = gdt.optimize(bridge("ends", 0.4, nx=30, ny=10)).certificate["bounds"]
    assert bounds["status"] == "no bound established"
    assert "residual" in bounds["reason"]
