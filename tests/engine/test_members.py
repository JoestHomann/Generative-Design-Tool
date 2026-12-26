"""Minimum member size: how it is measured and that the optimizer keeps it."""

from __future__ import annotations

import numpy as np
import pytest

import gdt
from gdt import materials, members, optimizer, setup
from setups import clamped_panel_on, rolling_beam


def problem_with(size: float) -> setup.Problem:
    raw = rolling_beam(nx=60, ny=30)
    raw["min_member_size_mm"] = size * raw["envelope"]["width_mm"] / 60
    return setup.parse(raw, materials.load_library(None))


@pytest.mark.parametrize("width,thin", [(4, True), (5, True), (6, False), (9, False)])
def test_bars_are_measured_correctly(width: int, thin: bool) -> None:
    grid = np.zeros((30, 60), dtype=bool)
    grid[10:10 + width] = True
    found = members.too_thin(problem_with(6.0), grid.ravel())
    assert found.sum() == (grid.sum() if thin else 0)


def test_a_bar_along_the_border_counts_from_the_border() -> None:
    grid = np.zeros((30, 60), dtype=bool)
    grid[:4] = True
    assert not members.too_thin(problem_with(6.0), grid.ravel()).any()


def test_optimizer_keeps_the_minimum_member_size() -> None:
    raw = clamped_panel_on("left", 0.5)
    raw["mesh"] = {"nx": 120, "ny": 60}
    raw["min_member_size_mm"] = 4.0  # 6 elements
    design = gdt.optimize(raw).certificate["design"]
    assert design["share_below_min_member_size"] < 0.005


def test_fast_filter_equals_the_direct_one(monkeypatch: pytest.MonkeyPatch) -> None:
    problem = problem_with(9.0)
    x = np.random.default_rng(1).random(problem.n_elements)
    fast = optimizer.DensityFilter(problem)
    forward, back = fast.forward(x), fast.transpose(x)
    assert fast.transform is not None
    monkeypatch.setattr(optimizer, "DIRECT_KERNEL", 10**9)
    direct = optimizer.DensityFilter(problem)
    assert np.allclose(forward, direct.forward(x), atol=1e-12)
    assert np.allclose(back, direct.transpose(x), atol=1e-12)
