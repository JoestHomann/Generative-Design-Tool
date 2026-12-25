"""Designs found on a coarse mesh and refined mesh by mesh."""

from __future__ import annotations

import numpy as np
import pytest

import gdt
from gdt import multilevel
from setups import bracket, cantilever, clamped_panel_on


@pytest.fixture
def small_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(multilevel, "BASE_ELEMENTS", 400)
    monkeypatch.setattr(multilevel, "SECOND_SCHEDULE_ELEMENTS", 0)


def test_refined_design_keeps_budget_regions_and_certificate(small_base: None) -> None:
    result = gdt.optimize(bracket(nx=40, ny=20))
    p = result.problem
    assert result.design.size == 40 * 20
    assert result.design.sum() <= p.max_solid
    assert result.design[p.preserved].all() and not result.design[p.keep_out].any()
    assert result.certificate["bounds"]["status"] == "certified"


def test_refinement_is_at_least_as_good_as_the_fine_mesh_alone(
        monkeypatch: pytest.MonkeyPatch) -> None:
    setup = clamped_panel_on("left", 0.5)
    setup["mesh"] = {"nx": 160, "ny": 80}
    setup["min_member_size_mm"] = 1.0
    monkeypatch.setattr(multilevel, "SECOND_SCHEDULE_ELEMENTS", 0)
    single = gdt.optimize(setup).certificate["shape_bounds"]["gap"]
    monkeypatch.setattr(multilevel, "BASE_ELEMENTS", 4000)
    assert gdt.optimize(setup).certificate["shape_bounds"]["gap"] <= single + 0.002


def test_iterations_are_counted_across_meshes(small_base: None) -> None:
    seen: list[int] = []
    result = gdt.optimize(cantilever(nx=40, ny=20), progress=lambda it, *_: seen.append(it))
    assert seen == list(range(1, len(seen) + 1))
    assert result.certificate["optimizer"]["iterations"] == len(seen)


def test_stopping_on_the_coarse_mesh_still_returns_a_design(small_base: None) -> None:
    def stop(it: int, *_: float) -> None:
        if it == 30:
            raise KeyboardInterrupt

    result = gdt.optimize(cantilever(nx=40, ny=20), progress=stop)
    assert result.certificate["optimizer"]["interrupted"]
    assert result.certificate["optimizer"]["iterations"] == 30
    assert result.certificate["bounds"]["status"] == "certified"
    assert np.asarray(result.design).size == 800


def test_optimizer_returns_its_best_design_not_its_last(
        monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(multilevel, "SECOND_SCHEDULE_ELEMENTS", 0)
    seen: list[float] = []
    result = gdt.optimize(cantilever(nx=40, ny=20), progress=lambda _, c, *__: seen.append(c))
    final = result.certificate["optimizer"]["final_continuous_compliance_Nmm"]
    assert final <= min(seen[-5:]) * (1 + 1e-12)
    assert final in seen
