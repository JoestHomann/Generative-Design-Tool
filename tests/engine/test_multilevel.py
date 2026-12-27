"""Designs found on a coarse mesh and refined mesh by mesh."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

import gdt
from gdt import binarize, fem, multilevel, optimizer, shape_bounds
from setups import bracket, cantilever, clamped_panel_on, rolling_beam
from test_laminate import parsed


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


def test_candidates_are_compared_by_the_proven_compliance() -> None:
    """The finite elements rate thin diagonal members too stiff, the proof does not."""
    problem = parsed(rolling_beam(nx=60, ny=20, budget=0.5))
    model = fem.Model(problem)
    results = [optimizer.run(problem, model, None, stages) for stages in
               (optimizer.STAGES, optimizer.STAGES_PENALTY_FIRST)]
    candidates = [(r, binarize.binarize(problem, model, r.density)) for r in results]
    proven = [shape_bounds.proven_compliance(problem, b.design) for _, b in candidates]
    assert None not in proven
    for flip in (1.0, 1e-3):  # whatever the finite elements say about the second one
        rated = [candidates[0], (candidates[1][0], replace(
            candidates[1][1], compliance=flip * candidates[1][1].compliance))]
        chosen = multilevel._best_proven(problem, rated)
        assert chosen is rated[int(np.argmin(np.array(proven, dtype=float)))]


def test_without_the_proof_the_finite_elements_decide() -> None:
    problem = parsed(cantilever())  # point load
    result = optimizer.run(problem, fem.Model(problem), None)
    binary = binarize.binarize(problem, fem.Model(problem), result.density)
    soft = replace(binary, compliance=2 * binary.compliance)
    assert multilevel._best_proven(problem, [(result, soft), (result, binary)])[1] is binary
