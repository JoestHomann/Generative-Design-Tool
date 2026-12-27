"""Finds the design on a coarse mesh first and refines it mesh by mesh.

A coarse mesh is cheap and settles where the members go. Several designs compete there: one
from a uniform density and, for a single load case, some drawn from the best micro-structured
part with different bar spacings (laminate.py). The promising ones are refined once, and the
stiffest goes on. Each finer mesh starts from that design, sharpens it and adds thinner members
where they help. This is faster than starting on the fine mesh and also gives stiffer designs.
It only affects which design is found: the certificate is computed on the finest mesh and does
not depend on how the design came about.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, gaussian_filter

from . import binarize, fem, laminate, members, optimizer, setup, shape_bounds
from .binarize import Binary
from .optimizer import OptimizerResult, Progress
from .setup import Problem

BASE_ELEMENTS = 20_000             # the first mesh has at most this many elements if possible
FINE_BASE_ELEMENTS = 60_000        # the same for little material on a very fine mesh: there more
FINE_BASE_FROM = 600_000           # and thinner bars pay off, which a coarse mesh cannot show
FINE_BASE_BUDGET = 0.4
SECOND_SCHEDULE_ELEMENTS = 10_000  # up to this size the first mesh tries both schedules
COARSE_MEMBER_ELEMENTS = 2.5       # member size on the coarser meshes, in their elements
LAMINATE_BUDGET = 0.6              # with more material these starts bring nothing
LAMINATE_ELEMENTS = 5_000          # mesh for the micro-structured part
SPACINGS = (0.15, 0.22, 0.3)       # from bar to bar, relative to the shorter side
FINE_SPACINGS = (0.13, 0.16, 0.2)  # on the finer first mesh
SINGLE_SPACING = 0.22              # used alone if the first mesh is the last and not small
PROMISING = 1.1                    # refine designs up to this much softer than the best one
BAND_ELEMENTS = 100_000            # finer meshes only solve near the last mesh's members,
BAND = 8                           # up to this many elements away from them
FINISHES = 4                       # repeated while the design gets stiffer by at least
FINISH_TOLERANCE = 3e-4            # this share
START_BLUR = 1.2                   # in elements of the finer mesh
START_RANGE = (0.02, 0.98)         # the update rule cannot revive elements at exactly zero


def design(problem: Problem, model: fem.Model,
           progress: Progress | None = None) -> tuple[OptimizerResult, Binary]:
    """The optimizer's result on the problem's mesh and the binary design made from it.
    ``max_iterations`` applies to each mesh. Stopping early returns the best design so far."""
    levels = [problem]
    many_bars = problem.n_elements >= FINE_BASE_FROM and problem.budget <= FINE_BASE_BUDGET
    while levels[-1].n_elements > (FINE_BASE_ELEMENTS if many_bars else BASE_ELEMENTS):
        coarse = setup.coarser(levels[-1])
        if coarse is None:
            break
        levels.append(replace(coarse, min_member_size=max(problem.min_member_size,
                                                          COARSE_MEMBER_ELEMENTS * coarse.h)))
    base = levels[-1]
    base_model = model if base is problem else fem.Model(base)
    done = 0

    def shifted(it: int, compliance: float, volume: float, change: float) -> None:
        if progress:
            progress(done + it, compliance, volume, change)

    small = base.n_elements <= SECOND_SCHEDULE_ELEMENTS

    def attempt(level: Problem, level_model: fem.Model, start: NDArray[np.float64] | None,
                stages: tuple[tuple[float, float], ...],
                active: NDArray[np.bool_] | None = None) -> tuple[OptimizerResult, Binary]:
        nonlocal done
        result = optimizer.run(level, level_model, shifted, stages, start, active)
        done += result.iterations
        return result, binarize.binarize(level, level_model, result.density)

    candidates = [attempt(base, base_model, None, optimizer.STAGES)]
    starts: list[tuple[NDArray[np.float64] | None, tuple[tuple[float, float], ...]]] = []
    if small:
        starts.append((None, optimizer.STAGES_PENALTY_FIRST))
    if not candidates[0][0].interrupted:
        spacings = (FINE_SPACINGS if many_bars
                    else SPACINGS if small or len(levels) > 1 else (SINGLE_SPACING,))
        starts += [(_softened(d, base), optimizer.STAGES_REFINE)
                   for d in _laminates(base, spacings)]
    for start, stages in starts:
        if candidates[-1][0].interrupted:
            break
        candidates.append(attempt(base, base_model, start, stages))
    interrupted = candidates[-1][0].interrupted
    best, binary = (_best_proven(problem, candidates) if base is problem
                    else _stiffest(candidates))
    base_model.release()

    for level in reversed(levels[:-1]):
        if interrupted:
            best = replace(best, density=_refined(best.density, level))
            continue
        level_model = model if level is problem else fem.Model(level)
        limit = PROMISING * binary.compliance
        refined = []
        for result, own in candidates:
            if own.compliance <= limit and not interrupted:
                source, active = _refined(result.density, level), None
                if level.n_elements > BAND_ELEMENTS and own.feasible:
                    # the 0/1 design is connected, so its surroundings can be solved alone
                    source = _refined(own.design.astype(float), level)
                    active = binary_dilation(source.reshape(level.ny, level.nx) > 0.5,
                                             np.ones((3, 3)), iterations=BAND).ravel()
                refined.append(attempt(level, level_model, _softened(source, level),
                                       optimizer.STAGES_REFINE, active))
                interrupted = refined[-1][0].interrupted
        best, binary = (_best_proven(problem, refined) if level is problem
                        else _stiffest(refined))
        candidates = [(best, binary)]
        level_model.release()
    if interrupted and len(levels) > 1:
        binary = binarize.binarize(problem, model, best.density)
    elif not interrupted and binary.feasible and optimizer.resolves_members(problem):
        for _ in range(FINISHES):
            before = binary.compliance
            best, binary, steps = _finished(problem, model, best, binary, shifted)
            done += steps
            if binary.compliance > before * (1 - FINISH_TOLERANCE):
                break
    return replace(best, iterations=done, interrupted=interrupted or best.interrupted), binary


def _finished(problem: Problem, model: fem.Model, best: OptimizerResult, binary: Binary,
              progress: Progress) -> tuple[OptimizerResult, Binary, int]:
    """The thinned part settled members that are wide enough. Now optimize the actual part from
    there, and thicken the places that became slightly too thin. Also returns the iterations."""
    start = _softened(binary.design.astype(float), problem)
    result = optimizer.run(problem, model, progress, optimizer.STAGES_FINISH, start, thinned=False)
    rough = binarize.binarize(problem, model, result.density)
    if not rough.feasible or result.interrupted:
        return replace(best, interrupted=result.interrupted), binary, result.iterations
    design = members.thickened(problem, rough.design, result.density)
    final = binarize.checked(problem, model, design)
    better = final.feasible and final.compliance < binary.compliance
    return (result, final, result.iterations) if better else (best, binary, result.iterations)


def _stiffest(candidates: list[tuple[OptimizerResult, Binary]]) -> tuple[OptimizerResult, Binary]:
    return min(candidates, key=lambda c: c[1].compliance)


def _best_proven(problem: Problem, candidates: list[tuple[OptimizerResult, Binary]]
                 ) -> tuple[OptimizerResult, Binary]:
    """For the mesh of the certificate: by the proven compliance, because that decides the gap.
    The finite-element value makes thin members look too stiff, so it only decides where the
    proof does not apply. On coarser meshes it is the better guide: the stepped borders that
    make thin members look bad in the proof get finer with the next mesh."""
    if len(candidates) == 1:
        return candidates[0]

    def rank(candidate: tuple[OptimizerResult, Binary]) -> tuple[float, float]:
        binary = candidate[1]
        proven = (shape_bounds.proven_compliance(problem, binary.design) if binary.feasible
                  else None)
        return np.inf if proven is None else proven, binary.compliance
    return min(candidates, key=rank)


def _laminates(base: Problem, spacings: tuple[float, ...]) -> list[NDArray[np.float64]]:
    if base.budget > LAMINATE_BUDGET:
        return []
    coarse = base
    while coarse.n_elements > LAMINATE_ELEMENTS:
        smaller = setup.coarser(coarse)
        if smaller is None:
            break
        coarse = smaller
    return laminate.starts(base, coarse, [s * min(base.nx, base.ny) for s in spacings])


def _refined(density: NDArray[np.float64], level: Problem) -> NDArray[np.float64]:
    coarse = density.reshape(level.ny // 2, level.nx // 2)
    fine: NDArray[np.float64] = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1).ravel()
    return fine


def _softened(density: NDArray[np.float64], level: Problem) -> NDArray[np.float64]:
    grid = gaussian_filter(density.reshape(level.ny, level.nx), START_BLUR)
    out: NDArray[np.float64] = np.clip(grid, *START_RANGE).ravel()
    return out
