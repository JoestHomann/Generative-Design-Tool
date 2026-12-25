"""Finds the design on a coarse mesh first and refines it mesh by mesh.

A coarse mesh is cheap and settles where the members go. Each finer mesh starts from that
design, sharpens it and adds thinner members where they help. This is faster than starting on
the fine mesh and also gives stiffer designs. It only affects which design is found: the
certificate is computed on the finest mesh and does not depend on how the design came about.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter

from . import binarize, fem, optimizer, setup
from .binarize import Binary
from .optimizer import OptimizerResult, Progress
from .setup import Problem

BASE_ELEMENTS = 20_000             # the first mesh has at most this many elements if possible
SECOND_SCHEDULE_ELEMENTS = 10_000  # up to this size the first mesh tries both schedules
COARSE_MEMBER_ELEMENTS = 2.5       # member size on the coarser meshes, in their elements
START_BLUR = 1.2                   # in elements of the finer mesh
START_RANGE = (0.02, 0.98)         # the update rule cannot revive elements at exactly zero


def design(problem: Problem, model: fem.Model,
           progress: Progress | None = None) -> tuple[OptimizerResult, Binary]:
    """The optimizer's result on the problem's mesh and the binary design made from it.
    ``max_iterations`` applies to each mesh. Stopping early returns the best design so far."""
    levels = [problem]
    while levels[-1].n_elements > BASE_ELEMENTS:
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

    best = optimizer.run(base, base_model, shifted)
    binary = binarize.binarize(base, base_model, best.density)
    done = best.iterations
    if base.n_elements <= SECOND_SCHEDULE_ELEMENTS and not best.interrupted:
        other = optimizer.run(base, base_model, shifted, optimizer.STAGES_PENALTY_FIRST)
        done += other.iterations
        alternative = binarize.binarize(base, base_model, other.density)
        if alternative.compliance < binary.compliance:
            best, binary = other, alternative
        best = replace(best, interrupted=other.interrupted)
    if base is problem:
        return replace(best, iterations=done), binary

    for level in reversed(levels[:-1]):
        start = _refined(best.density, level)
        if best.interrupted:
            best = replace(best, density=start)
            continue
        level_model = model if level is problem else fem.Model(level)
        best = optimizer.run(level, level_model, shifted, optimizer.STAGES_REFINE,
                             _softened(start, level))
        done += best.iterations
    return replace(best, iterations=done), binarize.binarize(problem, model, best.density)


def _refined(density: NDArray[np.float64], level: Problem) -> NDArray[np.float64]:
    coarse = density.reshape(level.ny // 2, level.nx // 2)
    fine: NDArray[np.float64] = np.repeat(np.repeat(coarse, 2, axis=0), 2, axis=1).ravel()
    return fine


def _softened(density: NDArray[np.float64], level: Problem) -> NDArray[np.float64]:
    grid = gaussian_filter(density.reshape(level.ny, level.nx), START_BLUR)
    out: NDArray[np.float64] = np.clip(grid, *START_RANGE).ravel()
    return out
