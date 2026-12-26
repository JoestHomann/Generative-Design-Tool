"""SIMP topology optimization with a density filter and Heaviside projection.

Minimizes the weighted compliance subject to the material budget. Preserved elements are
fixed solid and keep-out elements fixed empty. The update rule is Optimality Criteria.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import convolve

from . import fem
from .setup import Problem

FloatArray = NDArray[np.float64]
Progress = Callable[[int, float, float, float], None]

PENALTY = 3.0
E_MIN_RATIO = 1e-9
ETA = 0.5
MOVE = 0.2
# Continuation (penalty, projection sharpness). A slow rise of the penalty lets many thin
# members form before the design is forced to 0/1, which avoids poor local optima.
STAGES = ((1.0, 1.0), (1.2, 1.0), (1.4, 1.0), (1.6, 1.0), (1.8, 1.0), (2.0, 1.0), (2.0, 2.0),
          (2.0, 4.0), (2.0, 8.0), (2.0, 16.0), (3.0, 16.0), (3.0, 32.0))
# Second schedule: the penalty reaches 3 before the projection sharpens. Neither schedule is
# better on every part, so small problems try both.
STAGES_PENALTY_FIRST = tuple([(1.0 + k / 4, 1.0) for k in range(9)]
                             + [(3.0, 2.0 ** k) for k in range(1, 6)])
# Schedule for a finer mesh that starts from the design of a coarser one. The penalty drops
# back so that members can still split and move.
STAGES_REFINE = ((2.0, 2.0), (2.0, 4.0), (2.0, 8.0), (2.0, 16.0), (3.0, 16.0), (3.0, 32.0))
STAGE_ITERATIONS = 20
FINAL_STAGE_ITERATIONS = 60
STALL_WINDOW = 10
JUMP_WINDOW = 25
STALL_TOL = 1e-3


@dataclass
class OptimizerResult:
    density: FloatArray  # physical (filtered, projected) densities in [0, 1]
    iterations: int
    converged: bool
    interrupted: bool
    kkt_residual: float
    compliance: float


class DensityFilter:
    """Linear density filter; radius = minimum member size, at least 1.5 elements.

    The filter matrix is symmetric up to the normalization ``total``."""

    def __init__(self, problem: Problem):
        self.shape = (problem.ny, problem.nx)
        radius = max(problem.min_member_size / problem.h, 1.5)
        reach = int(np.ceil(radius)) - 1
        offset = np.arange(-reach, reach + 1)
        self.kernel = np.maximum(0.0, radius - np.hypot(*np.meshgrid(offset, offset)))
        self.total = self._spread(np.ones(problem.n_elements))

    def _spread(self, x: FloatArray) -> FloatArray:
        out: FloatArray = convolve(x.reshape(self.shape), self.kernel, mode="constant").ravel()
        return out

    def forward(self, x: FloatArray) -> FloatArray:
        out: FloatArray = self._spread(x) / self.total
        return out

    def transpose(self, g: FloatArray) -> FloatArray:
        return self._spread(g / self.total)


def _project(xt: FloatArray, beta: float) -> FloatArray:
    d = np.tanh(beta * ETA) + np.tanh(beta * (1 - ETA))
    out: FloatArray = (np.tanh(beta * ETA) + np.tanh(beta * (xt - ETA))) / d
    return out


def _project_grad(xt: FloatArray, beta: float) -> FloatArray:
    d = np.tanh(beta * ETA) + np.tanh(beta * (1 - ETA))
    out: FloatArray = beta * (1 - np.tanh(beta * (xt - ETA)) ** 2) / d
    return out


def run(problem: Problem, model: fem.Model, progress: Progress | None = None,
        stages: tuple[tuple[float, float], ...] = STAGES,
        start: FloatArray | None = None,
        active: NDArray[np.bool_] | None = None) -> OptimizerResult:
    """Optimize, from a uniform density or from ``start`` (densities between 0 and 1).
    Elements outside ``active`` stay empty and are left out of the equations."""
    n = problem.n_elements
    solvable = np.ones(n, dtype=bool) if active is None else active | problem.preserved
    free = problem.free & solvable
    e0 = problem.material.youngs_modulus_MPa
    e_min = E_MIN_RATIO * e0
    filt = DensityFilter(problem)
    target = problem.max_solid / n  # volume fraction of physical densities

    x = np.zeros(n)
    x[problem.preserved] = 1.0
    n_free = int(free.sum())
    x[free] = (problem.max_solid - problem.preserved.sum()) / max(n_free, 1)
    if start is not None:
        x[free] = start[free]

    def physical(xd: FloatArray, beta: float) -> tuple[FloatArray, FloatArray]:
        xt = filt.forward(xd)
        xp = _project(xt, beta)
        xp[problem.preserved] = 1.0
        xp[problem.keep_out | ~solvable] = 0.0
        return xt, xp

    stage, since_stage = 0, 0
    penalty, beta = stages[0]
    lam = 0.0
    dc_x = np.zeros(n)
    dv_x = np.zeros(n)
    compliance = float("nan")
    converged = interrupted = False
    it = 0
    last_complete_x = x.copy()
    history: list[float] = []
    # The last designs of the final stage. At full sharpness the update can jump back and forth
    # between a good and a bad design, so the stiffest of them is returned, not the last.
    recent: deque[tuple[float, FloatArray, FloatArray, FloatArray, float]] = deque(
        maxlen=STALL_WINDOW)
    try:
        while it < problem.settings.max_iterations:
            it += 1
            since_stage += 1
            xt, xp = physical(x, beta)
            sol = model.solve((e_min + xp ** penalty * (e0 - e_min)) * solvable)
            compliance = model.compliance(sol)
            energy = model.element_energy(sol)
            dc_p = -penalty * xp ** (penalty - 1) * (e0 - e_min) * energy
            dp = _project_grad(xt, beta)
            dc_t = dc_p * dp
            dv_t = np.ones(n) * dp
            dc_t[~free] = 0.0
            dv_t[~free] = 0.0
            dc_x = filt.transpose(dc_t)
            dv_x = filt.transpose(dv_t)
            dc_x = np.minimum(dc_x, 0.0)
            dv_x = np.maximum(dv_x, 1e-12)

            lo, hi = 0.0, 1e9 * max(1.0, float(-dc_x[free].min()) if n_free else 1.0)
            xnew = x
            while (hi - lo) / (hi + lo + 1e-300) > 1e-5:
                lam = 0.5 * (lo + hi)
                cand = x.copy()
                step = x[free] * np.sqrt(-dc_x[free] / (dv_x[free] * lam))
                cand[free] = np.clip(step, np.maximum(0.0, x[free] - MOVE),
                                     np.minimum(1.0, x[free] + MOVE))
                if physical(cand, beta)[1].mean() > target:
                    lo = lam
                else:
                    hi = lam
                    xnew = cand
            if stage == len(stages) - 1:
                recent.append((compliance, x.copy(), dc_x, dv_x, lam))
            change = float(np.abs(xnew - x).max()) if n_free else 0.0
            x = xnew
            last_complete_x = x.copy()
            if progress:
                progress(it, compliance, float(physical(x, beta)[1].mean()), change)
            history.append(compliance)
            settled = change < problem.settings.tolerance
            if stage < len(stages) - 1:
                if settled or since_stage >= STAGE_ITERATIONS:
                    stage, since_stage = stage + 1, 0
                    history.clear()  # compliances of different stages are not comparable
                    penalty, beta = stages[stage]
            elif settled or (since_stage > STALL_WINDOW and _stalled(history)) \
                    or since_stage >= FINAL_STAGE_ITERATIONS:
                converged = settled or _stalled(history)
                break
    except KeyboardInterrupt:
        interrupted = True
        x = last_complete_x  # an interrupt mid-iteration must not leave a half-updated x

    if recent:
        compliance, x, dc_x, dv_x, lam = min(recent, key=lambda r: r[0])
    _, xp = physical(x, beta)
    # KKT residual of the final continuous design (bound-projected gradient of the Lagrangian)
    g = dc_x + lam * dv_x
    r = np.where(x <= 1e-3, np.minimum(g, 0.0), np.where(x >= 1 - 1e-3, np.maximum(g, 0.0), g))
    scale = float(np.abs(dc_x[free]).max()) if n_free else 1.0
    kkt = float(np.abs(r[free]).max() / scale) if n_free and scale > 0 else 0.0
    return OptimizerResult(xp, it, converged, interrupted, kkt, compliance)


def _stalled(history: list[float]) -> bool:
    """Compliance changed by less than STALL_TOL (relative) over the last STALL_WINDOW steps, or
    JUMP_WINDOW steps of jumping back and forth have not improved on the best one."""
    if len(history) <= STALL_WINDOW:
        return False
    last = history[-STALL_WINDOW - 1:]
    if max(last) - min(last) <= STALL_TOL * abs(last[-1]):
        return True
    return len(history) > JUMP_WINDOW and (
        min(history[:-JUMP_WINDOW]) - min(history[-JUMP_WINDOW:])
        <= STALL_TOL * abs(min(history)))
