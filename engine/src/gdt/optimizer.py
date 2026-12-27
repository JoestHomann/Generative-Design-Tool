"""SIMP topology optimization with a density filter and Heaviside projection.

Minimizes the weighted compliance subject to the material budget. Preserved elements are
fixed solid and keep-out elements fixed empty. The update rule is Optimality Criteria.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.ndimage import convolve

from . import events, fem
from .setup import Problem

FloatArray = NDArray[np.float64]
Progress = Callable[[int, float, float, float], None]

PENALTY = 3.0
E_MIN_RATIO = 1e-9
ETA = 0.5
ETA_ERODED = 0.65    # threshold of the thinned part, see run()
ERODE_FROM = 3.0     # minimum member size in elements from which it is used
VOLUME_TOL = 1e-5
DIRECT_KERNEL = 100  # entries; larger filters use the FFT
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
# Last schedule for the actual part after the thinned one settled the members.
STAGES_FINISH = ((3.0, 8.0), (3.0, 32.0))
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
        self.transform: Any = None
        self.total = self._spread(np.ones(problem.n_elements))

    def _spread(self, x: FloatArray) -> FloatArray:
        grid = x.reshape(self.shape)
        if self.kernel.size <= DIRECT_KERNEL:
            out: FloatArray = convolve(grid, self.kernel, mode="constant").ravel()
            return out
        if self.transform is None:  # direct convolution is slow for large members
            self.size = [next_fast_len(n + self.kernel.shape[0] - 1, True) for n in self.shape]
            self.transform = rfft2(self.kernel, self.size, workers=-1)
        reach = self.kernel.shape[0] // 2
        full = irfft2(rfft2(grid, self.size, workers=-1) * self.transform, self.size, workers=-1)
        out = full[reach:reach + self.shape[0], reach:reach + self.shape[1]].ravel()
        return out

    def forward(self, x: FloatArray) -> FloatArray:
        out: FloatArray = np.clip(self._spread(x) / self.total, 0.0, 1.0)  # FFT rounding
        return out

    def transpose(self, g: FloatArray) -> FloatArray:
        return self._spread(g / self.total)


def _project(xt: FloatArray, beta: float, eta: float = ETA) -> FloatArray:
    d = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    out: FloatArray = (np.tanh(beta * eta) + np.tanh(beta * (xt - eta))) / d
    return out


def _project_grad(xt: FloatArray, beta: float, eta: float = ETA) -> FloatArray:
    d = np.tanh(beta * eta) + np.tanh(beta * (1 - eta))
    out: FloatArray = beta * (1 - np.tanh(beta * (xt - eta)) ** 2) / d
    return out


def resolves_members(problem: Problem) -> bool:
    """Whether the mesh is fine enough to control the minimum member size."""
    return problem.min_member_size >= ERODE_FROM * problem.h


def run(problem: Problem, model: fem.Model, progress: Progress | None = None,
        stages: tuple[tuple[float, float], ...] = STAGES,
        start: FloatArray | None = None,
        active: NDArray[np.bool_] | None = None, thinned: bool = True) -> OptimizerResult:
    """Optimize, from a uniform density or from ``start`` (densities between 0 and 1).
    Elements outside ``active`` stay empty and are left out of the equations.

    The filter alone does not keep members from getting thinner than the minimum size. So if
    the mesh resolves that size, the stiffness is computed for a thinned part (projection with a
    higher threshold), while the budget counts the actual one. A member below the minimum size
    vanishes in the thinned part and is not worth its material. ``thinned`` switches this off."""
    n = problem.n_elements
    solvable = np.ones(n, dtype=bool) if active is None else active | problem.preserved
    free = problem.free & solvable
    e0 = problem.material.youngs_modulus_MPa
    e_min = E_MIN_RATIO * e0
    filt = DensityFilter(problem)
    eta = ETA_ERODED if thinned and resolves_members(problem) else ETA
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
    lam, factor = 0.0, 1.0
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
            xe = xp
            if eta != ETA:
                xe = np.where(free, _project(xt, beta, eta), xp)
            sol = model.solve((e_min + xe ** penalty * (e0 - e_min)) * solvable)
            compliance = model.compliance(sol)
            energy = model.element_energy(sol)
            dc_p = -penalty * xe ** (penalty - 1) * (e0 - e_min) * energy
            dp = _project_grad(xt, beta)
            dc_t = dc_p * _project_grad(xt, beta, eta)
            dv_t = np.ones(n) * dp
            dc_t[~free] = 0.0
            dv_t[~free] = 0.0
            dc_x = filt.transpose(dc_t)
            dv_x = filt.transpose(dv_t)
            dc_x = np.minimum(dc_x, 0.0)
            dv_x = np.maximum(dv_x, 1e-12)

            rate = x[free] * np.sqrt(-dc_x[free] / dv_x[free])
            low, high = np.maximum(0.0, x[free] - MOVE), np.minimum(1.0, x[free] + MOVE)

            def updated(factor: float) -> FloatArray:
                cand = x.copy()
                cand[free] = np.clip(factor * rate, low, high)
                return cand
            factor = _factor_for_volume(
                lambda f: float(physical(updated(f), beta)[1].mean()) - target, factor, target)
            xnew, lam = updated(factor), 1.0 / factor ** 2
            if stage == len(stages) - 1:
                recent.append((compliance, x.copy(), dc_x, dv_x, lam))
            change = float(np.abs(xnew - x).max()) if n_free else 0.0
            x = xnew
            last_complete_x = x.copy()
            if progress:
                progress(it, compliance, float(physical(x, beta)[1].mean()), change)
            events.emit(events.Design(problem.nx, problem.ny, xp))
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


def _factor_for_volume(excess: Callable[[float], float], start: float, target: float) -> float:
    """The factor at which the growing function ``excess`` crosses zero, by false position from
    a bracket around ``start``. Each evaluation filters the design, so few are used."""
    lo = hi = start
    at_lo = at_hi = excess(start)
    for _ in range(80):
        if at_hi >= 0 >= at_lo:
            break
        if at_hi < 0:
            lo, at_lo = hi, at_hi
            hi *= 1.3
            at_hi = excess(hi)
        else:
            hi, at_hi = lo, at_lo
            lo /= 1.3
            at_lo = excess(lo)
    else:
        return start  # the budget cannot be met within the move limits
    for _ in range(40):
        if at_lo >= -VOLUME_TOL * target:
            break
        # weights halved on the side that does not move (Illinois rule)
        mid = (lo * at_hi - hi * at_lo) / (at_hi - at_lo)
        at_mid = excess(mid)
        if at_mid > 0:
            hi, at_hi, at_lo = mid, at_mid, at_lo / 2 if at_lo < -2 * VOLUME_TOL * target else at_lo
        else:
            lo, at_lo, at_hi = mid, at_mid, at_hi / 2
        if hi - lo <= 1e-12 * hi:
            break
    return lo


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
