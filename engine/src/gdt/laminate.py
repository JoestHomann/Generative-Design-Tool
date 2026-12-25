"""Starting designs from the best micro-structured part.

If a part may consist of arbitrarily fine structures, its stiffest form under one load case is
known point by point: bars in the two principal stress directions, with widths that follow from
the stresses (a rank-2 laminate). This module

1. computes that part on a coarse mesh by alternating between stresses and bar widths, and
2. draws it with bars of a finite spacing: for each direction it finds a function whose level
   lines follow the bars and whose gradient sets their spacing.

The result is rough, but it has many well-placed members, which the optimizer rarely finds from
a uniform start when there is little material. It is only a start: nothing about the proof
depends on it.
"""

from __future__ import annotations

import heapq

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray
from scipy.ndimage import gaussian_filter, zoom

from . import fem, linsolve
from .setup import Problem

FloatArray = NDArray[np.float64]

ITERATIONS = 80
LOW = 1e-3          # smallest density of the laminate
SHEAR = 50.0        # keeps the laminate's weak shear stiffness away from zero
SMOOTHING = 3.0     # of the spacing correction, in elements of the coarse mesh
STRETCH = (0.4, 2.5)


def starts(problem: Problem, coarse: Problem, spacings: list[float]) -> list[FloatArray]:
    """0/1 designs on ``problem``'s mesh, each with about the given number of elements from bar
    to bar. Empty for several load cases, where the best laminate has more than two directions."""
    if len(problem.load_cases) != 1:
        return []
    try:
        optimum = _optimum(coarse)
    except RuntimeError:
        return []
    return [_drawn(problem, coarse, optimum, s) for s in spacings]


def _drawn(problem: Problem, coarse: Problem,
           optimum: tuple[FloatArray, FloatArray, FloatArray, FloatArray],
           spacing: float) -> FloatArray:
    density, first, second, angle = optimum
    factor = problem.nx // coarse.nx
    shape = (coarse.ny, coarse.nx)
    density, first, second, angle = (a.reshape(shape) for a in (density, first, second, angle))
    total = np.abs(first) + np.abs(second) + 1e-300
    a, b = np.abs(first) / total, np.abs(second) / total
    # bar widths k a and k b (shares of the spacing) that together cover the density
    k = np.where(a * b > 1e-6, (1 - np.sqrt(np.maximum(0.0, 1 - 4 * a * b * density)))
                 / np.maximum(2 * a * b, 1e-12), density)
    grey = np.clip(4 * density * (1 - density), 1e-2, None)
    level = np.full((problem.ny, problem.nx), -np.inf)
    for normal, width in (((-np.sin(angle), np.cos(angle)), np.minimum(k * a, 1.0)),
                          ((np.cos(angle), np.sin(angle)), np.minimum(k * b, 1.0))):
        gx, gy = _comb(normal[0], normal[1], grey)
        weight = grey * np.where((width > 0.02) & (width < 0.98), 1.0, 0.05)
        phase = _enlarged(_phase(gx, gy, weight), factor) * factor / spacing
        distance = 2 * np.abs(phase - np.floor(phase) - 0.5)
        level = np.maximum(level, _enlarged(width, factor) - distance)
    design = problem.preserved.astype(float)
    free = np.flatnonzero(problem.free)
    room = min(max(problem.room, 0), free.size)
    design[free[np.argsort(-level.ravel()[free], kind="stable")[:room]]] = 1.0
    return design


def _optimum(problem: Problem) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Density, principal stresses and angle of the best rank-2 laminate, per element."""
    n, nu = problem.n_elements, problem.material.poissons_ratio
    dofs = fem.element_dofs(problem.nx, problem.ny)
    free = np.flatnonzero(~problem.fixed)
    number = np.full(problem.n_dofs, -1)
    number[free] = np.arange(free.size)
    i, j = np.triu_indices(8)
    a, b = number[dofs[:, i]], number[dofs[:, j]]
    keep = (a >= 0) & (b >= 0)
    rows, cols = np.minimum(a, b)[keep], np.maximum(a, b)[keep]
    g = 0.5 / np.sqrt(3.0)
    gauss = [_strain_matrix(0.5 + s * g, 0.5 + t * g) for s in (-1, 1) for t in (-1, 1)]
    centre = _strain_matrix(0.5, 0.5)
    solid = np.array([[1, -nu, 0], [-nu, 1, 0], [0, 0, 2 * (1 + nu)]])
    room = problem.budget * n - float(problem.preserved.sum())
    usable = problem.free
    density = np.where(problem.preserved, 1.0, LOW)
    density[usable] = np.clip(room / max(int(usable.sum()), 1), LOW, 1.0)
    stiffness = np.linalg.inv(solid)[None] * density[:, None, None]
    force = problem.load_cases[0].force
    solver = linsolve.SpdSolver()
    first = second = angle = np.zeros(n)
    for _ in range(ITERATIONS):
        ke = sum(np.einsum("ki,nkl,lj->nij", m, stiffness, m) for m in gauss) * 0.25
        upper = sp.csr_matrix((ke[:, i, j][keep], (rows, cols)), shape=(free.size, free.size))
        upper.sort_indices()
        u = np.zeros(problem.n_dofs)
        u[free] = solver.solve(upper, force[free][:, None]).ravel()
        s = np.einsum("nij,jk,nk->ni", stiffness, centre, u[dofs])
        mean, radius = (s[:, 0] + s[:, 1]) / 2, np.hypot((s[:, 0] - s[:, 1]) / 2, s[:, 2])
        first, second = mean + radius, mean - radius
        angle = 0.5 * np.arctan2(2 * s[:, 2], s[:, 0] - s[:, 1])
        size = np.abs(first) + np.abs(second)
        lo, hi = 0.0, float(size.max()) * 1e3
        while hi - lo > 1e-9 * hi:
            mid = 0.5 * (lo + hi)
            lo, hi = ((mid, hi) if np.clip(size[usable] / mid, LOW, 1.0).sum() > room
                      else (lo, mid))
        density[usable] = np.clip(size[usable] / hi, LOW, 1.0)
        share = np.clip(np.abs(first) / np.maximum(size, 1e-300), 0.01, 0.99)
        q = (1 - density) / density
        local = np.repeat(solid[None], n, axis=0)
        local[:, 0, 0] += q / share
        local[:, 1, 1] += q / (1 - share)
        local[:, 2, 2] += q * SHEAR
        c, d = np.cos(angle), np.sin(angle)
        turn = np.stack([np.stack([c**2, d**2, 2 * c * d], axis=1),
                         np.stack([d**2, c**2, -2 * c * d], axis=1),
                         np.stack([-c * d, c * d, c**2 - d**2], axis=1)], axis=1)
        stiffness = np.linalg.inv(np.einsum("nki,nkl,nlj->nij", turn, local, turn))
    return density, first, second, angle


def _strain_matrix(x: float, y: float) -> FloatArray:
    b = np.zeros((3, 8))
    dx = np.array([y - 1, 1 - y, y, -y])
    dy = np.array([x - 1, -x, x, 1 - x])
    b[0, 0::2], b[1, 1::2], b[2, 0::2], b[2, 1::2] = dx, dy, dy, dx
    return b


def _comb(vx: FloatArray, vy: FloatArray, weight: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Bar normals are known up to their sign. Choose the signs so that neighbours agree,
    starting where the direction matters most."""
    ny, nx = vx.shape
    sign = np.zeros((ny, nx))
    done = np.zeros((ny, nx), dtype=bool)
    j, i = divmod(int(np.argmax(weight)), nx)
    sign[j, i] = 1.0
    heap = [(-float(weight[j, i]), j, i)]
    while heap:
        _, j, i = heapq.heappop(heap)
        if done[j, i]:
            continue
        done[j, i] = True
        for b, a in ((j, i + 1), (j + 1, i), (j, i - 1), (j - 1, i)):
            if 0 <= b < ny and 0 <= a < nx and not done[b, a]:
                agree = float((vx[j, i] * vx[b, a] + vy[j, i] * vy[b, a]) * sign[j, i])
                if sign[b, a] == 0:
                    sign[b, a] = 1.0 if agree >= 0 else -1.0
                heapq.heappush(heap, (-float(weight[b, a]) * abs(agree), b, a))
    return vx * sign, vy * sign


def _phase(gx: FloatArray, gy: FloatArray, weight: FloatArray) -> FloatArray:
    """The function whose gradient fits (gx, gy) best, up to a slowly varying stretch."""
    ny, nx = gx.shape
    index = np.arange(nx * ny).reshape(ny, nx)
    a = np.r_[index[:, :-1].ravel(), index[:-1].ravel()]
    b = np.r_[index[:, 1:].ravel(), index[1:].ravel()]
    m, across = a.size, ny * (nx - 1)
    rows = np.arange(m)
    gradient = sp.csr_matrix((np.r_[-np.ones(m), np.ones(m)], (np.r_[rows, rows], np.r_[a, b])),
                             shape=(m, nx * ny))

    def edges(f: FloatArray) -> FloatArray:
        flat = f.ravel()
        out: FloatArray = (flat[a] + flat[b]) / 2
        return out

    w = edges(weight)
    normal = (gradient.T @ sp.diags(w) @ gradient + 1e-9 * sp.eye(nx * ny)).tocsc()
    factors = spla.splu(normal)
    stretch = np.ones_like(gx)
    f = np.zeros_like(gx)
    for _ in range(6):
        target = np.r_[edges(gx * stretch)[:across], edges(gy * stretch)[across:]]
        f = factors.solve(gradient.T @ (w * target)).reshape(ny, nx)
        fy, fx = np.gradient(f)
        stretch = np.clip(gaussian_filter(fx * gx + fy * gy, SMOOTHING), *STRETCH)
        stretch /= np.average(stretch, weights=weight)
    return f


def _enlarged(f: FloatArray, factor: int) -> FloatArray:
    if factor == 1:
        return f
    out: FloatArray = zoom(f, factor, order=1, mode="nearest", grid_mode=True)
    return out
