"""Sharpens both bounds on meshes finer than the design's, without solving any equations.

Every equilibrated stress field gives an upper bound and every displacement field a lower
bound, solved or not. So both proof fields are carried over to a mesh with half the element
size, where they are the same functions, and then improved by a few steps of the conjugate
gradient method. What the coarser mesh misses is local (corners of the stepped borders), so
few steps suffice. The steps need no matrices, hence little memory.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from . import faded_bound
from .faded_bound import Fade, FadedBound, Relaxation
from .filling import fill

FloatArray = NDArray[np.float64]

BLOCK = 60_000        # elements handled at once
STRESS_STEPS = 40
ROUNDS = 12           # density updates of the lower bound
AVERAGED = 5          # of them, the last ones
LEVELS = np.array([-0.15, -0.08, -0.04, -0.02, -0.01, -0.005, -0.002, 0.0, 0.002, 0.005, 0.01,
                   0.02, 0.04, 0.08, 0.15])   # tried around the last level
STEPS = 15            # conjugate gradient steps per round


def halved_airy(phi: FloatArray, nx: int, ny: int) -> FloatArray:
    """The same stress field on the mesh with half the element size. Coordinates count
    elements and G stays the same, so the Airy function doubles."""
    f = phi.reshape(ny + 1, nx + 1, 2, 2)      # derivatives in y, x
    f = _halved_cubic(f)                        # along x
    f = _halved_cubic(f.transpose(1, 0, 3, 2)).transpose(1, 0, 3, 2)
    out: FloatArray = 2 * f.reshape(-1)
    return out


def _halved_cubic(f: FloatArray) -> FloatArray:
    """Inserts midpoints along axis 1; the last axis holds value and slope along it."""
    a, b = f[:, :-1], f[:, 1:]
    out = np.empty((f.shape[0], 2 * f.shape[1] - 1, *f.shape[2:]))
    out[:, ::2] = f
    out[:, 1::2, ..., 0] = (a[..., 0] + b[..., 0]) / 2 + (a[..., 1] - b[..., 1]) / 8
    out[:, 1::2, ..., 1] = 1.5 * (b[..., 0] - a[..., 0]) - (a[..., 1] + b[..., 1]) / 4
    out[..., 1] /= 2                            # slopes per halved element
    return out


def _descend(apply: Callable[[FloatArray], FloatArray], diagonal: FloatArray, x: FloatArray,
             residual: FloatArray, steps: int) -> FloatArray:
    """Conjugate gradients with diagonal scaling."""
    z = residual / diagonal
    direction, rz = z.copy(), float(residual @ z)
    for _ in range(steps):
        if rz <= 0:
            break
        image = apply(direction)
        a = rz / float(direction @ image)
        x = x + a * direction
        residual = residual - a * image
        z = residual / diagonal
        new = float(residual @ z)
        direction, rz = z + new / rz * direction, new
    return x


def improved_airy(offset: FloatArray, basis: object, groups: int, element_dofs: NDArray[np.int64],
                  ke: FloatArray, phi: FloatArray) -> FloatArray:
    """Unknowns of an Airy field (see shape_bounds._AirySpace) better than ``phi``."""
    b = basis.tocsr()  # type: ignore[attr-defined]
    bt = b.T.tocsr()
    dofs = element_dofs.astype(np.int32)
    n = offset.size
    parts = np.array_split(np.arange(len(dofs)), max(1, len(dofs) // BLOCK))

    def stiffness(v: FloatArray) -> FloatArray:
        out = np.zeros(n)
        for part in parts:
            d = dofs[part]
            out += np.bincount(d.ravel(), weights=(v[d] @ ke).ravel(), minlength=n)
        return out

    own = np.bincount(dofs.ravel(), weights=np.tile(np.diag(ke), len(dofs)), minlength=n)
    diagonal = np.asarray(bt.multiply(bt) @ own).ravel()
    y = np.zeros(b.shape[1])
    nodal = b[:, groups:].tocoo()
    y[groups + nodal.col] = phi[nodal.row]
    if groups:
        shared = b[:, :groups]
        rows = np.unique(shared.nonzero()[0])
        y[:groups] = np.linalg.lstsq(shared[rows].toarray(), phi[rows] - offset[rows],
                                     rcond=None)[0]
    residual = -(bt @ stiffness(offset + b @ y))
    return _descend(lambda v: bt @ stiffness(b @ v), diagonal, y, residual, STRESS_STEPS)


class _FineCase:
    """One load case of the relaxation, evaluated in blocks of element rows."""

    def __init__(self, case: faded_bound._Case, fade: Fade, u: FloatArray):
        self.case, self.fade, self.u = case, fade, u
        self.nx, self.ny = case.nx, case.ny
        m = case.materials(fade)
        if m is None:
            raise ValueError("the translation is not admissible")
        self.m = m
        self.constant = 0.0
        c = self.m.stiffness[faded_bound._CENTRE]
        self.b = [faded_bound._strain_matrix(x, y) for x, y in faded_bound._GAUSS]
        self.ke = sum(0.25 * np.einsum("ka,cki,ib->cab", b, c, b) for b in self.b)
        self.cb = [np.einsum("cij,ib->cjb", c, b) for b in self.b]   # c symmetric
        self.c = c
        for rows in self.blocks():
            self.constant += case.prestrain(fade, self.m, rows)[2]

    def blocks(self) -> Iterator[slice]:
        size = max(1, BLOCK // self.nx)
        for start in range(0, self.ny, size):
            yield slice(start, min(start + size, self.ny))

    def gather(self, u: FloatArray, rows: slice) -> FloatArray:
        d = u.reshape(self.ny + 1, self.nx + 1, 2)[rows.start:rows.stop + 1]
        return np.concatenate([d[:-1, :-1], d[:-1, 1:], d[1:, 1:], d[1:, :-1]], axis=2)

    def scatter(self, out: FloatArray, rows: slice, f: FloatArray) -> None:
        d = out.reshape(self.ny + 1, self.nx + 1, 2)[rows.start:rows.stop + 1]
        d[:-1, :-1] += f[..., 0:2]
        d[:-1, 1:] += f[..., 2:4]
        d[1:, 1:] += f[..., 4:6]
        d[1:, :-1] += f[..., 6:8]

    def _loads(self, rows: slice) -> tuple[FloatArray, FloatArray]:
        lower, upper, _ = self.case.prestrain(self.fade, self.m, rows)
        load, own = 0.0, 0.0
        for (_, y), cb in zip(faded_bound._GAUSS, self.cb):
            e = lower * (1 - y) + upper * y
            load = load + 0.25 * np.einsum("rcj,cjb->rcb", e, cb)
            own = own + 0.25 * np.einsum("rci,cij,rcj->rc", e, self.c, e)
        return np.asarray(load), np.asarray(own)

    def improve(self, density: FloatArray, free: NDArray[np.bool_]) -> None:
        """Conjugate gradient steps for fixed densities of shape (ny, nx)."""
        n = self.u.size

        def apply(v: FloatArray) -> FloatArray:
            out = np.zeros(n)
            for rows in self.blocks():
                f = np.einsum("rci,cij->rcj", self.gather(v, rows), self.ke)
                self.scatter(out, rows, f * density[rows][..., None])
            out[~free] = 0.0
            return out

        rhs, diagonal = self.case.force.copy(), np.zeros(n)
        own = np.einsum("cii->ci", self.ke)
        for rows in self.blocks():
            x = density[rows][..., None]
            self.scatter(rhs, rows, self._loads(rows)[0] * x)
            self.scatter(diagonal, rows, own[None] * x)
        rhs[~free] = 0.0
        diagonal[~free] = 1.0
        diagonal[diagonal == 0] = 1.0
        self.u = _descend(apply, diagonal, self.u, rhs - apply(self.u), STEPS)

    def energy(self, rows: slice) -> FloatArray:
        ue = self.gather(self.u, rows)
        load, own = self._loads(rows)
        out: FloatArray = (np.einsum("rci,cij,rcj->rc", ue, self.ke, ue, optimize=True)
                           - 2 * np.sum(ue * load, axis=-1) + own)
        return out

    def samples(self, rows: slice) -> FloatArray:
        lower, upper, _ = self.case.prestrain(self.fade, self.m, rows)
        ue = self.gather(self.u, rows)
        grid = faded_bound._GRID
        out = np.empty((*ue.shape[:2], len(grid), len(grid)))
        for a, x in enumerate(grid):
            for b, y in enumerate(grid):
                d = ue @ faded_bound._strain_matrix(x, y).T - (lower * (1 - y) + upper * y)
                out[:, :, a, b] = np.einsum("rci,cij,rcj->rc", d, self.m.stiffness[a], d,
                                            optimize=True)
        return out


def improved_bound(fine: Relaxation, fades: list[Fade], us: list[FloatArray],
                   density: FloatArray, level: float) -> tuple[FadedBound, FloatArray]:
    """The best bound found from displacements ``us`` and densities (ny, nx) taken over from a
    coarser mesh, and the densities to go on with."""
    problem = fine.problem
    cases = [_FineCase(c, f, u) for c, f, u in zip(fine.cases, fades, us)]
    free = ~problem.fixed
    best = _bound(fine, cases, fades, level)
    kept = density
    mean = [np.zeros_like(u) for u in us]
    for k in range(ROUNDS):
        for c in cases:
            c.improve(density, free)
        found = _bound(fine, cases, fades, best.level)
        if found.value > best.value:
            best, kept = found, density
        if k >= ROUNDS - AVERAGED:
            for m, c in zip(mean, cases):
                m += c.u / AVERAGED
        density = _updated(fine, cases, density)
    # The rounds end up swinging around the optimum. The bound is concave in the displacements,
    # so their mean is at least as good as the rounds are on average, and usually better.
    for m, c in zip(mean, cases):
        c.u = m
    found = _bound(fine, cases, fades, best.level)
    return (found if found.value > best.value else best), kept


def _updated(fine: Relaxation, cases: list[_FineCase], density: FloatArray) -> FloatArray:
    energy = np.empty_like(density)
    for rows in cases[0].blocks():
        energy[rows] = sum(c.case.weight * c.energy(rows) for c in cases)
    free = fine.active & fine.usable
    if not free.any() or fine.room >= free.sum():
        return density
    x = density[free]
    rate = x * np.maximum(energy[free], 1e-300) ** faded_bound.UPDATE_POWER
    out = density.copy()
    out[free] = fill(rate, np.maximum(1e-5, x - 0.3), np.minimum(1.0, x + 0.3), fine.room)
    return out


def _bound(fine: Relaxation, cases: list[_FineCase], fades: list[Fade],
           level: float) -> FadedBound:
    """The certified expression at the best of several levels near ``level``."""
    levels = level * (1 + LEVELS)
    solid, over = 0.0, np.zeros(levels.size)
    weights = faded_bound._WEIGHTS
    for rows in cases[0].blocks():
        samples = np.sum([c.case.weight * c.samples(rows) for c in cases], axis=0)
        solid += float(np.sum(samples[fine.preserved[rows]] * weights))
        inside = samples[fine.usable[rows]]
        inside = inside[inside.max(axis=(1, 2)) > levels[0]]
        over += [float(np.sum(np.maximum(inside - v, 0.0) * weights)) for v in levels]
    spent = levels * fine.room + over
    k = int(np.argmin(spent))
    known = sum(c.case.weight * (2 * fine.work(i, c.u) + c.constant + c.case.loads.known(f))
                for i, (c, f) in enumerate(zip(cases, fades)))
    return FadedBound(float(known) - solid - float(spent[k]), fine.stretch, list(fades),
                      float(levels[k]), [c.u for c in cases],
                      [c.case.reference[:, np.diff(f.kappa) != 0] for c, f in zip(cases, fades)])


