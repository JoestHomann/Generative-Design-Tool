"""Sideways buckling of a flat plate: Kirchhoff plate bending with the 12-parameter
nonconforming rectangular element (Adini, Clough, Melosh) and the matching geometric stiffness.

Degrees of freedom per node: deflection w, dw/dx, dw/dy. Node order as in ``fem``."""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]

NEGLIGIBLE = 1e-6  # compression this small next to the tension does not count
# exponents (x, y) of the polynomial basis
_TERMS = ((0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3),
          (3, 1), (1, 3))


def _basis(x: float, y: float, dx: int, dy: int) -> FloatArray:
    out = np.zeros(12)
    for k, (a, b) in enumerate(_TERMS):
        if a >= dx and b >= dy:
            ca = np.prod(np.arange(a - dx + 1, a + 1)) if dx else 1
            cb = np.prod(np.arange(b - dy + 1, b + 1)) if dy else 1
            out[k] = ca * cb * x ** (a - dx) * y ** (b - dy)
    return out


def element_matrices(h: float, nu: float) -> tuple[FloatArray, FloatArray]:
    """Bending stiffness for flexural rigidity 1, and the geometric stiffness (3, 12, 12) for a
    membrane force per length of 1 in xx, yy and xy."""
    corners = ((0.0, 0.0), (h, 0.0), (h, h), (0.0, h))
    rows = [_basis(x, y, *d) for x, y in corners for d in ((0, 0), (1, 0), (0, 1))]
    shape = np.linalg.inv(np.array(rows))
    d = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    points, weights = np.polynomial.legendre.leggauss(4)
    k, g = np.zeros((12, 12)), np.zeros((3, 12, 12))
    for xi, wx in zip(points, weights):
        for eta, wy in zip(points, weights):
            x, y, w = h * (1 + xi) / 2, h * (1 + eta) / 2, wx * wy * h * h / 4
            b = np.stack([_basis(x, y, 2, 0), _basis(x, y, 0, 2),
                          2 * _basis(x, y, 1, 1)]) @ shape
            k += w * b.T @ d @ b
            gx, gy = _basis(x, y, 1, 0) @ shape, _basis(x, y, 0, 1) @ shape
            g[0] += w * np.outer(gx, gx)
            g[1] += w * np.outer(gy, gy)
            g[2] += w * (np.outer(gx, gy) + np.outer(gy, gx))
    return k, g


class Buckling:
    """Smallest load factor at which a plate of thickness 1 mm buckles sideways."""

    def __init__(self, nx: int, ny: int, h: float, youngs_modulus: float, nu: float,
                 fixed: NDArray[np.bool_]):
        """``fixed`` marks the suppressed degrees of freedom, 3 per node."""
        self.k, self.g = element_matrices(h, nu)
        self.k *= youngs_modulus / (12 * (1 - nu ** 2))
        e = np.arange(nx * ny)
        n0 = (e // nx) * (nx + 1) + e % nx
        nodes = np.stack([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1], axis=1)
        self.dofs = (3 * nodes[:, :, None] + np.arange(3)).reshape(nx * ny, 12)
        self.fixed = fixed
        node = np.arange((nx + 1) * (ny + 1))
        self.xy = np.stack([(node % (nx + 1)) * h, (node // (nx + 1)) * h], axis=1)

    def factor(self, bending: FloatArray, forces: list[FloatArray]) -> float:
        """``bending``: bending stiffness of each element relative to a full plate of 1 mm.
        ``forces``: membrane force per length (n_elements, 3) of each load case. Returns
        0 if the plate can move sideways freely and infinity if no load case can make it buckle."""
        used = np.flatnonzero(bending > 0)
        dofs = self.dofs[used]
        active = np.zeros(self.fixed.size, dtype=bool)
        active[dofs.ravel()] = True
        if not self._held(active):
            return 0.0
        free = np.flatnonzero(active & ~self.fixed)
        number = np.full(self.fixed.size, -1)
        number[free] = np.arange(free.size)
        ix = number[dofs]
        rows, cols = np.repeat(ix, 12, axis=1).ravel(), np.tile(ix, (1, 12)).ravel()
        keep = (rows >= 0) & (cols >= 0)

        def assemble(values: FloatArray) -> sp.csc_matrix:
            return sp.csc_matrix((values.ravel()[keep], (rows[keep], cols[keep])),
                                 shape=(free.size, free.size))

        k = assemble(bending[used, None, None] * self.k)
        solve = spla.LinearOperator(k.shape, matvec=spla.splu(k).solve, dtype=np.float64)
        lowest = np.inf
        start = np.random.default_rng(0).standard_normal(free.size)
        for n in forces:
            kg = assemble(np.einsum("ek,kij->eij", n[used], self.g))
            scale = abs(float(self._extreme(kg, k, solve, start, "LM", 1e-2)))
            if scale == 0:
                continue
            # The shift keeps the wanted eigenvalue away from zero, where the iteration stalls.
            try:
                top = float(self._extreme(scale * k - kg, k, solve, start, "LA", 1e-8)) - scale
            except spla.ArpackNoConvergence:  # many eigenvalues close together, as in tension
                top = self._bisect(k, kg, scale)
            if top > NEGLIGIBLE * scale:
                lowest = min(lowest, 1 / top)
        return lowest

    @staticmethod
    def _bisect(k: Any, kg: Any, scale: float) -> float:
        """Largest eigenvalue between NEGLIGIBLE * scale and 1.1 * scale, or 0 if there is
        none above. Below the buckling load every pivot of the stiffness is positive."""
        def holds(top: float) -> bool:
            lu = spla.splu((k + kg / top).tocsc(), permc_spec="MMD_AT_PLUS_A",
                           diag_pivot_thresh=0.0, options={"SymmetricMode": True})
            return bool(np.all(lu.U.diagonal() > 0))

        low, high = NEGLIGIBLE * scale, 1.1 * scale
        if holds(low):
            return 0.0
        while high / low > 1 + 1e-7:
            middle = float(np.sqrt(low * high))
            low, high = (low, middle) if holds(middle) else (middle, high)
        return high

    @staticmethod
    def _extreme(a: Any, k: Any, solve: Any, start: FloatArray, which: str, tol: float) -> float:
        find: Any = spla.eigsh
        values = find(a, k=1, M=k, Minv=solve, which=which, v0=start, tol=tol,
                      return_eigenvectors=False)
        return float(values[0])

    def _held(self, active: NDArray[np.bool_]) -> bool:
        """The sideways supports stop translation and both tilts."""
        node, kind = np.divmod(np.flatnonzero(active & self.fixed), 3)
        x, y = self.xy[node, 0], self.xy[node, 1]
        one, zero = np.ones(node.size), np.zeros(node.size)
        rows = np.where((kind == 0)[:, None], np.stack([one, x, y], axis=1),
                        np.where((kind == 1)[:, None], np.stack([zero, one, zero], axis=1),
                                 np.stack([zero, zero, one], axis=1)))
        return node.size > 0 and int(np.linalg.matrix_rank(rows)) == 3
