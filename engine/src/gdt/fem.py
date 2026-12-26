"""Plane-stress finite-element model on the structured mesh of square Q4 elements.

Element stiffness is computed with 2x2 Gauss integration. For square elements in 2D the
stiffness matrix does not depend on the element size, only on E, nu and the thickness.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from . import linsolve
from .setup import Problem

FloatArray = NDArray[np.float64]

MAX_RELATIVE_RESIDUAL = 1e-9  # required accuracy of every linear solve (NFR-04)


def element_stiffness(nu: float, thickness: float) -> FloatArray:
    """8x8 stiffness of a square element for E = 1 (multiply by the element's E).

    Node order: bottom-left, bottom-right, top-right, top-left; dofs (x, y) per node.
    """
    d = np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]]) / (1 - nu ** 2)
    ke = np.zeros((8, 8))
    g = 1 / np.sqrt(3)
    corners = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]], dtype=float)
    for xi in (-g, g):
        for eta in (-g, g):
            # derivatives of shape functions w.r.t. natural coords; element side 2 in
            # natural coords maps to side h, and B scales with 1/h while dA scales with h^2,
            # so we use a unit square directly (h cancels).
            dn_dxi = corners[:, 0] * (1 + corners[:, 1] * eta) / 4
            dn_deta = corners[:, 1] * (1 + corners[:, 0] * xi) / 4
            dn_dx, dn_dy = 2 * dn_dxi, 2 * dn_deta  # unit element: x = (xi + 1) / 2
            b = np.zeros((3, 8))
            b[0, 0::2] = dn_dx
            b[1, 1::2] = dn_dy
            b[2, 0::2] = dn_dy
            b[2, 1::2] = dn_dx
            ke += b.T @ d @ b * 0.25  # det J = 1/4 for the unit square
    result: FloatArray = ke * thickness
    return result


def element_dofs(nx: int, ny: int) -> NDArray[np.int64]:
    """(n_elements, 8) global dof indices, element index ey * nx + ex."""
    gx, gy = np.meshgrid(np.arange(nx), np.arange(ny))
    ex, ey = gx.ravel(), gy.ravel()
    nnx = nx + 1
    n0 = ey * nnx + ex
    nodes = np.stack([n0, n0 + 1, n0 + nnx + 1, n0 + nnx], axis=1)
    dofs = np.empty((nx * ny, 8), dtype=np.int64)
    dofs[:, 0::2] = 2 * nodes
    dofs[:, 1::2] = 2 * nodes + 1
    return dofs


def prolonged(u: FloatArray, nx: int, ny: int) -> FloatArray:
    """The same bilinear displacement field on the mesh with half the element size."""
    d = u.reshape(ny + 1, nx + 1, 2)
    rows = np.empty((2 * ny + 1, nx + 1, 2))
    rows[::2], rows[1::2] = d, (d[:-1] + d[1:]) / 2
    out = np.empty((2 * ny + 1, 2 * nx + 1, 2))
    out[:, ::2], out[:, 1::2] = rows, (rows[:, :-1] + rows[:, 1:]) / 2
    return out.ravel()


@dataclass
class Solution:
    displacements: list[FloatArray]  # one full-length vector per load case
    max_relative_residual: float


@dataclass
class _Pattern:
    """Sparsity structure of the free-dof stiffness matrix for one set of non-empty elements."""

    touched_elements: NDArray[np.bool_]
    free: NDArray[np.int64]
    slot: NDArray[np.int64]  # position in the CSR data of each kept element-matrix entry
    element: NDArray[np.int64]
    unit_value: FloatArray
    kept: NDArray[np.bool_]  # which element-matrix entries couple two free dofs
    indices: NDArray[np.int32]
    indptr: NDArray[np.int32]
    solver: linsolve.SpdSolver


class Model:
    """Assembles and solves K(E_e) u = f for a problem's mesh, supports and load cases."""

    def __init__(self, problem: Problem, poissons_ratio: float | None = None):
        self.problem = problem
        nu = problem.material.poissons_ratio if poissons_ratio is None else poissons_ratio
        self.ke = element_stiffness(nu, problem.thickness)
        self.dofs = element_dofs(problem.nx, problem.ny)
        self.forces = [lc.force for lc in problem.load_cases]
        self.weights = np.array([lc.weight for lc in problem.load_cases])
        self._pattern: _Pattern | None = None

    def _structure(self, nonempty: NDArray[np.bool_]) -> _Pattern:
        if self._pattern is not None and np.array_equal(self._pattern.touched_elements, nonempty):
            return self._pattern
        n = self.problem.n_dofs
        elements = np.flatnonzero(nonempty)
        dofs = self.dofs[elements]
        touched = np.zeros(n, dtype=bool)
        touched[dofs.ravel()] = True
        free = np.flatnonzero(touched & ~self.problem.fixed)
        number = np.full(n, -1, dtype=np.int64)
        number[free] = np.arange(free.size)
        i, j = np.triu_indices(8)
        a, b = number[dofs[:, i]], number[dofs[:, j]]
        lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
        keep = lo >= 0
        keys, slot = np.unique(lo[keep] * free.size + hi[keep], return_inverse=True)
        self._pattern = _Pattern(
            nonempty.copy(), free, slot, np.repeat(elements, i.size)[keep],
            np.tile(self.ke[i, j], elements.size)[keep], keep,
            (keys % max(free.size, 1)).astype(np.int32),
            np.searchsorted(keys // max(free.size, 1), np.arange(free.size + 1)).astype(np.int32),
            linsolve.SpdSolver())
        return self._pattern

    def release(self) -> None:
        """Free the factorization, which is large on fine meshes. It is rebuilt when needed."""
        self._pattern = None

    def solve(self, element_modulus: FloatArray) -> Solution:
        p = self._structure(element_modulus > 0)
        data = np.bincount(p.slot, weights=p.unit_value * element_modulus[p.element],
                           minlength=p.indices.size)
        upper = sp.csr_matrix((data, p.indices, p.indptr), shape=(p.free.size, p.free.size))
        rhs = np.stack([f[p.free] for f in self.forces], axis=1)
        x = p.solver.solve(upper, rhs).reshape(rhs.shape)
        residual = np.linalg.norm(linsolve.symmetric_product(upper, x) - rhs, axis=0)
        norm = np.linalg.norm(rhs, axis=0)
        worst = float(np.max(residual / np.where(norm > 0, norm, 1.0)))
        out = []
        for k in range(len(self.forces)):
            u = np.zeros(self.problem.n_dofs)
            u[p.free] = x[:, k]
            out.append(u)
        return Solution(out, worst)

    def solve_columns(self, column_stiffness: FloatArray, density: FloatArray,
                      rhs: FloatArray) -> FloatArray:
        """Solve for one full-length right-hand side with element matrices that are sums over
        ``column_stiffness`` (nx, values, 8, 8), weighted by ``density`` (ny, nx, values)."""
        solid = density.any(axis=2).ravel()
        p = self._structure(solid)
        i, j = np.triu_indices(8)
        entry = np.einsum("rcp,cpk->rck", density, column_stiffness[:, :, i, j]).reshape(-1, i.size)
        values = entry[solid].ravel()[p.kept]
        data = np.bincount(p.slot, weights=values, minlength=p.indices.size)
        upper = sp.csr_matrix((data, p.indices, p.indptr), shape=(p.free.size, p.free.size))
        u = np.zeros(self.problem.n_dofs)
        u[p.free] = p.solver.solve(upper, rhs[p.free][:, None]).ravel()
        return u

    def compliance(self, sol: Solution) -> float:
        return float(sum(w * f @ u for w, f, u in zip(self.weights, self.forces,
                                                       sol.displacements)))

    def element_energy(self, sol: Solution) -> FloatArray:
        """Weighted sum over load cases of u_e^T k0 u_e per element (E = 1)."""
        s = np.zeros(self.problem.n_elements)
        for w, u in zip(self.weights, sol.displacements):
            ue = u[self.dofs]
            s += w * np.einsum("ij,jk,ik->i", ue, self.ke, ue)
        return s
