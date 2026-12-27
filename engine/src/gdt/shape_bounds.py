"""Bounds on the exact plane-stress compliance that hold for every shape in the envelope.

The claim. Let V be the material budget times the envelope area. Among ALL shapes in the
envelope with area at most V (any topology, any fineness, not tied to a mesh) that contain
the preserved regions and avoid the keep-out regions, none has an exact linear-elastic
compliance below the lower bound; the returned design's exact compliance is at most the
upper bound. Both are certified by explicit fields that are easy to re-check.

Upper bound (complementary energy). Any stress field that is in equilibrium with the loads
and zero outside the material gives an energy at or above the exact compliance. Stresses come
from an Airy function phi (sxx = phi_yy, syy = phi_xx, sxy = -phi_xy), interpolated with
C1 bicubic Hermite elements, so equilibrium holds exactly. In empty elements phi is affine.

Lower bound (relaxation plus translation). Write a_nu(s) = sxx^2 + syy^2 - 2 nu sxx syy
+ 2 (1 + nu) sxy^2 for E t times the stress energy density. For any other nu' in (-1, 1)

    a_nu(s) = a_nu'(s) + 2 (nu' - nu) det s.

The integral of det s over the envelope is a null Lagrangian: with s from an Airy function it
equals half the signed area swept by the cumulative boundary force G (ds G = traction),
B = 1/2 * integral of G x dG, which depends on boundary forces only. If every support is a
roller, its reactions run back and forth along one line and add no area beyond the known
resultants, so B is a known number. Hence for every shape

    compliance = [compliance of the same shape with Poisson's ratio nu'] + 2 (nu' - nu) B/(E t),

and the bracket is bounded below by the convex relaxation with nu': for any displacement u
that vanishes on the supports and any lambda >= 0,

    bracket >= 2 * work(u) - lambda V - integral over the free area of max(w(u) - lambda, 0)
               - integral over the preserved area of w(u),

w being the strain energy density (doubled) of solid material. With clamped supports B is not
known; faded_bound.py covers them. The best nu' is found by search; every value gives a valid
bound.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

from . import faded_bound, fem, linsolve, refine, section_force, topology
from .filling import fill
from .setup import Problem, coarser, finer

FloatArray = NDArray[np.float64]
BoolArray = NDArray[np.bool_]

SAMPLES = 5            # sample points per element direction for the energy integral
SEARCH_ELEMENTS = 5000  # nu' is searched on a coarsened mesh of about this size
FADED_SEARCH_ELEMENTS = 1500
STRETCHES = 3           # support-free stretches that are tried, longest first
DIRECT_ELEMENTS = 60_000   # finer meshes improve the fields of the next coarser one instead
NU_LIMIT = 0.95
RELAXED_ITERATIONS = 60
RELAXED_TOL = 1e-3

_G, _W = np.polynomial.legendre.leggauss(4)
_G, _W = (_G + 1) / 2, _W / 2


class NotApplicable(Exception):
    """The setup or design is outside what the shape-independent proof covers."""


# ---------------------------------------------------------------- boundary description


@dataclass
class _Edge:
    """Unit boundary edge, counter-clockwise. Coordinates are in element widths."""

    a: tuple[int, int]
    b: tuple[int, int]
    fix: str                 # '', 'x', 'y' or 'xy'
    force: FloatArray        # total force on the edge, N
    slope_a: float = 0.0     # tangential force density at the two ends (see _tangential)
    slope_b: float = 0.0

    @property
    def tangent(self) -> FloatArray:
        return np.array([self.b[0] - self.a[0], self.b[1] - self.a[1]], dtype=float)

    @property
    def normal(self) -> FloatArray:
        t = self.tangent
        return np.array([t[1], -t[0]])


def _hermite(x: float) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Cubic Hermite functions (value 0, slope 0, value 1, slope 1) and two derivatives."""
    return (np.array([1 - 3 * x**2 + 2 * x**3, x - 2 * x**2 + x**3,
                      3 * x**2 - 2 * x**3, x**3 - x**2]),
            np.array([-6 * x + 6 * x**2, 1 - 4 * x + 3 * x**2, 6 * x - 6 * x**2,
                      3 * x**2 - 2 * x]),
            np.array([-6 + 12 * x, -4 + 6 * x, 6 - 12 * x, -2 + 6 * x]))


def boundary(problem: Problem) -> list[list[_Edge]]:
    """Boundary edges per load case. Raises NotApplicable for point loads and supports that
    are single points or lie inside the envelope."""
    nx, ny, h = problem.nx, problem.ny, problem.h
    corners = ([(i, 0) for i in range(nx)] + [(nx, j) for j in range(ny)]
               + [(i, ny) for i in range(nx, 0, -1)] + [(0, j) for j in range(ny, 0, -1)])
    pairs = [(corners[k], corners[(k + 1) % len(corners)]) for k in range(len(corners))]
    side = ["bottom" if a[1] == b[1] == 0 else "right" if a[0] == b[0] == nx
            else "top" if a[1] == b[1] == ny else "left" for a, b in pairs]
    fix = ["" for _ in pairs]
    covered = np.zeros_like(problem.fixed)
    for sup in problem.raw["supports"]:
        def inside(p: tuple[int, int], s: dict[str, Any] = sup) -> bool:
            tol = 1e-6 * h
            return bool(s["x_mm"] - tol <= p[0] * h <= s["x_mm"] + s["width_mm"] + tol
                        and s["y_mm"] - tol <= p[1] * h <= s["y_mm"] + s["height_mm"] + tol)
        for k, (a, b) in enumerate(pairs):
            if inside(a) and inside(b):
                fix[k] = "".join(c for c in "xy" if c in fix[k] or c in sup["fix"])
                for p in (a, b):
                    node = p[1] * (nx + 1) + p[0]
                    for c in sup["fix"]:
                        covered[2 * node + "xy".index(c)] = True
    if np.any(problem.fixed & ~covered):
        raise NotApplicable("a support is a single point or lies inside the envelope; the exact "
                            "deflection there is infinite or not covered. Give supports a "
                            "length along the envelope's boundary")
    cases = []
    for lc in problem.raw["load_cases"]:
        force = np.zeros((len(pairs), 2))
        for ld in lc["loads"]:
            if ld["type"] != "edge":
                raise NotApplicable("a point load deflects a real part infinitely at that "
                                    "point; use an edge load with a length instead")
            lo, hi = ld["from_mm"] / h, ld["to_mm"] / h
            if abs(lo - round(lo)) > 1e-6 or abs(hi - round(hi)) > 1e-6:
                raise NotApplicable("an edge load does not start and end on element borders")
            limit = nx if ld["edge"] in ("bottom", "top") else ny
            lo, hi = max(round(lo), 0), min(round(hi), limit)
            for k, (a, b) in enumerate(pairs):
                axis = 0 if ld["edge"] in ("bottom", "top") else 1
                if side[k] == ld["edge"] and lo <= min(a[axis], b[axis]) < hi:
                    force[k] += np.array([ld["fx_N"], ld["fy_N"]]) / (hi - lo)
        if any(fix[k] and force[k].any() for k in range(len(pairs))):
            raise NotApplicable("an edge load overlaps a support")
        cases.append(_tangential([_Edge(a, b, f, q) for (a, b), f, q in
                                  zip(pairs, fix, force)]))
    if not any(fix) or all(fix):
        raise NotApplicable("the boundary needs both supported and free parts")
    return cases


def _tangential(edges: list[_Edge]) -> list[_Edge]:
    """Tangential edge loads are uniform but ramp to zero across the first and last element
    of the loaded length (same total), because shear stress must vanish at a free corner."""
    out = []
    for k, e in enumerate(edges):
        shear = float(e.force @ e.tangent)

        def same(other: _Edge, e: _Edge = e, shear: float = shear) -> bool:
            return (not other.fix and np.array_equal(other.tangent, e.tangent)
                    and abs(float(other.force @ e.tangent) - shear) <= 1e-12 * abs(shear))
        out.append(replace(e, slope_a=shear if same(edges[k - 1]) else 0.0,
                           slope_b=shear if same(edges[(k + 1) % len(edges)]) else 0.0))
    return out


def _traction(e: _Edge, x: float) -> FloatArray:
    """Force density at position x in [0, 1] along the edge (N per element width)."""
    d = _hermite(x)[1]
    shear = float(e.force @ e.tangent) * d[2] + e.slope_a * d[1] + e.slope_b * d[3]
    out: FloatArray = float(e.force @ e.normal) * e.normal + shear * e.tangent
    return out


def _cumulative(e: _Edge, x: float) -> FloatArray:
    v = _hermite(x)[0]
    shear = float(e.force @ e.tangent) * v[2] + e.slope_a * v[1] + e.slope_b * v[3]
    out: FloatArray = float(e.force @ e.normal) * x * e.normal + shear * e.tangent
    return out


def determinant_integral(edges: list[_Edge]) -> float | None:
    """B, the integral of det(stress) over the envelope, if the supports determine it: exactly
    one straight roller holding x and one holding y. None otherwise."""
    runs: list[str] = []
    for k, e in enumerate(edges):
        before = edges[k - 1]
        if e.fix and not (before.fix == e.fix and np.array_equal(before.tangent, e.tangent)):
            runs.append(e.fix)
    if sorted(runs) != ["x", "y"]:
        return None
    total = np.sum([e.force for e in edges], axis=0)
    start = next(k for k, e in enumerate(edges) if not e.fix and edges[k - 1].fix)
    g, area, seen = np.zeros(2), 0.0, set()
    for e in edges[start:] + edges[:start]:
        if e.fix:
            if e.fix not in seen:
                seen.add(e.fix)
                reaction = np.array([-total[0], 0.0] if e.fix == "x" else [0.0, -total[1]])
                area += 0.5 * (g[0] * reaction[1] - g[1] * reaction[0])
                g = g + reaction
        elif e.force.any():
            for x, w in zip(_G, _W):
                p, t = g + _cumulative(e, x), _traction(e, x)
                area += 0.5 * w * (p[0] * t[1] - p[1] * t[0])
            g = g + e.force
    return float(area)


# ---------------------------------------------------------------- upper bound


def airy_stiffness(nu: float) -> FloatArray:
    """16 x 16 matrix of the integral of a_nu over a unit element. Dofs per node: phi,
    phi_x, phi_y, phi_xy; nodes bottom-left, bottom-right, top-right, top-left."""
    k = np.zeros((16, 16))
    for x, wx in zip(_G, _W):
        for y, wy in zip(_G, _W):
            hx, hy = _hermite(x), _hermite(y)
            rows = [np.array([hx[dx][2 * a + i] * hy[dy][2 * b + j]
                              for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))
                              for i, j in ((0, 0), (1, 0), (0, 1), (1, 1))])
                    for dx, dy in ((2, 0), (0, 2), (1, 1))]
            xx, yy, xy = rows
            k += wx * wy * (np.outer(xx, xx) + np.outer(yy, yy)
                            - nu * (np.outer(xx, yy) + np.outer(yy, xx))
                            + 2 * (1 + nu) * np.outer(xy, xy))
    return k


def _affine(i: float, j: float) -> FloatArray:
    """Nodal dofs at (i, j) of the affine functions 1, x, y (one per column)."""
    return np.array([[1.0, i, j], [0, 1, 0], [0, 0, 1], [0, 0, 0]])


class _AirySpace:
    """All Airy functions that carry the loads and vanish (up to affine parts) in the void.

    Every connected void region and every free stretch of boundary has its own unknown
    affine part (three numbers); the remaining unknowns are the nodal dofs inside the
    material and along supports."""

    def __init__(self, problem: Problem, design: BoolArray, edges: list[_Edge]):
        self.nx, self.ny = problem.nx, problem.ny
        self.design = design
        self.edges = edges
        void = topology.components(~design, self.nx, self.ny)
        self.groups = int(np.max(void, initial=-1)) + 1
        # group whose affine function gives phi at a node (-1: none), and the known part there
        self.owner = np.full((self.nx + 1) * (self.ny + 1), -1, dtype=np.int64)
        self.known = np.zeros((self.owner.size, 4))
        self._pending: list[tuple[dict[int, FloatArray], float]] = []
        self._free_boundary()
        self._voids(void)
        self.partial: dict[int, dict[int, tuple[int, float, FloatArray]]] = {}
        self._rollers()
        self._reduce()

    def node(self, p: tuple[int, int]) -> int:
        return p[1] * (self.nx + 1) + p[0]

    def _equal(self, terms: dict[int, FloatArray], value: float) -> None:
        self._pending.append((terms, value))

    def _free_boundary(self) -> None:
        """Known values of phi along each free or loaded stretch: phi_y = Gx, phi_x = -Gy."""
        n = len(self.edges)
        start = next(k for k in range(n) if not self.edges[k].fix and self.edges[k - 1].fix)
        order = self.edges[start:] + self.edges[:start]
        k = 0
        self.first_group = self.groups
        while k < n:
            group, phi, g = self.groups, 0.0, np.zeros(2)
            self.groups += 1
            while k < n and not order[k].fix:
                e = order[k]
                self._own(e.a, group, phi, g, e.slope_a, e)
                phi += float(g @ e.normal) + 0.5 * float(e.force @ e.normal)
                g = g + e.force
                k += 1
            self._own(order[k].a, group, phi, g, 0.0, order[k])
            while k < n and order[k].fix:
                k += 1

    def _own(self, p: tuple[int, int], group: int, phi: float, g: FloatArray, shear: float,
             e: _Edge) -> None:
        twist = shear if e.tangent[0] != 0 else -shear
        self.owner[self.node(p)] = group
        self.known[self.node(p)] = [phi, -g[1], g[0], twist]

    def _voids(self, void: NDArray[np.int64]) -> None:
        elements = np.flatnonzero(void >= 0)
        lower_left = elements // self.nx * (self.nx + 1) + elements % self.nx
        nodes = np.concatenate([lower_left + k for k in (0, 1, self.nx + 1, self.nx + 2)])
        groups = np.tile(void[elements], 4)
        fresh = self.owner[nodes] < 0
        self.owner[nodes[fresh]] = groups[fresh]
        shared = self.owner[nodes] != groups
        nodes, groups = nodes[shared], groups[shared]
        if np.any(self.known[nodes, 3] != 0):
            raise NotApplicable("a load acts where the design has no material")
        pairs, first = np.unique(np.stack([groups, self.owner[nodes]]), axis=1, return_index=True)
        for (void_group, other), node in zip(pairs.T.tolist(), nodes[first].tolist()):
            basis = _affine(node % (self.nx + 1), node // (self.nx + 1))
            for q in range(3):
                self._equal({void_group: basis[q], other: -basis[q]},
                            float(self.known[node, q]))

    def _rollers(self) -> None:
        n = len(self.edges)
        for k, e in enumerate(self.edges):
            if not e.fix or e.fix == "xy":
                continue
            horizontal = e.tangent[0] != 0
            holds_normal = (e.fix == "y") == horizontal
            ends = []
            for step in (-1, 1):
                m = k
                while (self.edges[(m + step) % n].fix == e.fix
                       and np.array_equal(self.edges[(m + step) % n].tangent, e.tangent)):
                    m += step
                if not self.edges[(m + step) % n].fix:
                    edge = self.edges[m % n]
                    ends.append(edge.a if step < 0 else edge.b)
            if not ends:
                raise NotApplicable("a roller lies between two other supports")
            end = ends[0]
            group, known = int(self.owner[self.node(end)]), self.known[self.node(end)]
            # no tangential reaction: normal derivative constant; no normal reaction: phi linear
            dofs = ([2, 3] if horizontal else [1, 3]) if holds_normal else \
                   ([0, 1] if horizontal else [0, 2])
            for p in (e.a, e.b):
                value = np.array([known[0] + known[1] * (p[0] - end[0])
                                  + known[2] * (p[1] - end[1]), known[1], known[2], 0.0])
                node, basis = self.node(p), _affine(*p)
                if self.owner[node] >= 0:
                    other, theirs = int(self.owner[node]), self.known[node]
                    if other != group:
                        for q in dofs:
                            if q < 3:
                                self._equal({other: basis[q], group: -basis[q]},
                                            float(value[q] - theirs[q]))
                else:
                    entry = self.partial.setdefault(node, {})
                    for q in dofs:
                        entry[q] = (group, float(value[q]), basis[q])

    def _reduce(self) -> None:
        """phi dofs = offset + basis @ y, y unconstrained."""
        size = float(max(self.nx, self.ny))
        for q in range(3):
            self._equal({self.first_group: np.eye(3)[q]}, 0.0)
        a = np.zeros((len(self._pending), 3 * self.groups))
        b = np.array([v for _, v in self._pending])
        for r, (terms, _) in enumerate(self._pending):
            for group, coefficients in terms.items():
                a[r, 3 * group:3 * group + 3] += coefficients
        scale = np.tile([1.0, size, size], self.groups)
        u, s, vt = np.linalg.svd(a / scale, full_matrices=True)
        rank = int(np.sum(s > 1e-10 * s[0]))
        fixed = vt[:rank].T @ ((u[:, :rank].T @ b) / s[:rank])
        if np.abs((a / scale) @ fixed - b).max() > 1e-8 * (1 + np.abs(b).max()):
            raise NotApplicable("the design cannot carry the loads in exact equilibrium")
        fixed, null = fixed / scale, vt[rank:].T / scale[:, None]

        solid = np.flatnonzero(self.design)
        n0 = solid // self.nx * (self.nx + 1) + solid % self.nx
        nodes = np.stack([n0, n0 + 1, n0 + self.nx + 2, n0 + self.nx + 1], axis=1)
        self.element_dofs = (4 * nodes[:, :, None] + np.arange(4)).reshape(solid.size, 16)
        used = np.zeros(self.owner.size, dtype=bool)
        used[nodes.ravel()] = True
        self.fixed, self.null = fixed.reshape(-1, 3), null.reshape(self.groups, 3, -1)

        # rows of nodes in the void are left out: they do not enter the energy (see field)
        owned = np.flatnonzero(used & (self.owner >= 0))
        tied = [(4 * owned + q, self.owner[owned], self.known[owned, q],
                 self._affine_rows(owned, q)) for q in range(4)]
        for node, entry in self.partial.items():
            if used[node]:
                tied += [(np.array([4 * node + q]), np.array([group]), np.array([known]),
                          basis[None]) for q, (group, known, basis) in entry.items()]
        self.offset = np.zeros(4 * self.owner.size)
        rows, cols, vals = [], [], []
        for dofs, groups, known, basis in tied:
            self.offset[dofs] = known + np.sum(basis * self.fixed[groups], axis=1)
            weights = np.einsum("nk,nkm->nm", basis, self.null[groups])
            r, c = np.nonzero(weights)
            rows.append(dofs[r])
            cols.append(c)
            vals.append(weights[r, c])
        unknown = np.repeat(used & (self.owner < 0), 4)
        for node, entry in self.partial.items():
            unknown[[4 * node + q for q in entry]] = False
        self.nodal = np.flatnonzero(unknown)   # dofs that are unknowns themselves
        rows.append(self.nodal)
        count = null.shape[1]
        cols.append(count + np.arange(rows[-1].size))
        vals.append(np.ones(rows[-1].size))
        self.basis = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(self.offset.size, count + rows[-1].size))

    def _affine_rows(self, nodes: NDArray[np.int64], q: int) -> FloatArray:
        """Row q of _affine for many nodes."""
        out = np.zeros((nodes.size, 3))
        if q == 0:
            out[:, 0] = 1.0
            out[:, 1], out[:, 2] = nodes % (self.nx + 1), nodes // (self.nx + 1)
        elif q < 3:
            out[:, q] = 1.0
        return out

    def field(self, y: FloatArray) -> FloatArray:
        """All nodal dofs for the unknowns y, including nodes inside the void."""
        phi: FloatArray = self.offset + self.basis @ y
        affine = self.fixed + self.null @ y[:self.null.shape[2]]
        owned = np.flatnonzero(self.owner >= 0)
        for q in range(4):
            phi[4 * owned + q] = self.known[owned, q] + np.sum(
                self._affine_rows(owned, q) * affine[self.owner[owned]], axis=1)
        return phi


def equilibrated_airy(problem: Problem, design: BoolArray, edges: list[_Edge],
                      nu: float) -> FloatArray:
    """Airy dofs of the best equilibrated stress field for one load case."""
    space = _AirySpace(problem, design, edges)
    ke = airy_stiffness(nu)
    dofs = space.element_dofs.astype(np.int32)  # the index arrays dominate the memory use
    n = space.offset.size
    k = sp.csr_matrix((np.tile(ke.ravel(), len(dofs)),
                       (np.repeat(dofs, 16, axis=1).ravel(), np.tile(dofs, (1, 16)).ravel())),
                      shape=(n, n))
    rhs = -(space.basis.T @ (k @ space.offset))
    reduced = sp.triu(space.basis.T @ k @ space.basis, format="csr")
    del k
    reduced.sort_indices()
    y = linsolve.SpdSolver().solve(reduced, rhs)
    return space.field(np.asarray(y).ravel())


def refined_airy(problem: Problem, design: BoolArray, edges: list[_Edge], nu: float,
                 coarse: FloatArray) -> FloatArray:
    """A better stress field for a design on a mesh with half the element size, from the Airy
    dofs ``coarse`` on the mesh before."""
    space = _AirySpace(problem, design, edges)
    phi = refine.halved_airy(coarse, problem.nx // 2, problem.ny // 2)
    groups = space.null.shape[2]
    y = refine.improved_airy(space.offset, space.basis, groups, space.element_dofs,
                             airy_stiffness(nu), phi)
    # Equilibrium holds for all values of the nodal unknowns, so they can be shortened, which
    # makes the certificate smaller. The step is about 1e-7 of the largest stress resultant.
    largest = float(np.abs(y[groups:][space.nodal % 4 == 3]).max(initial=0.0)) or 1.0
    step = 2.0 ** (np.floor(np.log2(largest)) - 23)
    y[groups:] = np.round(y[groups:] / step) * step
    return space.field(y)


def airy_energy(problem: Problem, design: BoolArray, phi: FloatArray, nu: float) -> float:
    solid = np.flatnonzero(design)
    n0 = solid // problem.nx * (problem.nx + 1) + solid % problem.nx
    nodes = np.stack([n0, n0 + 1, n0 + problem.nx + 2, n0 + problem.nx + 1], axis=1)
    local = phi[(4 * nodes[:, :, None] + np.arange(4)).reshape(solid.size, 16)]
    # affine parts carry no stress; removing them first avoids cancellation
    affine = np.vstack([_affine(i, j) for i, j in ((0, 0), (1, 0), (1, 1), (0, 1))])
    local = local - local[:, :3] @ affine.T
    return float(np.einsum("ei,ij,ej->", local, airy_stiffness(nu), local))


def proven_compliance(problem: Problem, design: BoolArray) -> float | None:
    """Upper bound on the design's exact compliance, from stress fields on its own mesh. None
    if the proof does not cover this setup or design."""
    if topology.corner_contacts(design, problem.nx, problem.ny).any():
        return None
    nu = problem.material.poissons_ratio
    try:
        energy = sum(lc.weight * airy_energy(problem, design, equilibrated_airy(
            problem, design, edges, nu), nu)
            for lc, edges in zip(problem.load_cases, boundary(problem)))
    except (NotApplicable, RuntimeError):
        return None
    value = float(energy) / (problem.material.youngs_modulus_MPa * problem.thickness)
    return value if np.isfinite(value) else None


# ---------------------------------------------------------------- lower bound


def _energy_samples(u: FloatArray, nx: int, ny: int, nu: float) -> FloatArray:
    """w(u) at SAMPLES x SAMPLES points per element, for E t = 1 and unit elements."""
    n0 = (np.arange(ny)[:, None] * (nx + 1) + np.arange(nx)[None]).ravel()
    ue = u.reshape(-1, 2)[np.stack([n0, n0 + 1, n0 + nx + 2, n0 + nx + 1], axis=1)]
    grid = np.linspace(0.0, 1.0, SAMPLES)
    out = np.empty((n0.size, SAMPLES, SAMPLES))
    for a, x in enumerate(grid):
        for b, y in enumerate(grid):
            dx = np.array([y - 1, 1 - y, y, -y])
            dy = np.array([x - 1, -x, x, 1 - x])
            exx, eyy = ue[:, :, 0] @ dx, ue[:, :, 1] @ dy
            gxy = ue[:, :, 0] @ dy + ue[:, :, 1] @ dx
            out[:, a, b] = ((exx**2 + eyy**2 + 2 * nu * exx * eyy
                             + (1 - nu) / 2 * gxy**2) / (1 - nu**2))
    return out


def _trapezoid() -> FloatArray:
    w = np.full(SAMPLES, 1.0 / (SAMPLES - 1))
    w[[0, -1]] /= 2
    return np.outer(w, w)


def relaxed_value(problem: Problem, samples: FloatArray, level: float) -> float:
    """lambda V + integral max(w - lambda, 0) (free) + integral w (preserved). w and its
    positive part are convex on each element, so the trapezoid rule never underestimates."""
    weights = _trapezoid()
    area = problem.budget * problem.n_elements - float(problem.preserved.sum())
    free = np.maximum(samples[problem.free] - level, 0.0)
    return float(level * area + np.sum(free * weights)
                 + np.sum(samples[problem.preserved] * weights))


def external_work(problem: Problem, edges: list[_Edge], u: FloatArray) -> float:
    d = u.reshape(-1, 2)
    total = 0.0
    for e in edges:
        if e.fix or not e.force.any():
            continue
        ua, ub = (d[p[1] * (problem.nx + 1) + p[0]] for p in (e.a, e.b))
        total += sum(w * float(_traction(e, x) @ (ua * (1 - x) + ub * x))
                     for x, w in zip(_G, _W))
    return total


@dataclass
class LowerBound:
    scaled_value: float               # times E t
    nu: list[float]
    level: float
    displacements: list[FloatArray]   # times E t
    determinants: list[float]


def _relaxed_solution(problem: Problem, nus: list[float]
                      ) -> tuple[list[FloatArray], FloatArray]:
    """Near-optimal displacements and densities of the relaxed problem (stiffness linear in
    density). Fine meshes start from the solution on the mesh with doubled element size."""
    start = None
    if problem.n_elements > SEARCH_ELEMENTS:
        coarse = _coarsened(problem, problem.n_elements // 4)
        if coarse.n_elements < problem.n_elements:
            x = _relaxed_solution(coarse, nus)[1].reshape(coarse.ny, coarse.nx)
            start = np.repeat(np.repeat(x, 2, axis=0), 2, axis=1).ravel()
    unit = replace(problem, thickness=1.0)
    models = []
    for k, nu in enumerate(nus):
        models.append(fem.Model(replace(unit, load_cases=[problem.load_cases[k]]), nu))
    usable = ~problem.keep_out
    label = topology.components(usable, problem.nx, problem.ny)
    active = np.zeros(problem.n_elements, dtype=bool)
    forces = [lc.force for lc in problem.load_cases]
    for comp in range(int(np.max(label, initial=-1)) + 1):
        elements = np.flatnonzero(label == comp)
        if topology.loaded(topology.nodes_of(elements, problem.nx), forces):
            active[elements] = True
    free = active & problem.free
    x = np.where(active, 1.0, 0.0)
    room = problem.budget * problem.n_elements - float(problem.preserved.sum())
    if free.any():
        x[free] = min(1.0, room / free.sum())
        if start is not None:
            x[free] = np.clip(start[free], 1e-5, 1.0)
    previous = np.inf
    displacements: list[FloatArray] = []
    for _ in range(RELAXED_ITERATIONS):
        solutions = [m.solve(x) for m in models]
        displacements = [s.displacements[0] for s in solutions]
        value = sum(m.compliance(s) for m, s in zip(models, solutions))
        energy = np.maximum(sum(m.element_energy(s) for m, s in zip(models, solutions)), 1e-300)
        if not free.any() or x[free].min() >= 1.0:
            break
        top = np.sort(energy[free])[::-1][:max(int(room), 0)]
        if value - (2 * value - float(energy[active & ~free].sum() + top.sum())) \
                <= RELAXED_TOL * value or abs(previous - value) <= 1e-6 * value:
            break
        previous = value
        y = fill(x[free] * np.sqrt(energy[free]), np.maximum(1e-5, x[free] - 0.3),
                 np.minimum(1.0, x[free] + 0.3), room)
        x = x.copy()
        x[free] = y
    return displacements, x


def lower_bound(problem: Problem, cases: list[list[_Edge]], nus: list[float]) -> LowerBound:
    nu = problem.material.poissons_ratio
    displacements, _ = _relaxed_solution(problem, nus)
    # The nodal and the consistent work differ slightly for ramped shear loads; any u is valid.
    samples = np.zeros((problem.n_elements, SAMPLES, SAMPLES))
    work, shift, determinants = 0.0, 0.0, []
    for k, (edges, u) in enumerate(zip(cases, displacements)):
        w = problem.load_cases[k].weight
        samples += w * _energy_samples(u, problem.nx, problem.ny, nus[k])
        work += w * external_work(problem, edges, u)
        b = determinant_integral(edges) if nus[k] != nu else None
        determinants.append(0.0 if b is None else b)
        shift += w * 2 * (nus[k] - nu) * determinants[-1]
    found = minimize_scalar(lambda t: relaxed_value(problem, samples, t),
                            bounds=(0.0, float(samples.max())), method="bounded",
                            options={"xatol": 1e-9 * float(samples.max())})
    level = min((0.0, float(found.x)), key=lambda t: relaxed_value(problem, samples, t))
    value = 2 * work - relaxed_value(problem, samples, level) + shift
    return LowerBound(value, nus, level, displacements, determinants)


def _turned(g: FloatArray) -> FloatArray:
    """p = grad(Airy) from the accumulated force G."""
    return np.array([-g[1], g[0]])


def _faded_loads(problem: Problem, cases: list[list[_Edge]], stretch: faded_bound.Stretch
                 ) -> faded_bound.Loads:
    """Follows P, the first-order fields of all load cases, around the envelope."""
    nx, ny, size = problem.nx, problem.ny, 2 * len(cases)
    known, rise, below, above = np.zeros((4, nx, size))
    out = faded_bound.Loads(np.zeros(nx, dtype=bool), np.zeros((nx, size, size)),
                            np.zeros((2, size, size)), known, rise, below, above)
    first = cases[0]
    start = (next(k for k, e in enumerate(first) if not e.fix and first[k - 1].fix)
             if stretch.rollers else next(k for k, e in enumerate(first) if e.a == (0, 0)))

    def turned(forces: list[FloatArray]) -> FloatArray:
        return np.concatenate([_turned(f) for f in forces])

    totals = [np.sum([e.force for e in edges], axis=0) for edges in cases]
    at = {0: np.zeros((nx, size)), ny: np.zeros((nx, size))}   # P on the lower and upper side
    p, seen = np.zeros(size), set()
    for k in [*range(start, len(first)), *range(start)]:       # counter-clockwise
        together = [edges[k] for edges in cases]
        e = together[0]
        column = min(e.a[0], e.b[0])
        level = e.a[0] != e.b[0]                        # on the lower or upper side
        if not stretch.rollers and (max(e.a[0], e.b[0]) <= stretch.first or (
                column >= stretch.last and not stretch.free_end)):
            continue
        if not stretch.free_end and level and e.a[1] == ny and "top" not in seen:
            p = np.zeros(size)                          # counted from the right, shifted below
            seen.add("top")
        loaded = any(one.force.any() for one in together)
        if level:
            at[e.a[1]][column] = p
            out.blocked[column] |= bool(e.fix) or loaded
        area, step = np.zeros((size, size)), turned([one.force for one in together])
        if e.fix:
            step = np.zeros(size)
            if e.fix not in seen:
                seen.add(e.fix)
                step = turned([np.array([-t[0], 0.0] if e.fix == "x" else [0.0, -t[1]])
                               for t in totals])
                area = np.outer(p, step)
        elif loaded:
            for x, w in zip(_G, _W):
                area += w * np.outer(p + turned([_cumulative(one, x) for one in together]),
                                     turned([_traction(one, x) for one in together]))
        if level:
            out.swept[column] += area
            if e.a[1] == ny and not stretch.free_end:
                out.above[column] = -step
        else:
            out.sides[0 if column == 0 else 1] += area
        p = p + step
    if stretch.free_end:
        out.start, out.end = at[0], at[ny] - at[0]
        return out
    out.below = at[0]
    # On the upper side P = c + (increments from the left) = c + T + (what was counted above).
    out.swept -= np.einsum("i,cj->cij", out.above.sum(axis=0), out.above)
    return out


def _faded_relaxation(problem: Problem, stretch: faded_bound.Stretch,
                      force: FloatArray | None = None) -> faded_bound.Relaxation:
    """The faded relaxation of a problem already in its frame. ``force`` is what the stretch
    passes on, if it is given."""
    cases = boundary(problem)
    between = replace(stretch, free_end=False, passes=False) if stretch.passes else stretch
    loads = _faded_loads(problem, cases, between)
    if stretch.passes:
        assert force is not None
        loads = loads.with_force(between, force)
    return faded_bound.Relaxation(problem, stretch, loads,
                                  lambda k, u: external_work(problem, cases[k], u))


@dataclass
class Carried:
    """A solved relaxation on its way to finer meshes. ``framed`` is the problem in its frame
    on its own mesh."""

    framed: Problem
    problem: Problem                    # on the present mesh
    relaxation: faded_bound.Relaxation
    fade: faded_bound.Fade
    bound: faded_bound.FadedBound
    u: FloatArray
    density: FloatArray                 # (ny, nx)

    @classmethod
    def begin(cls, framed: Problem, relaxation: faded_bound.Relaxation, fade: faded_bound.Fade,
              bound: faded_bound.FadedBound) -> Carried:
        """Right after ``relaxation`` was evaluated."""
        assert relaxation.density is not None
        return cls(framed, relaxation.problem, relaxation, fade, bound, relaxation.cases.u,
                   relaxation.density @ relaxation.cases.weights)

    def finer(self, rounds: int = faded_bound.POLISH_ROUNDS) -> Carried | None:
        """The bound with fields on the mesh with half the element size. Without ``rounds``, or
        if the mesh is too fine for it, nothing is solved: the fields are only improved."""
        nx, ny = self.problem.nx, self.problem.ny
        problem = (_coarsened(self.framed, 4 * self.problem.n_elements) if nx < self.framed.nx
                   else replace(finer(self.problem), thickness=1.0))
        before = self.relaxation.cases.loads.passed
        fine = _faded_relaxation(problem, self.relaxation.stretch.scaled(2),
                                 None if before is None else before.directions.T @ before.values)
        if before is not None and fine.cases.loads.passed is not None:
            fine.cases.loads.passed = replace(before, lines=fine.cases.loads.passed.lines)
        fade = self.fade.refined()
        if rounds and problem.n_elements * fine.cases.count ** 2 <= DIRECT_ELEMENTS:
            fine.start_from(self.relaxation)
            found = fine.polish(fade, rounds)
            return None if found is None else Carried.begin(self.framed, fine, fade, found)
        fine.take_references(self.relaxation)
        density = np.repeat(np.repeat(self.density, 2, axis=0), 2, axis=1)
        # the level is an energy per element, whose area is a quarter of the last one's
        bound, density = refine.improved_bound(fine, fade, fem.prolonged(self.u, nx, ny),
                                               density, self.bound.level / 4)
        return Carried(self.framed, problem, fine, fade, bound,
                       faded_bound.stacked(bound.displacements), density)


def best_bound(problem: Problem, cases: list[list[_Edge]], nus: list[float], halvings: int
               ) -> faded_bound.FadedBound | section_force.ForceBound | None:
    """The best lower bound with a translation that varies over the envelope, with fields on a
    mesh finer than the problem's by ``halvings``. ``nus`` are good constant translations, if
    the supports are statically determinate rollers. Without any stretch free of supports the
    translation is zero, which leaves the plain relaxation. For a stretch between supports and
    one load case, a case distinction over the section force follows (section_force.py)."""
    nx, ny, nu = problem.nx, problem.ny, problem.material.poissons_ratio
    if all(determinant_integral(edges) is not None for edges in cases):
        side = "left" if nx >= ny else "bottom"  # vary along the longer side
        options = [faded_bound.Stretch(side, 0, max(nx, ny), True, True)]
    else:
        options = faded_bound.stretches(problem, [(e.a, e.b) for e in cases[0] if e.fix]
                                        )[:STRETCHES]
    nothing = faded_bound.Stretch("left", 0, nx, True)
    best = None
    for stretch in [*options, nothing]:
        if stretch is nothing and best is not None:
            break
        framed = replace(faded_bound.problem_in_frame(problem, stretch.side), thickness=1.0)
        coarse = _coarsened(framed, FADED_SEARCH_ELEMENTS)
        factor = framed.nx // coarse.nx
        if stretch.first % factor or stretch.last % factor:
            continue
        relaxation = _faded_relaxation(coarse, replace(stretch, first=stretch.first // factor,
                                                       last=stretch.last // factor))
        fade = (faded_bound.Fade(np.zeros((coarse.nx + 1, len(faded_bound.pairs(len(cases))))),
                                 np.ones(2 * len(cases)))
                if stretch is nothing else relaxation.search([n - nu for n in nus]))
        relaxation.restart()
        bound = relaxation.evaluate(fade, faded_bound.REFERENCE_UPDATES)
        if bound is not None and (best is None or bound.value > best[0].value):
            best = (bound, framed, coarse, relaxation, fade)
        if len(cases) == 1 and not stretch.free_end:
            given = section_force.with_best_force(coarse, relaxation)
            if given is not None and (best is None or given[0].value > best[0].value):
                best = (given[0], framed, coarse, *given[1:])
    if best is None:
        return None
    bound, framed, coarse, relaxation, fade = best
    if relaxation.stretch.passes:
        return section_force.cover(framed, coarse, relaxation, fade, halvings)
    state = Carried.begin(framed, relaxation, fade, bound)
    while state.problem.nx < state.framed.nx * 2 ** halvings:
        following = state.finer()
        if following is None:
            return None
        state = following
    return state.bound


def _coarsened(problem: Problem, limit: int = SEARCH_ELEMENTS) -> Problem:
    """The same problem on a mesh with doubled element size, as often as the regions, loads
    and supports allow, for the search over nu'."""
    while problem.n_elements > limit:
        coarse = coarser(problem)
        if coarse is None:
            break
        try:
            boundary(coarse)
        except NotApplicable:
            break
        problem = coarse
    return problem


def constant_translations(problem: Problem) -> tuple[list[float], float]:
    """Good values of nu' per load case for statically determinate rollers (otherwise nu), and
    the plain bound times E t for comparison, both from a coarse mesh."""
    coarse = _coarsened(problem)
    low, plain = best_lower_bound(coarse, boundary(coarse))
    return low.nu, plain


def best_lower_bound(problem: Problem, cases: list[list[_Edge]]) -> tuple[LowerBound, float]:
    """The best bound over nu' per load case, and the plain bound (nu' = nu)."""
    nu = problem.material.poissons_ratio
    plain = lower_bound(problem, cases, [nu] * len(cases))
    movable = [k for k, edges in enumerate(cases) if determinant_integral(edges) is not None]
    if not movable:
        return plain, plain.scaled_value
    coarse = _coarsened(problem)
    coarse_cases = boundary(coarse)
    nus = [nu] * len(cases)
    for k in movable:
        def loss(t: float, k: int = k) -> float:
            return -lower_bound(coarse, coarse_cases, nus[:k] + [t] + nus[k + 1:]).scaled_value
        found = minimize_scalar(loss, bounds=(-NU_LIMIT, NU_LIMIT), method="bounded",
                                options={"xatol": 0.01, "maxiter": 16})
        nus[k] = float(found.x)
    moved = lower_bound(problem, cases, nus)
    return max(moved, plain, key=lambda b: b.scaled_value), plain.scaled_value
