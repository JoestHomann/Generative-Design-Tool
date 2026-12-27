"""Lower bound against every shape when a stretch of the envelope is free of supports.

With clamped supports the boundary integral behind the translation in shape_bounds.py is not
known, because the reactions are free. This module lets the translation fade to zero towards
the supported side, so that the unknown reactions drop out. Steps 1 to 5 treat supports on one
side, step 6 all other layouts. Frame: the supported side is x = 0,
unit elements, E t = 1; H is the height of the envelope.

1. Take kappa(x) with kappa(0) = 0, rising linearly over the first ``ramp`` columns, constant
   behind them. Pointwise a_nu(s) = a_(nu + kappa)(s) + 2 kappa det s.
2. With the first-order field p = grad(Airy) = (p1, p2), dp/dy = (-sxy, sxx), partial
   integration gives

       integral 2 kappa det s = K - integral kappa' (p1 sxx + p2 sxy),

   K = integral of kappa G x dG along the three unsupported sides, a known number. On every
   line x = const inside the ramp, p is known at both ends (0 and the total load).
3. For any reference q(x, y) with the same end values, split p = q + r. The part linear in r is
   integrated by parts. For the quadratic part, r vanishes at both ends of the line, so it
   traces a closed curve and the integral is twice the area the curve encloses. With m the
   mean of r1, it equals 2 * integral (r1 - m) r2' dy, and Wirtinger's inequality for periodic
   functions with zero mean gives for any alpha > 0 (equality for an ellipse)

       |integral (r1 r2' - r2 r1') dy| <= (H / 2 pi) integral (alpha r2'^2 + r1'^2 / alpha) dy.

4. Altogether, for every shape and with b the derivative stresses of q (bxx = q2', bxy = -q1'),

       compliance >= K + integral kappa' (q1 q2' - q2 q1') - M(b)
                     + min over s of [ integral R(s) + 2 e : s ],
       M(s) = (|kappa'| H / 2 pi) (alpha sxx^2 + sxy^2 / alpha),   R = a_(nu + kappa) - M,
       e = (-kappa' q1 + |kappa'| (H/2pi) alpha bxx,  0,  -kappa' q2 + |kappa'| (H/2pi) bxy/alpha)

   (e in engineering notation: the last entry multiplies sxy). R must be positive definite.
5. The remaining minimum is a relaxation like the plain one, with compliance matrix R and
   prestrain e: for any displacement u that vanishes on the supports,

       min [...] >= 2 work(u) - max over densities of integral rho w,
       w = (strain(u) - e) : R^-1 : (strain(u) - e).

6. Generalization (ADR 0003). The supports may lie anywhere, as long as some stretch
   (first, last) of columns is free of them; kappa is zero outside the stretch. Frame: the
   stretch either reaches the free side x = nx (steps 1 to 5 with the loads inside it), or it
   ends at further supports. Then kappa also falls to zero towards ``last``, and the force c
   that the stretch passes on is unknown: with p counted from the lower end of each line, its
   upper value is c in the first ramp and c plus a known load in the second. So r = p - q has
   a free end value. An open curve and its copy, rotated by 180 degrees about the middle of
   its chord, form a closed curve of twice the length and area. Step 3 then holds with H / pi
   instead of H / (2 pi). The linear terms change to 2 (q - q(H) / 2) instead of 2 q, and

       K = kappa (integral of G x dG along the loads below and above + B x T)
           - kappa c x (T + B),

   B and T being p's known increments along the lower and upper side. c is the integral of
   (-sxy, sxx) over any line of the first ramp, which adds a constant prestrain there.

7. Free profiles (ADR 0004). kappa may be any function that is linear on every column and
   constant beside loads and supports; steps 1 to 6 hold on each line x = const with its own
   end value of p. On statically determinate rollers p is known all along the boundary, except
   within a roller, where one component of p is constant; so kappa need not vanish anywhere.
   The bound is concave in kappa (kappa enters linearly, |kappa'| with a minus sign), so the
   best profile is found by ascent.

8. Several load cases (ADR 0007). Stack the first-order fields of all K cases into P with 2 K
   entries. Every form {P_a, P_b} = dP_a/dx dP_b/dy - dP_a/dy dP_b/dx integrates to boundary
   terms, also for entries of different cases. So the translation is an antisymmetric matrix
   W(x) of size 2 K, and with X = dP/dx, Y = dP/dy, both linear in the stresses,

       integral X^T W Y = known - 1/2 integral P^T W' Y.

   One case has the single entry W_12 = 2 kappa. The quadratic part of the last term is bounded
   as in step 3: a closed curve in 2 K dimensions satisfies

       |integral r^T W' r' dy| <= (H / 2 pi) integral r'^T |W'| r' dy,
       |W'| = D^(1/2) |D^(-1/2) W' D^(-1/2)| D^(1/2),

   |.| being the matrix absolute value and D any positive diagonal matrix (alpha before). This
   follows from the Fourier series of r. Step 5 then couples the displacements of all cases.
   The multiplier of case k is its weight times the displacement of the relaxed part.

   With statically determinate rollers only entries within one case are used: along a roller
   the normal reactions of two cases are both unknown.

9. Known section force (ADR 0008). For a fixed value of the force c that the stretch passes on,
   p is known at both ends of every line of both ramps, so steps 3 to 5 apply with H / 2 pi.
   The condition on c enters with a multiplier t (a jump of the displacements): e gains a
   constant in the first ramp and the bound the term -2 t c. A condition on some components
   N c only works in the same way. section_force.py combines such bounds to one for every c.

w is a supremum of functions affine in position on each element (strain(u) and e are affine,
R depends linearly on x), hence convex there, and the trapezoid rule never underestimates its
positive part. Every choice of the translation, D, q and u gives a valid bound.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar

from . import fem, linsolve, setup, topology
from .filling import fill
from .setup import Problem

FloatArray = NDArray[np.float64]

SIDES = ("left", "right", "bottom", "top")
FIRST_KAPPA_SHARE = 0.85    # of the largest admissible 1 - nu
RAMPS = (0.3, 0.5, 0.8)    # ramp length relative to H
ALPHAS = (0.45, 0.65)
REFINE_EVALUATIONS = 30     # of the search around the best trial
FIRST_COUPLING = 0.6        # between load cases, relative to the geometric mean of weights
KNOT_DISTANCE = 0.2         # of kappa's profile, relative to H
ASCENT_ROUNDS = 40
ASCENT_TOLERANCE = 1e-4     # relative
FIRST_REACH = 10.0          # step size of the ascent, for the bound relative to its start
MAX_PLANES = 30
FINITE_STEP = 1e-5
ITERATIONS = 100
POLISH_ITERATIONS = 25
POLISH_ROUNDS = 10
POLISH_TOLERANCE = 2e-5
UPDATE_POWER = 0.8          # of the density update; 0.5 is the usual, slower choice
TOLERANCE = 1e-3
REFERENCE_UPDATES = 4
_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
_CENTRE = 2
_WEIGHTS = np.outer([0.125, 0.25, 0.25, 0.25, 0.125], [0.125, 0.25, 0.25, 0.25, 0.125])
# On coarse meshes the relaxed density varies inside the elements: one value per sample point
# of a 3 x 3 grid (entries of _GRID). The solution then maximizes the certified expression.
POINT_ELEMENTS = 6_000
_POINTS = [(a, b, wa * wb) for a, wa in ((0, 0.25), (2, 0.5), (4, 0.25))
           for b, wb in ((0, 0.25), (2, 0.5), (4, 0.25))]
_G = 0.5 / np.sqrt(3.0)
_GAUSS = [(0.5 + a * _G, 0.5 + b * _G) for a in (-1, 1) for b in (-1, 1)]


def to_frame(raw: dict[str, Any], side: str) -> dict[str, Any]:
    """The setup mirrored or transposed so that ``side`` becomes the left side."""
    w, h = raw["envelope"]["width_mm"], raw["envelope"]["height_mm"]
    mirror = side in ("right", "top")
    swap = side in ("bottom", "top")
    names = {"left": dict(zip(SIDES, SIDES)),
             "right": {"left": "right", "right": "left", "bottom": "bottom", "top": "top"},
             "bottom": {"bottom": "left", "top": "right", "left": "bottom", "right": "top"},
             "top": {"top": "left", "bottom": "right", "left": "bottom", "right": "top"}}[side]

    def box(b: dict[str, Any]) -> dict[str, Any]:
        out = dict(b)
        if out.get("shape") == "circle":
            x, y = out["cx_mm"], out["cy_mm"]
            depth, along = (y, x) if swap else (x, y)
            out["cx_mm"], out["cy_mm"] = (h if swap else w) - depth if mirror else depth, along
            return out
        x, y, bw, bh = out["x_mm"], out["y_mm"], out["width_mm"], out["height_mm"]
        depth, along, dd, da = (y, x, bh, bw) if swap else (x, y, bw, bh)
        if mirror:
            depth = (h if swap else w) - depth - dd
        out.update(x_mm=depth, y_mm=along, width_mm=dd, height_mm=da)
        if swap and "fix" in out:
            out["fix"] = {"x": "y", "y": "x", "xy": "xy"}[out["fix"]]
        return out

    def load(ld: dict[str, Any]) -> dict[str, Any]:
        out = dict(ld, edge=names[ld["edge"]])
        depth, along = (ld["fy_N"], ld["fx_N"]) if swap else (ld["fx_N"], ld["fy_N"])
        out.update(fx_N=-depth if mirror else depth, fy_N=along)
        length = h if swap else w
        if mirror and out["edge"] in ("bottom", "top"):
            out.update(from_mm=length - ld["to_mm"], to_mm=length - ld["from_mm"])
        return out

    env, mesh = raw["envelope"], raw["mesh"]
    return {**raw,
            "envelope": {**env, "width_mm": h, "height_mm": w} if swap else env,
            "mesh": {"nx": mesh["ny"], "ny": mesh["nx"]} if swap else mesh,
            "preserved_regions": [box(r) for r in raw.get("preserved_regions", [])],
            "keep_out_regions": [box(r) for r in raw.get("keep_out_regions", [])],
            "supports": [box(s) for s in raw["supports"]],
            "load_cases": [{**lc, "loads": [load(ld) for ld in lc["loads"]]}
                           for lc in raw["load_cases"]]}


@dataclass(frozen=True)
class Stretch:
    """Columns first..last of the frame without supports on their upper and lower side."""

    side: str           # the side of the envelope that is on the left in the frame
    first: int
    last: int
    free_end: bool      # p is known at both ends of each line: the stretch reaches a free side,
    rollers: bool = False   # or all supports are statically determinate rollers,
    passes: bool = False    # or it lies between supports and the force it passes on is given

    def scaled(self, factor: int) -> Stretch:
        return replace(self, first=self.first * factor, last=self.last * factor)


def stretches(problem: Problem, fixed_edges: list[tuple[tuple[int, int], tuple[int, int]]]
              ) -> list[Stretch]:
    """All support-free stretches along both axes, longest first."""
    out = []
    for axis, (near, far) in enumerate((("left", "right"), ("bottom", "top"))):
        n = (problem.nx, problem.ny)[axis]
        spans = sorted(sorted((a[axis], b[axis])) for a, b in fixed_edges)
        if spans[0][0] > 0:
            out.append(Stretch(far, n - spans[0][0], n, True))
        reached = spans[0][1]
        for lo, hi in spans[1:]:
            if lo > reached:
                out.append(Stretch(near, reached, lo, False))
            reached = max(reached, hi)
        if reached < n:
            out.append(Stretch(near, reached, n, True))
    return sorted(out, key=lambda s: s.first - s.last)


def _strain_matrix(x: float, y: float) -> FloatArray:
    b = np.zeros((3, 8))
    dx = np.array([y - 1, 1 - y, y, -y])
    dy = np.array([x - 1, -x, x, 1 - x])
    b[0, 0::2], b[1, 1::2], b[2, 0::2], b[2, 1::2] = dx, dy, dy, dx
    return b


def pairs(cases: int) -> list[tuple[int, int]]:
    """Index pairs of the entries of W that are free, for so many load cases."""
    return [(a, b) for a in range(2 * cases) for b in range(a + 1, 2 * cases)]


def antisymmetric(entries: FloatArray, cases: int) -> FloatArray:
    """W from its free entries (last axis)."""
    out = np.zeros((*entries.shape[:-1], 2 * cases, 2 * cases))
    for k, (a, b) in enumerate(pairs(cases)):
        out[..., a, b], out[..., b, a] = entries[..., k], -entries[..., k]
    return out


@dataclass
class Fade:
    """Translation: entries of W at the column borders, linear in between, and the diagonal
    matrix D of step 8."""

    entries: FloatArray      # (nx + 1, pairs)
    scales: FloatArray       # (2 K)

    def refined(self) -> Fade:
        out = np.empty((2 * len(self.entries) - 1, self.entries.shape[1]))
        out[::2], out[1::2] = self.entries, (self.entries[:-1] + self.entries[1:]) / 2
        return Fade(out, self.scales)

    def varying(self) -> NDArray[np.bool_]:
        """Columns on which W changes."""
        out: NDArray[np.bool_] = np.diff(self.entries, axis=0).any(axis=1)
        return out


# X and Y of one case from (sxx, syy, sxy)
_ACROSS = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
_UP = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])


@dataclass
class _Materials:
    """R^-1 at the positions _GRID across every column."""

    slope: FloatArray               # W' per column (nx, 2 K, 2 K)
    strength: FloatArray            # half of (H / 2 pi, or H / pi) |W'|, likewise
    stiffness: list[FloatArray]     # arrays (nx, 3 K, 3 K)


def _materials(nx: int, ny: int, nu: float, weights: FloatArray, fade: Fade,
               stretch: Stretch) -> _Materials | None:
    cases = weights.size
    if fade.scales.min() <= 0:
        return None
    across, up = (np.kron(np.eye(cases), m) for m in (_ACROSS, _UP))
    border = antisymmetric(fade.entries, cases)
    slope = np.diff(border, axis=0)
    strength = np.zeros_like(slope)
    varying = fade.varying()
    if varying.any():
        root = np.sqrt(fade.scales)
        _, size, axes = np.linalg.svd(slope[varying] / np.outer(root, root))
        strength[varying] = (ny / (4 * np.pi if stretch.free_end else 2 * np.pi)
                             * np.einsum("cka,ck,ckb->cab", axes, size, axes)
                             * np.outer(root, root))
    plain = np.kron(np.diag(weights), [[1, -nu, 0], [-nu, 1, 0], [0, 0, 2 * (1 + nu)]])
    cost = np.einsum("ia,cij,jb->cab", up, strength, up)
    out = []
    for x in _GRID:
        form = np.einsum("ia,cij,jb->cab", across, border[:-1] * (1 - x) + border[1:] * x, up)
        r = plain - (form + form.transpose(0, 2, 1)) / 2 - cost
        if not np.linalg.eigvalsh(r)[:, 0].min() >= 1e-3 * weights.min():
            return None
        out.append(np.linalg.inv(r))
    return _Materials(slope, strength, out)


class Equations:
    """Stiffness equations for the coupled displacements of all load cases. Dofs are numbered
    node by node, within a node case by case."""

    def __init__(self, problem: Problem):
        self.cases = len(problem.load_cases)
        nodes = fem.element_dofs(problem.nx, problem.ny)[:, ::2] // 2
        size = 2 * self.cases
        self.dofs = (size * nodes[:, :, None] + np.arange(size)).reshape(len(nodes), -1)
        self.n = size * (problem.n_dofs // 2)
        self.fixed = stacked([problem.fixed] * self.cases)
        self.pattern: tuple[Any, ...] | None = None

    def solve(self, stiffness: FloatArray, density: FloatArray, rhs: FloatArray) -> FloatArray:
        """``stiffness`` is (nx, values, 8 K, 8 K), ``density`` (ny, nx, values), ``rhs`` one
        load per column."""
        i, j = np.triu_indices(self.dofs.shape[1])
        solid = density.any(axis=2).ravel()
        if self.pattern is None or not np.array_equal(self.pattern[0], solid):
            dofs = self.dofs[solid]
            touched = np.zeros(self.n, dtype=bool)
            touched[dofs.ravel()] = True
            free = np.flatnonzero(touched & ~self.fixed)
            number = np.full(self.n, -1, dtype=np.int64)
            number[free] = np.arange(free.size)
            a, b = number[dofs[:, i]], number[dofs[:, j]]
            lo, hi = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
            keep = lo >= 0
            keys, slot = np.unique(lo[keep] * free.size + hi[keep], return_inverse=True)
            self.pattern = (solid, free, keep, slot, (keys % free.size).astype(np.int32),
                            np.searchsorted(keys // free.size, np.arange(free.size + 1)
                                            ).astype(np.int32), linsolve.SpdSolver())
        _, free, keep, slot, indices, indptr, solver = self.pattern
        entry = np.einsum("rcp,cpk->rck", density, stiffness[:, :, i, j]).reshape(-1, i.size)
        data = np.bincount(slot, weights=entry[solid].ravel()[keep], minlength=indices.size)
        upper = sp.csr_matrix((data, indices, indptr), shape=(free.size, free.size))
        u = np.zeros(rhs.shape)
        u[free] = solver.solve(upper, rhs[free]).reshape(free.size, -1)
        return u


def stacked(fields: list[Any]) -> Any:
    """One vector per load case (x, y per node) to the numbering of Equations."""
    return np.concatenate([f.reshape(-1, 2) for f in fields], axis=1).ravel()


def split(u: FloatArray, cases: int) -> list[FloatArray]:
    nodal = u.reshape(-1, 2 * cases)
    return [nodal[:, 2 * k:2 * k + 2].ravel() for k in range(cases)]


def strain_matrix(x: float, y: float, cases: int) -> FloatArray:
    """Strains (3 K) from the element's displacements in the numbering of Equations."""
    one = _strain_matrix(x, y)
    out = np.zeros((3 * cases, 8 * cases))
    for k in range(cases):
        for node in range(4):
            at = node * 2 * cases + 2 * k
            out[3 * k:3 * k + 3, at:at + 2] = one[:, 2 * node:2 * node + 2]
    return out


class _Cases:
    """All load cases in the frame: solves for displacements and evaluates the bound's terms."""

    def __init__(self, problem: Problem, stretch: Stretch, loads: Loads):
        self.problem = problem
        self.nx, self.ny = problem.nx, problem.ny
        self.nu = problem.material.poissons_ratio
        self.count = len(problem.load_cases)
        self.importance = np.array([lc.weight for lc in problem.load_cases])
        self.force: FloatArray = stacked([lc.force for lc in problem.load_cases])
        self.stretch = stretch
        self.loads = loads
        self.points = self.nx * self.ny * self.count <= POINT_ELEMENTS
        self.up = np.kron(np.eye(self.count), _UP)
        # straight lines to the known end value; the search replaces them if it is not known
        t = np.linspace(0.0, 1.0, self.ny + 1)[:, None, None]
        self.initial: FloatArray = t * loads.end[None]
        self.reference = self.initial

    @cached_property
    def equations(self) -> Equations:
        return Equations(self.problem)

    def materials(self, fade: Fade) -> _Materials | None:
        return _materials(self.nx, self.ny, self.nu, self.importance, fade, self.stretch)

    def prestrain(self, fade: Fade, m: _Materials, rows: slice, jump: bool = True
                  ) -> tuple[FloatArray, FloatArray, float]:
        """e at the lower and upper border of the elements in ``rows`` (without the part of
        step 9 if not ``jump``), and their share of the constant without K. Subtracting q(H) / 2 changes nothing if q has the right end value."""
        q = self.reference[rows.start:rows.stop + 1]
        lo, hi, rise = q[:-1], q[1:], np.diff(q, axis=0)
        middle = self.reference[-1] / 2
        turn = np.einsum("ia,cij->caj", self.up, m.slope) / 2
        shift = np.einsum("ia,cij,rcj->rca", self.up, m.strength, rise, optimize=True)
        lower, upper = (np.einsum("caj,rcj->rca", turn, c - middle) + shift for c in (lo, hi))
        constant = float(np.einsum("rci,cij,rcj->", lo, m.slope, hi, optimize=True) / 2
                         - np.einsum("rci,cij,rcj->", rise, m.strength, rise, optimize=True))
        if not self.stretch.free_end:
            extra = np.einsum("caj,cj->ca", turn, self.loads.below) / 2
            above = np.einsum("cij,cj->i", antisymmetric(self.loads.middle(fade), self.count),
                              self.loads.above)
            lines = self.loads.lines(self.stretch)
            extra[lines] -= above @ self.up / (4 * (lines.stop - lines.start))
            lower, upper = lower + extra, upper + extra
        passed = self.loads.passed
        if passed is not None and jump:
            lines, extra = passed.lines, passed.strains(self.up) @ passed.jump
            lower[:, lines] += extra
            upper[:, lines] += extra
        return lower, upper, constant

    def prepare(self, fade: Fade, solve: bool = True) -> bool:
        """Set up a translation, with the element matrices if it is to be solved."""
        m = self.materials(fade)
        if m is None:
            return False
        self.fade, self.m = fade, m
        self.lower, self.upper, self.constant = self.prestrain(fade, m, slice(0, self.ny),
                                                               jump=not solve)
        if not solve:
            return True
        # stiffness, load and self energy per density value (last but two axes: density values)
        places = ([(_GRID[a], _GRID[b], m.stiffness[a], w) for a, b, w in _POINTS] if self.points
                  else [(x, y, m.stiffness[_CENTRE], 0.25) for x, y in _GAUSS])
        count, size = len(places) if self.points else 1, 8 * self.count
        self.weights = np.array([w for *_, w in places]) if self.points else np.ones(1)
        self.ke = np.zeros((self.nx, count, size, size))
        self.load = np.zeros((self.ny, self.nx, count, size))
        self.self_energy = np.zeros((self.ny, self.nx, count))
        for k, (x, y, c, w) in enumerate(places):
            at, share = (k, 1.0) if self.points else (0, w)
            b = strain_matrix(x, y, self.count)
            e = self.lower * (1 - y) + self.upper * y
            ce = np.einsum("cij,rcj->rci", c, e)
            self.ke[:, at] += share * np.einsum("ka,cki,ib->cab", b, c, b, optimize=True)
            self.load[:, :, at] += share * ce @ b
            self.self_energy[:, :, at] += share * np.sum(e * ce, axis=-1)
        if self.loads.passed is not None:
            self._prepare_jump(self.loads.passed, places)
        return True

    def _prepare_jump(self, passed: Passed, places: list[Any]) -> None:
        """The element terms per unit of the multipliers. Until here e was without its jump."""
        strains, lines = passed.strains(self.up), passed.lines
        count, n = self.load.shape[2], strains.shape[1]
        self.own = self.lower, self.upper, self.load, self.self_energy
        self.jump_load = np.zeros((self.nx, count, 8 * self.count, n))
        self.jump_energy = np.zeros((self.nx, count, n, n))
        self.mixed_energy = np.zeros((self.ny, self.nx, count, n))
        for k, (x, y, c, w) in enumerate(places):
            at, share = (k, 1.0) if self.points else (0, w)
            stress = share * c[lines] @ strains
            e = self.lower[:, lines] * (1 - y) + self.upper[:, lines] * y
            self.jump_load[lines, at] += strain_matrix(x, y, self.count).T @ stress
            self.jump_energy[lines, at] += strains.T @ stress
            self.mixed_energy[:, lines, at] += np.einsum("rci,cit->rct", e, stress)

    def _solve_jump(self, passed: Passed, weighted: FloatArray, us: FloatArray) -> FloatArray:
        """Combines the solutions without a jump and for unit jumps so that the relaxed part
        passes on the required force, and adds the jump to the element terms."""
        ue = us[self.equations.dofs].reshape(self.ny, self.nx, -1, us.shape[1])
        force = np.einsum("rcp,cpit,rcik->tk", weighted, self.jump_load, ue, optimize=True)
        own = force[:, 0] - np.einsum("rcp,rcpt->t", weighted, self.mixed_energy)
        slope = np.einsum("rcp,cpst->st", weighted, self.jump_energy) - force[:, 1:]
        t = passed.jump = np.linalg.solve(slope, own - passed.values)
        lower, upper, load, energy = self.own
        extra = np.zeros((self.nx, lower.shape[2]))
        extra[passed.lines] = passed.strains(self.up) @ t
        self.lower, self.upper = lower + extra, upper + extra
        self.load = load + self.jump_load @ t
        self.self_energy = (energy + 2 * self.mixed_energy @ t
                            + np.einsum("s,cpst,t->cp", t, self.jump_energy, t))
        out: FloatArray = us @ np.r_[1.0, t]
        return out

    def solve(self, density: FloatArray) -> FloatArray:
        """Displacements for densities of shape (ny, nx, values); the energy per value."""
        weighted = density * self.weights
        dofs = self.equations.dofs.reshape(self.ny, self.nx, -1)

        def assembled(f: FloatArray) -> FloatArray:
            return np.bincount(dofs.ravel(), weights=f.ravel(), minlength=self.force.size)

        passed = self.loads.passed
        own = self.load if passed is None else self.own[2]
        rhs = [self.force + assembled(np.einsum("rcp,rcpi->rci", weighted, own))]
        if passed is not None:
            rhs += [assembled(np.einsum("rcp,cpi->rci", weighted, self.jump_load[..., k]))
                    for k in range(passed.jump.size)]
        us = self.equations.solve(self.ke, weighted, np.stack(rhs, axis=1))
        self.u = us[:, 0] if passed is None else self._solve_jump(passed, weighted, us)
        ue = self.u[dofs]
        energy: FloatArray = (np.einsum("rci,cpij,rcj->rcp", ue, self.ke, ue, optimize=True)
                              - 2 * np.einsum("rci,rcpi->rcp", ue, self.load) + self.self_energy)
        return energy

    def samples(self) -> FloatArray:
        out = np.empty((self.ny, self.nx, len(_GRID), len(_GRID)))
        nodal = self.u.reshape(self.ny + 1, self.nx + 1, -1)
        ue = np.concatenate([nodal[:-1, :-1], nodal[:-1, 1:], nodal[1:, 1:], nodal[1:, :-1]],
                            axis=2)
        for a, x in enumerate(_GRID):
            for b, y in enumerate(_GRID):
                d = (ue @ strain_matrix(x, y, self.count).T
                     - (self.lower * (1 - y) + self.upper * y))
                out[:, :, a, b] = np.einsum("rci,rci->rc", d, np.einsum(
                    "cij,rcj->rci", self.m.stiffness[a], d))
        return out

    def field(self, density: FloatArray) -> FloatArray:
        """The first-order fields P of the current relaxed solution."""
        ue = self.u[self.equations.dofs].reshape(self.ny, self.nx, -1)
        d = ue @ strain_matrix(0.5, 0.5, self.count).T - (self.lower + self.upper) / 2
        s = (np.einsum("cij,rcj->rci", self.m.stiffness[_CENTRE], d)
             * (density @ self.weights)[..., None])
        q = np.zeros((self.ny + 1, self.nx, 2 * self.count))
        q[1:] = np.cumsum(s @ self.up.T, axis=0)
        if self.stretch.free_end:
            end = self.loads.end
            q += np.linspace(0.0, 1.0, self.ny + 1)[:, None, None] * (end - q[-1])
            q[-1] = end
        return q


@dataclass
class Passed:
    """The condition N c = values on the force c that a stretch between supports passes on, and
    its multiplier (step 9)."""

    lines: slice             # columns of the first ramp and up to the first load
    directions: FloatArray   # N (conditions, 2 K)
    values: FloatArray
    jump: FloatArray         # t

    def strains(self, up: FloatArray) -> FloatArray:
        """Contribution to e in every column of ``lines``, per unit of each multiplier."""
        out: FloatArray = up.T @ self.directions.T / (self.lines.stop - self.lines.start)
        return out


@dataclass
class Loads:
    """What the boundary contributes, per column (steps 2, 6, 7 and 8)."""

    blocked: NDArray[np.bool_]   # beside loads or supports: W must be constant there
    swept: FloatArray            # integral of P dP^T along the lower and upper side
    sides: FloatArray            # the same along the left and right side (2, 2 K, 2 K)
    start: FloatArray            # P(0), if P is known at both ends, else zero
    end: FloatArray              # P(H) - P(0), likewise
    below: FloatArray            # P(0), if P(H) is not known, else zero
    above: FloatArray            # increment of P along the upper side, likewise
    passed: Passed | None = None

    def lines(self, stretch: Stretch) -> slice:
        """The columns of the stretch before its first load: all pass on the same force."""
        inside = np.flatnonzero(self.blocked[stretch.first:stretch.last])
        count = int(inside[0]) if inside.size else stretch.last - stretch.first
        return slice(stretch.first, stretch.first + count)

    def with_force(self, stretch: Stretch, force: FloatArray) -> Loads:
        """For a stretch between supports that passes on the force c = ``force``."""
        first, last = stretch.first, stretch.last
        above = self.above[first:last]
        end = np.zeros_like(self.end)
        end[first:last] = force + np.cumsum(above, axis=0) - above - self.below[first:last]
        nothing = np.zeros_like(end)
        return Loads(self.blocked, self.swept - np.einsum("i,cj->cij", force, self.above),
                     self.sides, self.below, end, nothing, nothing,
                     Passed(self.lines(stretch), np.eye(force.size), force,
                            np.zeros(force.size)))

    def pull(self, stretch: Stretch, fade: Fade) -> FloatArray:
        """Derivative of K with respect to the force that a stretch between supports passes on.
        That of the bound is this minus 2 t."""
        def constant(force: FloatArray) -> float:
            return self.with_force(stretch, force).known(fade)
        size = self.end.shape[1]
        return np.array([constant(e) - constant(np.zeros(size)) for e in np.eye(size)])

    @staticmethod
    def middle(fade: Fade) -> FloatArray:
        out: FloatArray = (fade.entries[:-1] + fade.entries[1:]) / 2
        return out

    def known(self, fade: Fade) -> float:
        """K for a translation."""
        cases = self.end.shape[1] // 2
        slope = antisymmetric(np.diff(fade.entries, axis=0), cases)
        jump = 0.0 if self.passed is None else 2 * float(self.passed.jump @ self.passed.values)
        return 0.5 * float(
            np.sum(antisymmetric(self.middle(fade), cases) * self.swept)
            - np.einsum("ci,cij,cj->", self.start, slope, self.end)
            + np.sum(antisymmetric(fade.entries[[0, -1]], cases) * self.sides)) - jump


@dataclass
class FadedBound:
    value: float                      # times E t
    stretch: Stretch
    fade: Fade
    level: float
    displacements: list[FloatArray]   # per load case, in the frame, times E t and weight
    reference: FloatArray             # (ny + 1, columns on which W changes, 2 K) in the frame


class Relaxation:
    """The faded relaxation of a whole problem in its frame."""

    def __init__(self, problem: Problem, stretch: Stretch, loads: Loads, work: Any):
        self.problem = problem
        self.stretch = stretch
        self.density: FloatArray | None = None   # the relaxed solution to start from
        self.step = 1.0              # of the references towards the relaxed solution
        self.tolerance = TOLERANCE
        self.iterations = ITERATIONS
        self.work = work             # (case index, displacement) -> external work
        self.cases = _Cases(problem, stretch, loads)
        shape = (problem.ny, problem.nx)
        label = topology.components(~problem.keep_out, problem.nx, problem.ny)
        forces = [lc.force for lc in problem.load_cases]
        active = np.zeros(problem.n_elements, dtype=bool)
        for comp in range(int(np.max(label, initial=-1)) + 1):
            elements = np.flatnonzero(label == comp)
            if topology.loaded(topology.nodes_of(elements, problem.nx), forces):
                active[elements] = True
        self.active = active.reshape(shape)
        self.preserved = problem.preserved.reshape(shape)
        self.usable = problem.free.reshape(shape)
        self.room = problem.budget * problem.n_elements - float(problem.preserved.sum())

    def start_from(self, coarse: Relaxation) -> None:
        """Take over density and references of the relaxation on the mesh with doubled element
        size, so that few steps are left on this mesh."""
        if coarse.density is not None:
            mean = (coarse.density @ coarse.cases.weights)[..., None]
            self.density = np.repeat(np.repeat(mean, 2, axis=0), 2, axis=1)
            if self.cases.points:
                self.density = np.repeat(self.density, len(_POINTS), axis=2)
        self.step = coarse.step
        self.take_references(coarse)

    def take_references(self, coarse: Relaxation) -> None:
        """The same reference fields as on the mesh with doubled element size."""
        q = np.repeat(coarse.cases.reference, 2, axis=1)
        fine = np.empty((self.problem.ny + 1, self.problem.nx, q.shape[2]))
        fine[::2], fine[1::2] = q, (q[:-1] + q[1:]) / 2
        self.cases.reference = fine

    def polish(self, fade: Fade, rounds: int = POLISH_ROUNDS, step: float = 1.0
               ) -> FadedBound | None:
        """The bound after ``start_from``. The relaxation is only improved while that helps the
        bound: with one density per element, a converged solution has checkerboards, which
        make the bound worse."""
        self.iterations, self.tolerance = POLISH_ITERATIONS, ASCENT_TOLERANCE
        self.step = step
        best = self.evaluate(fade, rounds, patience=2)
        self.iterations, self.tolerance = ITERATIONS, TOLERANCE
        return best

    def evaluate(self, fade: Fade, updates: int, patience: int = 1000
                 ) -> FadedBound | None:
        """The best bound found in ``updates`` steps of the references q.

        The bound is concave in q, and its gradient vanishes where q equals the first-order
        field of the relaxed solution. A full step to that field can overshoot, above all for
        the section force c, so a step that does not help is taken back and halved. Ends early
        after ``patience`` steps in a row that brought almost nothing."""
        cases = self.cases
        best: FadedBound | None = None
        density = self.density
        base = target = cases.reference
        solved, passed = np.zeros(0), cases.loads.passed
        jump = np.zeros(0)
        failures = 0
        for _ in range(updates):
            if not cases.prepare(fade):
                return None
            density = self._optimize(density)
            bound = self._bound(fade)
            helped = best is None or bound.value > best.value * (1 + POLISH_TOLERANCE)
            failures = 0 if helped else failures + 1
            if best is None or bound.value > best.value:
                best, self.density = bound, density
                solved, base, target = cases.u, cases.reference, cases.field(density)
                jump = passed.jump if passed is not None else jump
            else:
                self.step /= 2
            cases.reference = base + self.step * (target - base)
            if failures == patience:
                break
        cases.reference, cases.u = base, solved
        if passed is not None:
            passed.jump = jump
        return best

    def _optimize(self, density: FloatArray | None) -> FloatArray:
        weights = self.cases.weights
        free = self.active & self.usable
        shape = (*free.shape, weights.size)
        share = np.broadcast_to(weights, shape)[free]
        room = self.room
        x = (np.broadcast_to(self.active[..., None], shape).astype(float) if density is None
             else density)
        if density is None and free.any():
            x[free] = min(1.0, room / free.sum())
        for _ in range(self.iterations):
            energy = np.maximum(self.cases.solve(x), 1e-300)
            value = 2 * float(self.cases.force @ self.cases.u)
            if not free.any() or room >= free.sum():
                break
            current = value - float(np.sum(energy * x * weights))
            order = np.argsort(energy[free], axis=None)[::-1]
            taken = np.cumsum(share.ravel()[order])
            full = share.ravel()[order] * np.clip(1 - (taken - room) / share.ravel()[order], 0, 1)
            top = float(energy[free].ravel()[order] @ full)
            reached = value - float(np.sum((energy * weights)[self.active & ~free])) - top
            if current - reached <= self.tolerance * abs(current):
                break
            y = fill(x[free] * energy[free] ** UPDATE_POWER, np.maximum(1e-5, x[free] - 0.3),
                     np.minimum(1.0, x[free] + 0.3), room, share)
            x = x.copy()
            x[free] = y
        return x

    def _bound(self, fade: Fade) -> FadedBound:
        cases = self.cases
        samples = cases.samples()
        us = split(cases.u, cases.count)
        known = (2 * sum(self.work(k, u) for k, u in enumerate(us)) + cases.constant
                 + cases.loads.known(fade))
        solid = float(np.sum(samples[self.preserved] * _WEIGHTS))
        candidates = samples[self.usable]

        def spent(level: float) -> float:
            return float(level * self.room
                         + np.sum(np.maximum(candidates - level, 0.0) * _WEIGHTS))
        top = float(samples.max())
        found = minimize_scalar(spent, bounds=(0.0, top), method="bounded",
                                options={"xatol": 1e-9 * top})
        level = min((0.0, float(found.x)), key=spent)
        return FadedBound(float(known) - solid - spent(level), self.stretch, fade, level, us,
                          cases.reference[:, fade.varying()].copy())

    def profile(self, ramp: float) -> FloatArray | None:
        """Rises from 0 at the supported ends of the stretch to 1 over about ``ramp`` columns,
        or None if loads leave no room."""
        s, blocked = self.stretch, self.cases.loads.blocked
        x = np.arange(self.problem.nx + 1)
        if s.rollers:
            return np.ones(x.size)
        inside = np.flatnonzero(blocked[s.first:s.last])
        room = int(inside[0]) if inside.size else s.last - s.first
        far_room = s.last - s.first - 1 - int(inside[-1]) if inside.size else s.last - s.first
        first = min(round(ramp), room)
        if s.free_end and not s.passes:
            return None if first < 2 else np.clip((x - s.first) / first, 0.0, 1.0)
        far = min(round(ramp), far_room)
        if first + far > s.last - s.first:
            first = far = (s.last - s.first) // 2
        if min(first, far) < 2:
            return None
        out: FloatArray = np.minimum(np.clip((x - s.first) / first, 0.0, 1.0),
                                     np.clip((s.last - x) / far, 0.0, 1.0))
        return out

    def fade(self, kappa: FloatArray, ramp: float, alpha: float) -> Fade | None:
        """A translation without coupling, with one kappa per load case."""
        cases = self.cases
        shape = self.profile(ramp)
        if shape is None or alpha <= 0:
            return None
        entries = np.array([2 * cases.importance[a // 2] * kappa[a // 2] if a // 2 == b // 2
                            else 0.0 for a, b in pairs(cases.count)])
        return Fade(shape[:, None] * entries, np.tile([alpha ** -0.5, alpha ** 0.5], cases.count))

    def restart(self) -> None:
        """Forget the references found by earlier evaluations. The density stays: it is a good
        start for a similar translation."""
        self.step = 1.0
        self.cases.reference = self.cases.initial

    def _try(self, fade: Fade | None, updates: int) -> float:
        """The bound for a translation, from the first references. Minus infinity if it is not
        admissible."""
        if fade is None:
            return -np.inf
        self.restart()
        bound = self.evaluate(fade, updates)
        return -np.inf if bound is None else bound.value

    def search(self, start: list[float]) -> Fade:
        """A good translation. ``start`` holds constant ones per load case, for rollers."""
        cases = self.cases
        nu, count = cases.nu, cases.count
        nothing = Fade(np.zeros((self.problem.nx + 1, len(pairs(count)))), np.ones(2 * count))
        plain = self.evaluate(nothing, 1)
        best = (plain.value if plain else -np.inf, nothing)
        if (self.stretch.rollers or self.stretch.passes or not self.stretch.free_end) \
                and self.density is not None:
            cases.initial = cases.field(self.density)  # of the plain relaxation
        if self.stretch.rollers:
            constant = self.fade(np.array(start), 0.0, ALPHAS[0])
            assert constant is not None
            return self._ascend(constant, *self._knots())
        shape = None
        ny = self.problem.ny
        for sign in (1.0, -1.0):
            for share in (FIRST_KAPPA_SHARE, 0.6 * FIRST_KAPPA_SHARE):
                kappa = share * (1 - nu if sign > 0 else 1 + nu) * sign
                for ramp in RAMPS:
                    for alpha in ALPHAS:
                        trial = self.fade(np.full(count, kappa), ramp * ny, alpha)
                        value = self._try(trial, 2)
                        if trial is not None and value > best[0]:
                            best, shape = (value, trial), (kappa, ramp, alpha)
            if shape is not None:
                break
        if shape is None and count == 1:
            return nothing
        if count == 1:
            return self._refine(*best, *shape)  # type: ignore[misc]
        return self._coupled(*best, RAMPS[1] if shape is None else shape[1])

    def _refine(self, best: float, chosen: Fade, kappa: float, ramp: float, alpha: float) -> Fade:
        """Search around the best trial for one load case. Free profiles bring nothing next to
        supports, because the cost of the ramp dominates there."""
        def trial(z: FloatArray) -> Fade | None:
            return self.fade(z[:1], z[1] * self.problem.ny, float(z[2])) if z[1] > 0 else None

        start = np.array([kappa, ramp, alpha])
        simplex = start + np.vstack([np.zeros(3), np.diag([0.1 * kappa, 0.15, 0.12])])
        found = minimize(lambda z: -self._try(trial(z), 2), start, method="Nelder-Mead",
                         options={"maxfev": REFINE_EVALUATIONS, "initial_simplex": simplex})
        fade = trial(found.x)
        return chosen if fade is None or -float(found.fun) <= best else fade

    def _coupled(self, best: float, chosen: Fade, ramp: float) -> Fade:
        """Couple the load cases. By symmetry the bound is often level where a coupling is
        zero, so each pair of cases is first tried with a finite one of either sign."""
        cases, ny = self.cases, self.problem.ny
        index = pairs(cases.count)
        for i in range(cases.count):
            for j in range(i + 1, cases.count):
                size = 2 * FIRST_COUPLING * np.sqrt(cases.importance[i] * cases.importance[j])
                shape = self.profile(ramp * ny)
                if shape is None:
                    return chosen
                for sign in (1.0, -1.0):
                    extra = np.zeros(len(index))
                    extra[index.index((2 * i, 2 * j))] = -sign * size
                    extra[index.index((2 * i + 1, 2 * j + 1))] = sign * size
                    trial = Fade(chosen.entries + shape[:, None] * extra, chosen.scales)
                    value = self._try(trial, 2)
                    if value > best:
                        best, chosen = value, trial
        for width in (ramp, 0.75 * ramp, 1.35 * ramp):
            shape = self.profile(width * ny)
            if shape is None:
                continue
            trial = Fade(shape[:, None] * chosen.entries[int(np.argmax(shape))], chosen.scales)
            if width != ramp and self._try(trial, 3) <= best:
                continue
            trial = self._ascend(trial, *self._plateau(shape))
            value = self._try(trial, REFERENCE_UPDATES)
            if value > best:
                best, chosen = value, trial
        return chosen

    def _plateau(self, shape: FloatArray) -> tuple[Any, Any]:
        """Parameters of a translation of fixed profile: its entries on the plateau and D."""
        cases = self.cases
        size = np.array([2 * np.sqrt(cases.importance[a // 2] * cases.importance[b // 2])
                         for a, b in pairs(cases.count)])
        top = int(np.argmax(shape))

        def pack(fade: Fade) -> FloatArray:
            out: FloatArray = np.r_[fade.entries[top] / size, np.log(fade.scales)]
            return out

        def unpack(z: FloatArray) -> Fade:
            return Fade(shape[:, None] * (z[:size.size] * size), np.exp(z[size.size:]))
        return pack, unpack

    def _knots(self) -> tuple[Any, Any]:
        """Parameters for rollers: kappa of every load case at the column borders. Borders of
        blocked columns share one value, in between there are knots at a regular distance."""
        cases, blocked = self.cases, self.cases.loads.blocked
        nx = self.problem.nx
        groups: list[NDArray[np.int64]] = []
        x = 0
        while x <= nx:
            end = x
            while end < nx and blocked[end]:
                end += 1
            groups.append(np.arange(x, end + 1))
            after = end + 1
            while after < nx and not blocked[after]:
                after += 1
            steps = max(1, round((after - end) / (KNOT_DISTANCE * self.problem.ny)))
            groups += [np.array([round(end + (after - end) * j / steps)])
                       for j in range(1, steps)]
            x = after
        index = pairs(cases.count)
        own = [index.index((2 * k, 2 * k + 1)) for k in range(cases.count)]
        size = 2 * cases.importance
        at = [int(g[0]) for g in groups]
        places = [p for g in groups for p in (int(g[0]), int(g[-1]))]

        def pack(fade: Fade) -> FloatArray:
            return np.concatenate([np.r_[fade.entries[at, own[k]] / size[k],
                                         fade.scales[2 * k + 1] / fade.scales[2 * k]]
                                   for k in range(cases.count)])

        def unpack(z: FloatArray) -> Fade:
            entries = np.zeros((nx + 1, len(index)))
            scales = np.ones(2 * cases.count)
            for k, part in enumerate(np.split(z, cases.count)):
                kappa = np.interp(np.arange(nx + 1), places, np.repeat(part[:-1], 2))
                slope = np.diff(kappa)
                kappa[1:] = kappa[0] + np.cumsum(np.where(np.abs(slope) < 1e-12, 0.0, slope))
                entries[:, own[k]] = size[k] * kappa
                alpha = max(float(part[-1]), 1e-3)
                scales[2 * k:2 * k + 2] = alpha ** -0.5, alpha ** 0.5
            return Fade(entries, scales)
        return pack, unpack

    def _ascend(self, fade: Fade, pack: Any, unpack: Any) -> Fade:
        """Improve all parameters together by a proximal bundle method, which suits concave
        functions with kinks (|W'|): each solve gives a plane above the bound, and the next
        point maximizes the lowest plane minus a penalty for the distance to the best point.
        The planes need no further solves: at the best displacements and references, only the
        explicit dependence of the bound on the translation counts."""
        cases = self.cases

        def explicit(z: FloatArray) -> float:
            trial = unpack(z)
            return self._bound(trial).value if cases.prepare(trial, solve=False) else -np.inf

        def plane(z: FloatArray) -> tuple[float, FloatArray] | None:
            """Value of the bound at z, relative to the start, and its slope."""
            self.step = 1.0
            bound = self.evaluate(unpack(z), 3)
            if bound is None:
                return None
            shifts = FINITE_STEP * np.eye(z.size)
            slope = np.array([explicit(z + d) - explicit(z - d) for d in shifts])
            slope /= 2 * FINITE_STEP * scale
            return (bound.value / scale, slope) if np.isfinite(slope).all() else None

        self.restart()
        first = self.evaluate(fade, REFERENCE_UPDATES)
        if first is None:
            return fade
        scale, self.tolerance = abs(first.value), ASCENT_TOLERANCE
        centre = pack(fade)
        found = plane(centre)
        if found is None:
            self.tolerance = TOLERANCE
            return fade
        best, planes, reach = found[0], [(centre, *found)], FIRST_REACH
        for _ in range(ASCENT_ROUNDS):
            target, promise = _highest(planes, centre, reach)
            if promise - best < ASCENT_TOLERANCE / 2:
                break
            kept = cases.reference, cases.u, self.density
            found = plane(target)
            if found is not None:
                planes = [*planes[-MAX_PLANES:], (target, *found)]
                if found[0] > best + 0.1 * (promise - best):
                    if found[0] > best + 0.5 * (promise - best):
                        reach *= 2
                    centre, best = target, found[0]
                    continue
            cases.reference, cases.u, self.density = kept
            reach /= 4 if found is None else 2
        self.tolerance = TOLERANCE
        result: Fade = unpack(centre)
        return result


def _highest(planes: list[tuple[FloatArray, float, FloatArray]], centre: FloatArray,
             reach: float) -> tuple[FloatArray, float]:
    """Maximizes min_i (v_i + g_i (z - z_i)) - |z - centre|^2 / (2 reach). Solved in the dual:
    the convex combination of the planes with the smallest value."""
    g = np.array([slope for _, _, slope in planes])
    offset = np.array([v + slope @ (centre - z) for z, v, slope in planes])
    # minimize reach / 2 |g^T w|^2 + offset w over w >= 0, sum w = 1
    gram = reach * g @ g.T
    result = minimize(lambda w: 0.5 * w @ gram @ w + offset @ w, np.full(len(planes), 1.0
                      / len(planes)), jac=lambda w: gram @ w + offset, method="SLSQP",
                      bounds=[(0.0, 1.0)] * len(planes), options={"maxiter": 200, "ftol": 1e-12},
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0,
                                   "jac": lambda w: np.ones(w.size)})
    move = reach * g.T @ result.x
    return centre + move, float(np.min(offset + g @ move))


def problem_in_frame(problem: Problem, side: str) -> Problem:
    return setup.parse(to_frame(problem.raw, side), {}, problem.material)

