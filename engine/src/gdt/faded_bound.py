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

w is a supremum of functions affine in position on each element (strain(u) and e are affine,
R depends linearly on x), hence convex there, and the trapezoid rule never underestimates its
positive part. Every choice of kappa, alpha, q and u gives a valid bound.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar

from . import fem, setup, topology
from .filling import fill
from .setup import Problem

FloatArray = NDArray[np.float64]

SIDES = ("left", "right", "bottom", "top")
FIRST_KAPPA_SHARE = 0.85    # of the largest admissible 1 - nu
RAMPS = (0.3, 0.5, 0.8)    # ramp length relative to H
ALPHAS = (0.45, 0.65)
REFINE_EVALUATIONS = 30     # of the search around the best trial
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
    rollers: bool = False   # or all supports are statically determinate rollers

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


@dataclass
class Fade:
    """Translation of one load case: kappa at the column borders, linear in between."""

    kappa: FloatArray
    alpha: float

    def refined(self) -> Fade:
        out = np.empty(2 * self.kappa.size - 1)
        out[::2], out[1::2] = self.kappa, (self.kappa[:-1] + self.kappa[1:]) / 2
        return Fade(out, self.alpha)


@dataclass
class _Materials:
    """R^-1 at the positions _GRID across every column."""

    slope: FloatArray
    strength: FloatArray            # |kappa'| H / (2 pi), or H / pi, per column
    stiffness: list[FloatArray]     # arrays (nx, 3, 3)


def _materials(nx: int, ny: int, nu: float, fade: Fade, stretch: Stretch) -> _Materials | None:
    border = fade.kappa
    slope = np.diff(border)
    strength = np.abs(slope) * ny / (2 * np.pi if stretch.free_end else np.pi)
    out = []
    for x in _GRID:
        v = nu + border[:-1] * (1 - x) + border[1:] * x
        r = np.zeros((nx, 3, 3))
        r[:, 0, 0] = 1 - strength * fade.alpha
        r[:, 1, 1] = 1.0
        r[:, 0, 1] = r[:, 1, 0] = -v
        r[:, 2, 2] = 2 * (1 + v) - strength / fade.alpha
        if np.linalg.eigvalsh(r)[:, 0].min() < 1e-3:
            return None
        out.append(np.linalg.inv(r))
    return _Materials(slope, strength, out)


def _prestrain(q: FloatArray, end: FloatArray, m: _Materials, alpha: float
               ) -> tuple[FloatArray, FloatArray, float]:
    """For some rows of elements, ``end`` being q at the upper end of the lines: e at the lower and upper border of each element, and the constant of step 4 without K.
    Subtracting q(H) / 2 changes nothing if q has the right end value (steps 4 and 6)."""
    bxx, bxy = np.diff(q[:, :, 1], axis=0), -np.diff(q[:, :, 0], axis=0)
    middle = end / 2
    borders = [np.stack([-m.slope * c[:, :, 0] + m.strength * alpha * bxx, np.zeros_like(bxx),
                         -m.slope * c[:, :, 1] + m.strength / alpha * bxy], axis=-1)
               for c in (q[:-1] - middle, q[1:] - middle)]
    lo, hi = q[:-1], q[1:]
    swept = lo[:, :, 0] * hi[:, :, 1] - lo[:, :, 1] * hi[:, :, 0]
    constant = float(np.sum(m.slope * swept)
                     - np.sum(m.strength * (alpha * bxx**2 + bxy**2 / alpha)))
    return borders[0], borders[1], constant


class _Case:
    """One load case in the frame: solves for displacements and evaluates its bound terms."""

    def __init__(self, problem: Problem, index: int, stretch: Stretch, loads: Loads):
        self.problem = problem
        self.nx, self.ny = problem.nx, problem.ny
        self.nu = problem.material.poissons_ratio
        self.weight = problem.load_cases[index].weight
        self.force = problem.load_cases[index].force
        self.stretch = stretch
        self.loads = loads
        self.points = self.nx * self.ny <= POINT_ELEMENTS
        self.index = index
        # straight lines to the known end value; the search replaces them if it is not known
        t = np.linspace(0.0, 1.0, self.ny + 1)[:, None, None]
        self.initial: FloatArray = t * loads.end[None]
        self.reference = self.initial

    @cached_property
    def dofs(self) -> NDArray[np.int64]:
        return fem.element_dofs(self.nx, self.ny).reshape(self.ny, self.nx, 8)

    @cached_property
    def model(self) -> fem.Model:
        return fem.Model(replace(self.problem, load_cases=[self.problem.load_cases[self.index]]))

    def materials(self, fade: Fade) -> _Materials | None:
        return _materials(self.nx, self.ny, self.nu, fade, self.stretch)

    def prestrain(self, fade: Fade, m: _Materials, rows: slice
                  ) -> tuple[FloatArray, FloatArray, float]:
        """e at the lower and upper border of the elements in ``rows``, and their share of the
        constant of step 4 without K."""
        lower, upper, constant = _prestrain(self.reference[rows.start:rows.stop + 1],
                                            self.reference[-1], m, fade.alpha)
        if not self.stretch.free_end:
            extra = -m.slope[:, None] * self.loads.below / 2
            passed = self.loads.middle(fade) @ self.loads.above
            first = self.stretch.first
            inside = np.flatnonzero(self.loads.blocked[first:self.stretch.last])
            count = int(inside[0]) if inside.size else self.stretch.last - first
            extra[first:first + count] += passed / (2 * count)
            for e in (lower, upper):
                e[:, :, 0] += extra[:, 0]
                e[:, :, 2] += extra[:, 1]
        return lower, upper, constant

    def prepare(self, fade: Fade, solve: bool = True) -> bool:
        """Set up a translation, with the element matrices if it is to be solved."""
        m = self.materials(fade)
        if m is None:
            return False
        self.fade, self.m = fade, m
        self.lower, self.upper, self.constant = self.prestrain(fade, m, slice(0, self.ny))
        if not solve:
            return True
        # stiffness, load and self energy per density value (last but two axes: density values)
        places = ([(_GRID[a], _GRID[b], m.stiffness[a], w) for a, b, w in _POINTS] if self.points
                  else [(x, y, m.stiffness[_CENTRE], 0.25) for x, y in _GAUSS])
        count = len(places) if self.points else 1
        self.weights = np.array([w for *_, w in places]) if self.points else np.ones(1)
        self.ke = np.zeros((self.nx, count, 8, 8))
        self.load = np.zeros((self.ny, self.nx, count, 8))
        self.self_energy = np.zeros((self.ny, self.nx, count))
        for k, (x, y, c, w) in enumerate(places):
            at, share = (k, 1.0) if self.points else (0, w)
            b = _strain_matrix(x, y)
            e = self.lower * (1 - y) + self.upper * y
            ce = np.einsum("cij,rcj->rci", c, e)
            self.ke[:, at] += share * np.einsum("ka,cki,ib->cab", b, c, b)
            self.load[:, :, at] += share * ce @ b
            self.self_energy[:, :, at] += share * np.sum(e * ce, axis=-1)
        return True

    def solve(self, density: FloatArray) -> FloatArray:
        """Displacements for densities of shape (ny, nx, values); the energy per value."""
        weighted = density * self.weights
        rhs = self.force + np.bincount(
            self.dofs.ravel(), weights=np.einsum("rcp,rcpi->rci", weighted, self.load).ravel(),
            minlength=self.force.size)
        self.u = self.model.solve_columns(self.ke, weighted, rhs)
        ue = self.u[self.dofs]
        energy: FloatArray = (np.einsum("rci,cpij,rcj->rcp", ue, self.ke, ue, optimize=True)
                              - 2 * np.einsum("rci,rcpi->rcp", ue, self.load) + self.self_energy)
        return energy

    def samples(self) -> FloatArray:
        out = np.empty((self.ny, self.nx, len(_GRID), len(_GRID)))
        ue = self.u[self.dofs]
        for a, x in enumerate(_GRID):
            for b, y in enumerate(_GRID):
                d = ue @ _strain_matrix(x, y).T - (self.lower * (1 - y) + self.upper * y)
                out[:, :, a, b] = np.einsum("rci,cij,rcj->rc", d, self.m.stiffness[a], d)
        return out

    def field(self, density: FloatArray) -> FloatArray:
        """The first-order field p of the current relaxed solution."""
        d = self.u[self.dofs] @ _strain_matrix(0.5, 0.5).T - (self.lower + self.upper) / 2
        s = np.einsum("cij,rcj->rci", self.m.stiffness[_CENTRE], d) * (density @ self.weights)[..., None]
        q = np.zeros((self.ny + 1, self.nx, 2))
        q[1:, :, 0], q[1:, :, 1] = -np.cumsum(s[..., 2], axis=0), np.cumsum(s[..., 0], axis=0)
        if self.stretch.free_end:
            end = self.loads.end
            q += np.linspace(0.0, 1.0, self.ny + 1)[:, None, None] * (end - q[-1])
            q[-1] = end
        return q


@dataclass
class Loads:
    """What the boundary contributes, per column (steps 2, 6 and 7)."""

    blocked: NDArray[np.bool_]   # beside loads or supports: kappa must be constant there
    swept: FloatArray            # integral of p x dp along the lower and upper side
    sides: tuple[float, float]   # the same along the left and right side
    cross: FloatArray            # p(0) x (p(H) - p(0)), if p is known at both ends
    end: FloatArray              # p(H) - p(0), if known, else zero
    below: FloatArray            # p(0), if p(H) is not known, else zero
    above: FloatArray            # increment of p along the upper side, likewise

    @staticmethod
    def middle(fade: Fade) -> FloatArray:
        out: FloatArray = (fade.kappa[:-1] + fade.kappa[1:]) / 2
        return out

    def known(self, fade: Fade) -> float:
        """K of step 4 for a translation."""
        return float(self.middle(fade) @ self.swept - np.diff(fade.kappa) @ self.cross
                     + fade.kappa[0] * self.sides[0] + fade.kappa[-1] * self.sides[1])


@dataclass
class FadedBound:
    value: float                      # times E t
    stretch: Stretch
    fades: list[Fade]
    level: float
    displacements: list[FloatArray]   # in the frame, times E t
    references: list[FloatArray]      # (ny + 1, columns with kappa' != 0, 2) in the frame


class Relaxation:
    """The faded relaxation of a whole problem in its frame."""

    def __init__(self, problem: Problem, stretch: Stretch, loads: list[Loads], work: Any):
        self.problem = problem
        self.stretch = stretch
        self.density: FloatArray | None = None   # the relaxed solution to start from
        self.step = 1.0              # of the references towards the relaxed solution
        self.tolerance = TOLERANCE
        self.iterations = ITERATIONS
        self.work = work             # (case index, displacement) -> external work
        self.cases = [_Case(problem, k, stretch, own) for k, own in enumerate(loads)]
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
            mean = (coarse.density @ coarse.cases[0].weights)[..., None]
            self.density = np.repeat(np.repeat(mean, 2, axis=0), 2, axis=1)
            if self.cases[0].points:
                self.density = np.repeat(self.density, len(_POINTS), axis=2)
        self.step = coarse.step
        self.take_references(coarse)

    def take_references(self, coarse: Relaxation) -> None:
        """The same reference fields as on the mesh with doubled element size."""
        for mine, theirs in zip(self.cases, coarse.cases):
            q = np.repeat(theirs.reference, 2, axis=1)
            mine.reference = np.empty((mine.ny + 1, mine.nx, 2))
            mine.reference[::2] = q
            mine.reference[1::2] = (q[:-1] + q[1:]) / 2

    def polish(self, fades: list[Fade]) -> FadedBound | None:
        """The bound after ``start_from``. The relaxation is only improved while that helps the
        bound: with one density per element, a converged solution has checkerboards, which
        make the bound worse."""
        self.iterations, self.tolerance = POLISH_ITERATIONS, ASCENT_TOLERANCE
        self.step = 1.0
        best = self.evaluate(fades, POLISH_ROUNDS, patience=2)
        self.iterations, self.tolerance = ITERATIONS, TOLERANCE
        return best

    def evaluate(self, fades: list[Fade], updates: int, patience: int = 1000
                 ) -> FadedBound | None:
        """The best bound found in ``updates`` steps of the references q.

        The bound is concave in q, and its gradient vanishes where q equals the first-order
        field of the relaxed solution. A full step to that field can overshoot, above all for
        the section force c, so a step that does not help is taken back and halved. Ends early
        after ``patience`` steps in a row that brought almost nothing."""
        best: FadedBound | None = None
        density = self.density
        base = target = [c.reference for c in self.cases]
        solved: list[FloatArray] = []
        failures = 0
        for _ in range(updates):
            if not all(c.prepare(f) for c, f in zip(self.cases, fades)):
                return None
            density = self._optimize(density)
            bound = self._bound(fades)
            helped = best is None or bound.value > best.value * (1 + POLISH_TOLERANCE)
            failures = 0 if helped else failures + 1
            if best is None or bound.value > best.value:
                best, self.density = bound, density
                solved = [c.u for c in self.cases]
                base = [c.reference for c in self.cases]
                target = [c.field(density) for c in self.cases]
            else:
                self.step /= 2
            for c, b, t in zip(self.cases, base, target):
                c.reference = b + self.step * (t - b)
            if failures == patience:
                break
        for c, b, u in zip(self.cases, base, solved):
            c.reference, c.u = b, u
        return best

    def _optimize(self, density: FloatArray | None) -> FloatArray:
        weights = self.cases[0].weights
        free = self.active & self.usable
        shape = (*free.shape, weights.size)
        share = np.broadcast_to(weights, shape)[free]
        room = self.room
        x = (np.broadcast_to(self.active[..., None], shape).astype(float) if density is None
             else density)
        if density is None and free.any():
            x[free] = min(1.0, room / free.sum())
        for _ in range(self.iterations):
            energy = np.maximum(sum(c.weight * c.solve(x) for c in self.cases), 1e-300)
            value = sum(2 * c.weight * float(c.force @ c.u) for c in self.cases)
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

    def _bound(self, fades: list[Fade]) -> FadedBound:
        samples = np.sum([c.weight * c.samples() for c in self.cases], axis=0)
        known = sum(c.weight * (2 * self.work(k, c.u) + c.constant + c.loads.known(f))
                    for k, (c, f) in enumerate(zip(self.cases, fades)))
        solid = float(np.sum(samples[self.preserved] * _WEIGHTS))
        candidates = samples[self.usable]

        def spent(level: float) -> float:
            return float(level * self.room
                         + np.sum(np.maximum(candidates - level, 0.0) * _WEIGHTS))
        top = float(samples.max())
        found = minimize_scalar(spent, bounds=(0.0, top), method="bounded",
                                options={"xatol": 1e-9 * top})
        level = min((0.0, float(found.x)), key=spent)
        return FadedBound(float(known) - solid - spent(level), self.stretch, list(fades), level,
                          [c.u.copy() for c in self.cases],
                          [c.reference[:, np.diff(f.kappa) != 0].copy()
                           for c, f in zip(self.cases, fades)])

    def fade(self, k: int, kappa: float, ramp: float, alpha: float) -> Fade | None:
        """A translation that rises to ``kappa`` over about ``ramp`` columns at the supported
        ends of the stretch, or None if loads leave no room."""
        s, blocked = self.stretch, self.cases[k].loads.blocked
        x = np.arange(self.problem.nx + 1)
        if s.rollers:
            return Fade(np.full(x.size, kappa), alpha)
        inside = np.flatnonzero(blocked[s.first:s.last])
        room = int(inside[0]) if inside.size else s.last - s.first
        far_room = s.last - s.first - 1 - int(inside[-1]) if inside.size else s.last - s.first
        first = min(round(ramp), room)
        if s.free_end:
            if first < 2:
                return None
            return Fade(kappa * np.clip((x - s.first) / first, 0.0, 1.0), alpha)
        far = min(round(ramp), far_room)
        if first + far > s.last - s.first:
            first = far = (s.last - s.first) // 2
        if min(first, far) < 2:
            return None
        return Fade(kappa * np.minimum(np.clip((x - s.first) / first, 0.0, 1.0),
                                       np.clip((s.last - x) / far, 0.0, 1.0)), alpha)

    def restart(self) -> None:
        """Forget the references found by earlier evaluations. The density stays: it is a good
        start for a similar translation."""
        self.step = 1.0
        for c in self.cases:
            c.reference = c.initial

    def search(self, start: list[float]) -> list[Fade]:
        """Good translations per load case. ``start`` holds constant ones, for rollers."""
        nu, ny = self.problem.material.poissons_ratio, self.problem.ny
        chosen = [Fade(np.zeros(self.problem.nx + 1), ALPHAS[0]) for _ in self.cases]
        plain = self.evaluate(chosen, 1)
        best = plain.value if plain else -np.inf
        if (self.stretch.rollers or not self.stretch.free_end) and self.density is not None:
            for c in self.cases:
                c.initial = c.field(self.density)  # of the plain relaxation
        if self.stretch.rollers:
            constant = [Fade(np.full(self.problem.nx + 1, k), ALPHAS[0]) for k in start]
            return self._ascend(constant)
        for k in range(len(self.cases)):
            for sign in (1.0, -1.0):
                share = FIRST_KAPPA_SHARE * (1 - nu if sign > 0 else 1 + nu) * sign
                improved = False
                for kappa in (share, 0.6 * share):
                    for ramp in RAMPS:
                        for alpha in ALPHAS:
                            fade = self.fade(k, kappa, ramp * ny, alpha)
                            if fade is None:
                                continue
                            trial = [*chosen[:k], fade, *chosen[k + 1:]]
                            self.restart()
                            bound = self.evaluate(trial, 2)
                            if bound is not None and bound.value > best:
                                best, chosen, improved = bound.value, trial, True
                                kappa_found, shape = kappa, (ramp, alpha)
                if improved:
                    ramp, alpha = shape
                    best, chosen = self._refine(k, chosen, best, kappa_found, ramp, alpha)
                    break
        return chosen

    def _refine(self, k: int, chosen: list[Fade], best: float, kappa: float, ramp: float,
                alpha: float) -> tuple[float, list[Fade]]:
        """Search around the best trial. Free profiles bring nothing next to supports, because
        the cost of the ramp dominates there."""
        def trial(z: FloatArray) -> list[Fade] | None:
            fade = self.fade(k, float(z[0]), z[1] * self.problem.ny, float(z[2]))
            return None if fade is None else [*chosen[:k], fade, *chosen[k + 1:]]

        def loss(z: FloatArray) -> float:
            fades = trial(z) if z[1] > 0 and z[2] > 0 else None
            if fades is None:
                return float("inf")
            self.restart()
            bound = self.evaluate(fades, 2)
            return float("inf") if bound is None else -bound.value

        start = np.array([kappa, ramp, alpha])
        simplex = start + np.vstack([np.zeros(3), np.diag([0.1 * kappa, 0.15, 0.12])])
        found = minimize(loss, start, method="Nelder-Mead",
                         options={"maxfev": REFINE_EVALUATIONS, "initial_simplex": simplex})
        fades = trial(found.x)
        if fades is None or -float(found.fun) <= best:
            return best, chosen
        return -float(found.fun), fades

    def _knots(self, k: int) -> list[NDArray[np.int64]]:
        """Rollers only: groups of column borders of load case k that share one value of kappa: the borders of
        blocked columns together, and single knots at a regular distance in between."""
        blocked = self.cases[k].loads.blocked
        lo, hi = 0, self.problem.nx
        groups: list[NDArray[np.int64]] = []
        x = lo
        while x <= hi:
            end = x
            while end < hi and blocked[end]:
                end += 1
            groups.append(np.arange(x, end + 1))
            after = end + 1
            while after < hi and not blocked[after]:
                after += 1
            steps = max(1, round((after - end) / (KNOT_DISTANCE * self.problem.ny)))
            groups += [np.array([round(end + (after - end) * j / steps)])
                       for j in range(1, steps)]
            x = after
        return groups

    def _ascend(self, fades: list[Fade]) -> list[Fade]:
        """Improve all knots of kappa and alpha together by a proximal bundle method, which suits concave
        functions with kinks (|kappa'|): each solve gives a plane above the bound, and the next
        point maximizes the lowest plane minus a penalty for the distance to the best point.
        The planes need no further solves: at the best displacements and references, only the
        explicit dependence of the bound on kappa and alpha counts."""
        groups = [self._knots(k) for k in range(len(fades))]
        nx = self.problem.nx

        def pack(f: list[Fade]) -> FloatArray:
            return np.concatenate([np.r_[[one.kappa[g[0]] for g in own], one.alpha]
                                   for one, own in zip(f, groups)])

        def unpack(z: FloatArray) -> list[Fade]:
            out, at = [], 0
            for own in groups:
                x, y = [], []
                for g, value in zip(own, z[at:]):
                    x += [int(g[0]), int(g[-1])]
                    y += [float(value)] * 2
                kappa = np.interp(np.arange(nx + 1), x, y)
                slope = np.diff(kappa)
                kappa[1:] = kappa[0] + np.cumsum(np.where(np.abs(slope) < 1e-12, 0.0, slope))
                at += len(own) + 1
                out.append(Fade(kappa, float(z[at - 1])))
            return out

        def explicit(z: FloatArray) -> float:
            trial = unpack(z)
            if not all(c.prepare(f, solve=False) for c, f in zip(self.cases, trial)):
                return -np.inf
            return self._bound(trial).value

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
        first = self.evaluate(fades, REFERENCE_UPDATES)
        if first is None:
            return fades
        scale, self.tolerance = abs(first.value), ASCENT_TOLERANCE
        centre = pack(fades)
        found = plane(centre)
        if found is None:
            self.tolerance = TOLERANCE
            return fades
        best, planes, reach = found[0], [(centre, *found)], FIRST_REACH
        for _ in range(ASCENT_ROUNDS):
            target, promise = _highest(planes, centre, reach)
            if promise - best < ASCENT_TOLERANCE / 2:
                break
            kept = [(c.reference, c.u) for c in self.cases], self.density
            found = plane(target)
            if found is not None:
                planes = [*planes[-MAX_PLANES:], (target, *found)]
                if found[0] > best + 0.1 * (promise - best):
                    if found[0] > best + 0.5 * (promise - best):
                        reach *= 2
                    centre, best = target, found[0]
                    continue
            (states, self.density) = kept
            for c, (reference, u) in zip(self.cases, states):
                c.reference, c.u = reference, u
            reach /= 4 if found is None else 2
        self.tolerance = TOLERANCE
        return unpack(centre)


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

