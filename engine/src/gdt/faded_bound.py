"""Lower bound against every shape when all supports lie on one side of the envelope.

With clamped supports the boundary integral behind the translation in shape_bounds.py is not
known, because the reactions are free. This module lets the translation fade to zero towards
the supported side, so that the unknown reactions drop out. Frame: the supported side is x = 0,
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

w is a supremum of functions affine in position on each element (strain(u) and e are affine,
R depends linearly on x), hence convex there, and the trapezoid rule never underestimates its
positive part. Every choice of kappa, alpha, q and u gives a valid bound.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize, minimize_scalar

from . import fem, setup, topology
from .setup import Problem

FloatArray = NDArray[np.float64]

SIDES = ("left", "right", "bottom", "top")
FIRST_KAPPA_SHARE = 0.85    # of the largest admissible 1 - nu
RAMPS = (0.3, 0.5, 0.8)    # ramp length relative to H
ALPHAS = (0.45, 0.65)
POLISH_EVALUATIONS = 40     # of the search around the best trial
ITERATIONS = 60
TOLERANCE = 1e-3
REFERENCE_UPDATES = 4
_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
_CENTRE = 2
_WEIGHTS = np.outer([0.125, 0.25, 0.25, 0.25, 0.125], [0.125, 0.25, 0.25, 0.25, 0.125])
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


def supported_side(problem: Problem, fixed_edges: list[tuple[tuple[int, int], tuple[int, int]]]
                   ) -> str | None:
    """The one side of the envelope that holds all supports, or None."""
    nx, ny = problem.nx, problem.ny
    on = {"left": all(a[0] == b[0] == 0 for a, b in fixed_edges),
          "right": all(a[0] == b[0] == nx for a, b in fixed_edges),
          "bottom": all(a[1] == b[1] == 0 for a, b in fixed_edges),
          "top": all(a[1] == b[1] == ny for a, b in fixed_edges)}
    return next((s for s in SIDES if on[s]), None)


def _strain_matrix(x: float, y: float) -> FloatArray:
    b = np.zeros((3, 8))
    dx = np.array([y - 1, 1 - y, y, -y])
    dy = np.array([x - 1, -x, x, 1 - x])
    b[0, 0::2], b[1, 1::2], b[2, 0::2], b[2, 1::2] = dx, dy, dy, dx
    return b


@dataclass
class Fade:
    """Translation of one load case."""

    kappa: float
    ramp: int      # columns
    alpha: float

    def profile(self, nx: int) -> FloatArray:
        out: FloatArray = self.kappa * np.minimum(np.arange(nx + 1) / self.ramp, 1.0)
        return out


@dataclass
class _Materials:
    """R^-1 at the positions _GRID across every column."""

    slope: FloatArray
    strength: FloatArray            # |kappa'| H / (2 pi) per column
    stiffness: list[FloatArray]     # arrays (nx, 3, 3)


def _materials(nx: int, ny: int, nu: float, fade: Fade) -> _Materials | None:
    border = fade.profile(nx)
    slope = np.diff(border)
    strength = np.abs(slope) * ny / (2 * np.pi)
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


def _prestrain(q: FloatArray, m: _Materials, alpha: float) -> tuple[FloatArray, FloatArray, float]:
    """e at the lower and upper border of each element, and the constant of step 4 without K."""
    bxx, bxy = np.diff(q[:, :, 1], axis=0), -np.diff(q[:, :, 0], axis=0)
    borders = [np.stack([-m.slope * c[:, :, 0] + m.strength * alpha * bxx, np.zeros_like(bxx),
                         -m.slope * c[:, :, 1] + m.strength / alpha * bxy], axis=-1)
               for c in (q[:-1], q[1:])]
    lo, hi = q[:-1], q[1:]
    swept = lo[:, :, 0] * hi[:, :, 1] - lo[:, :, 1] * hi[:, :, 0]
    constant = float(np.sum(m.slope * swept)
                     - np.sum(m.strength * (alpha * bxx**2 + bxy**2 / alpha)))
    return borders[0], borders[1], constant


class _Case:
    """One load case in the frame: solves for displacements and evaluates its bound terms."""

    def __init__(self, problem: Problem, index: int, total: FloatArray, swept: float):
        self.problem = problem
        self.nx, self.ny = problem.nx, problem.ny
        self.nu = problem.material.poissons_ratio
        self.weight = problem.load_cases[index].weight
        self.force = problem.load_cases[index].force
        self.total = total        # total load (Fx, Fy)
        self.swept = swept        # integral of G x dG over the unsupported sides
        self.dofs = fem.element_dofs(self.nx, self.ny).reshape(self.ny, self.nx, 8)
        self.model = fem.Model(replace(problem, load_cases=[problem.load_cases[index]]))
        self.reference = self.straight()

    def straight(self) -> FloatArray:
        end = np.array([-self.total[1], self.total[0]])
        t = np.linspace(0.0, 1.0, self.ny + 1)[:, None, None]
        return np.broadcast_to(t * end, (self.ny + 1, self.nx, 2)).copy()

    def prepare(self, fade: Fade) -> bool:
        m = _materials(self.nx, self.ny, self.nu, fade)
        if m is None:
            return False
        self.fade, self.m = fade, m
        self.lower, self.upper, self.constant = _prestrain(self.reference, m, fade.alpha)
        self.ke = np.zeros((self.nx, 8, 8))
        self.load = np.zeros((self.ny, self.nx, 8))
        self.self_energy = np.zeros((self.ny, self.nx))
        c = m.stiffness[_CENTRE]
        for x, y in _GAUSS:
            b = _strain_matrix(x, y)
            e = self.lower * (1 - y) + self.upper * y
            ce = np.einsum("cij,rcj->rci", c, e)
            self.ke += 0.25 * np.einsum("ka,cki,ib->cab", b, c, b)
            self.load += 0.25 * ce @ b
            self.self_energy += 0.25 * np.sum(e * ce, axis=-1)
        return True

    def solve(self, density: FloatArray) -> FloatArray:
        rhs = self.force + np.bincount(self.dofs.ravel(),
                                       weights=(self.load * density[..., None]).ravel(),
                                       minlength=self.force.size)
        self.u = self.model.solve_columns(self.ke, density, rhs)
        ue = self.u[self.dofs]
        energy: FloatArray = (np.einsum("rci,cij,rcj->rc", ue, self.ke, ue)
                                   - 2 * np.sum(ue * self.load, axis=-1) + self.self_energy)
        return energy

    def samples(self) -> FloatArray:
        out = np.empty((self.ny, self.nx, len(_GRID), len(_GRID)))
        ue = self.u[self.dofs]
        for a, x in enumerate(_GRID):
            for b, y in enumerate(_GRID):
                d = ue @ _strain_matrix(x, y).T - (self.lower * (1 - y) + self.upper * y)
                out[:, :, a, b] = np.einsum("rci,cij,rcj->rc", d, self.m.stiffness[a], d)
        return out

    def update_reference(self, density: FloatArray) -> None:
        """Take q from the stresses of the current relaxed solution."""
        d = self.u[self.dofs] @ _strain_matrix(0.5, 0.5).T - (self.lower + self.upper) / 2
        s = np.einsum("cij,rcj->rci", self.m.stiffness[_CENTRE], d) * density[..., None]
        q = np.zeros((self.ny + 1, self.nx, 2))
        q[1:, :, 0], q[1:, :, 1] = -np.cumsum(s[..., 2], axis=0), np.cumsum(s[..., 0], axis=0)
        end = np.array([-self.total[1], self.total[0]])
        q += np.linspace(0.0, 1.0, self.ny + 1)[:, None, None] * (end - q[-1])
        q[-1] = end
        self.reference = q


@dataclass
class FadedBound:
    value: float                      # times E t
    side: str
    fades: list[Fade]
    level: float
    displacements: list[FloatArray]   # in the frame, times E t
    references: list[FloatArray]      # (ny + 1, ramp, 2) in the frame


class Relaxation:
    """The faded relaxation of a whole problem in its frame."""

    def __init__(self, problem: Problem, totals: list[FloatArray], swept: list[float],
                 work: Any, max_ramp: int):
        self.problem = problem
        self.max_ramp = max_ramp
        self.density: FloatArray | None = None   # the relaxed solution to start from
        self.work = work             # (case index, displacement) -> external work
        self.cases = [_Case(problem, k, totals[k], swept[k]) for k in range(len(totals))]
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
            self.density = np.repeat(np.repeat(coarse.density, 2, axis=0), 2, axis=1)
        for mine, theirs in zip(self.cases, coarse.cases):
            q = np.repeat(theirs.reference, 2, axis=1)
            mine.reference = np.empty((mine.ny + 1, mine.nx, 2))
            mine.reference[::2] = q
            mine.reference[1::2] = (q[:-1] + q[1:]) / 2

    def evaluate(self, fades: list[Fade], updates: int) -> FadedBound | None:
        best: FadedBound | None = None
        density = self.density
        for _ in range(updates):
            if not all(c.prepare(f) for c, f in zip(self.cases, fades)):
                return None
            density = self._optimize(density)
            bound = self._bound(fades)
            if best is None or bound.value > best.value:
                best = bound
            for c in self.cases:
                c.update_reference(density)
            self.density = density
        return best

    def _optimize(self, density: FloatArray | None) -> FloatArray:
        free = self.active & self.usable
        x = np.where(self.active, 1.0, 0.0) if density is None else density
        if density is None and free.any():
            x[free] = min(1.0, self.room / free.sum())
        for _ in range(ITERATIONS):
            energy = np.maximum(sum(c.weight * c.solve(x) for c in self.cases), 1e-300)
            value = sum(2 * c.weight * float(c.force @ c.u) for c in self.cases)
            if not free.any() or self.room >= free.sum():
                break
            current = value - float(np.sum(energy * x))
            top = np.sort(energy[free])[::-1][:max(int(self.room), 0)].sum()
            reached = value - float(np.sum(energy[self.active & ~free])) - float(top)
            if current - reached <= TOLERANCE * abs(current):
                break
            lo, hi = 0.0, float(energy[free].max()) * 1e6
            y = x[free]
            while hi - lo > 1e-9 * (hi + lo):
                mid = 0.5 * (lo + hi)
                y = np.clip(x[free] * np.sqrt(energy[free] / mid),
                            np.maximum(1e-5, x[free] - 0.3), np.minimum(1.0, x[free] + 0.3))
                lo, hi = (mid, hi) if y.sum() > self.room else (lo, mid)
            x = x.copy()
            x[free] = y
        return x

    def _bound(self, fades: list[Fade]) -> FadedBound:
        samples = np.sum([c.weight * c.samples() for c in self.cases], axis=0)
        known = sum(c.weight * (2 * self.work(k, c.u) + c.constant + f.kappa * c.swept)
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
        return FadedBound(float(known) - solid - spent(level), "left", list(fades), level,
                          [c.u.copy() for c in self.cases],
                          [c.reference[:, :f.ramp].copy() for c, f in zip(self.cases, fades)])

    def search(self) -> list[Fade]:
        """Good translations per load case, found by trial."""
        nu, ny = self.problem.material.poissons_ratio, self.problem.ny
        none = Fade(0.0, 1, 1.0)
        chosen = [none] * len(self.cases)
        start = self.evaluate(chosen, 1)
        best = start.value if start else -np.inf
        for k in range(len(self.cases)):
            for sign in (1.0, -1.0):
                share = FIRST_KAPPA_SHARE * (1 - nu if sign > 0 else 1 + nu) * sign
                improved = False
                for kappa in (share, 0.6 * share):
                    for ramp in RAMPS:
                        for alpha in ALPHAS:
                            columns = max(2, min(round(ramp * ny), self.max_ramp))
                            trial = list(chosen)
                            trial[k] = Fade(kappa, columns, alpha)
                            self.cases[k].reference = self.cases[k].straight()
                            self.density = None
                            bound = self.evaluate(trial, 2)
                            if bound is not None and bound.value > best:
                                best, chosen, improved = bound.value, trial, True
                if improved:
                    break
            if chosen[k].kappa:
                best, chosen = self._polish(k, chosen, best)
        return chosen

    def _polish(self, k: int, chosen: list[Fade], best: float) -> tuple[float, list[Fade]]:
        ny = self.problem.ny

        def trial(z: FloatArray) -> list[Fade]:
            columns = max(2, min(round(z[1] * ny), self.max_ramp))
            return chosen[:k] + [Fade(float(z[0]), columns, float(z[2]))] + chosen[k + 1:]

        def loss(z: FloatArray) -> float:
            if z[1] <= 0 or z[2] <= 0:
                return float("inf")
            self.cases[k].reference = self.cases[k].straight()
            self.density = None
            bound = self.evaluate(trial(z), REFERENCE_UPDATES)
            return float("inf") if bound is None else -bound.value

        f = chosen[k]
        start = np.array([f.kappa, f.ramp / ny, f.alpha])
        simplex = start + np.vstack([np.zeros(3), np.diag([0.1 * f.kappa, 0.15, 0.12])])
        found = minimize(loss, start, method="Nelder-Mead",
                         options={"maxfev": POLISH_EVALUATIONS, "initial_simplex": simplex})
        return max((best, chosen), (-float(found.fun), trial(found.x)), key=lambda t: t[0])


def problem_in_frame(problem: Problem, side: str) -> Problem:
    return setup.parse(to_frame(problem.raw, side), {}, problem.material)

