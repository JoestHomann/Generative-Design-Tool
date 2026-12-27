"""Cheapest part first: tests the catalogue in order of cost until a part holds.

All loads are carried by membrane forces that do not depend on the thickness, so one analysis of
an outline at 1 mm thickness serves every plate thickness and number of layers. With T = layers x
t, stress and deflection fall with 1 / T. The buckling factor grows with layers x t^3, because
layers that are only stitched together are not counted as one thick plate."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely
from numpy.typing import NDArray

from .. import fem, stress
from ..setup import Problem
from . import plate
from .catalogue import Catalogue
from .setup import FabricationSetup

FloatArray = NDArray[np.float64]

SMALLEST_FRACTION = 0.02  # elements with less material are left out
STRESS_FRACTION = 0.5  # stress is read in elements with at least this much material


@dataclass
class Analysis:
    """Results at limit load. For one-piece parts they hold for 1 mm thickness."""

    problem: str | None = None  # why the outline cannot carry the loads at all
    stress: float = np.inf  # MPa, including the fitting factor
    stress_at: tuple[float, float] = (0.0, 0.0)
    deflection: float = np.inf
    residual: float = 0.0
    bending: FloatArray = field(default_factory=lambda: np.zeros(0))
    membrane: list[FloatArray] = field(default_factory=list)
    buckling: float | None = None


class Analyser:
    """Analyses outlines of one material; ``h`` comes from the problem's mesh."""

    def __init__(self, setup: FabricationSetup, problem: Problem):
        self.p = p = problem
        self.setup = setup
        self.model = fem.Model(p)
        i, j = np.arange(p.n_elements) % p.nx, np.arange(p.n_elements) // p.nx
        self.cells = shapely.box(i * p.h, j * p.h, (i + 1) * p.h, (j + 1) * p.h)
        node = np.arange((p.nx + 1) * (p.ny + 1))
        x, y = (node % (p.nx + 1)) * p.h, (node // (p.nx + 1)) * p.h
        fixed = np.zeros((node.size, 3), dtype=bool)
        tol = 1e-6 * p.h
        for s in setup.lateral:
            inside = ((x >= s.x - tol) & (x <= s.x + s.width + tol)
                      & (y >= s.y - tol) & (y <= s.y + s.height + tol))
            fixed[inside, 0] = True
            if s.clamped:
                fixed[inside] = True
        m = p.material
        self.bending = plate.Buckling(p.nx, p.ny, p.h, m.youngs_modulus_MPa, m.poissons_ratio,
                                      fixed.ravel())
        self.x, self.y = x, y
        self.loaded = [np.flatnonzero((f[0::2] != 0) | (f[1::2] != 0)) for f in self.model.forces]
        d = m.youngs_modulus_MPa / (1 - m.poissons_ratio ** 2) * np.array(
            [[1, m.poissons_ratio, 0], [m.poissons_ratio, 1, 0],
             [0, 0, (1 - m.poissons_ratio) / 2]])
        self.stress_matrix = d @ stress._centroid_b(p.h)

    def fill(self, piece: Any) -> FloatArray:
        """Share of each element that the piece covers."""
        p = self.p
        shapely.prepare(piece)
        fraction = shapely.covers(piece, self.cells).astype(np.float64)
        cut = np.flatnonzero((fraction == 0) & shapely.intersects(piece, self.cells))
        fraction[cut] = shapely.area(shapely.intersection(self.cells[cut], piece)) / p.h ** 2
        out: FloatArray = np.where(fraction < SMALLEST_FRACTION, 0.0, np.minimum(fraction, 1.0))
        return out

    def membrane(self, piece: Any) -> Analysis:
        """A sheet of 1 mm thickness with this outline."""
        fraction = self.fill(piece)
        return self.analyse(fraction, fraction, fraction)

    def analyse(self, fraction: FloatArray, depth: FloatArray, bending: FloatArray) -> Analysis:
        """``depth``: mean depth of material in each element, mm. ``bending``: as in
        ``plate.Buckling.factor``. ``fraction`` decides where stress is read."""
        p = self.p
        touched = np.zeros(p.n_dofs // 2, dtype=bool)
        touched[self.model.dofs[fraction > 0][:, 0::2].ravel() // 2] = True
        if not all(touched[nodes].all() for nodes in self.loaded):
            return Analysis("load beside the material")
        if not self._held(touched):
            return Analysis("not held by the supports")
        sol = self._solve(depth * p.material.youngs_modulus_MPa, touched)
        if sol.max_relative_residual > fem.MAX_RELATIVE_RESIDUAL:
            return Analysis("no reliable solution")
        out = Analysis(bending=bending, residual=sol.max_relative_residual, stress=0.0,
                       deflection=0.0)
        factor = np.where(p.preserved, p.settings.fitting_factor, 1.0)
        for u, nodes in zip(sol.displacements, self.loaded):
            out.membrane.append((self.stress_matrix @ u[self.model.dofs].T).T * depth[:, None])
            vm = np.where(fraction >= STRESS_FRACTION,
                          stress.von_mises(p, self.model, u) * factor, 0.0)
            e = int(np.argmax(vm))
            if vm[e] > out.stress:
                out.stress = float(vm[e])
                out.stress_at = ((e % p.nx + 0.5) * p.h, (e // p.nx + 0.5) * p.h)
            out.deflection = max(out.deflection, float(np.max(np.hypot(u[2 * nodes],
                                                                       u[2 * nodes + 1]))))
        return out

    def _solve(self, modulus: FloatArray, touched: NDArray[np.bool_]) -> fem.Solution:
        """As ``fem.Model.solve``, whose solver takes far longer to set up than these small
        systems take to solve."""
        p = self.p
        used = np.flatnonzero(modulus > 0)
        free = np.flatnonzero(np.repeat(touched, 2) & ~p.fixed)
        number = np.full(p.n_dofs, -1)
        number[free] = np.arange(free.size)
        ix = number[self.model.dofs[used]]
        rows, cols = np.repeat(ix, 8, axis=1).ravel(), np.tile(ix, (1, 8)).ravel()
        keep = (rows >= 0) & (cols >= 0)
        values = (modulus[used, None, None] * self.model.ke).ravel()[keep]
        k = sp.csc_matrix((values, (rows[keep], cols[keep])), shape=(free.size, free.size))
        f = np.stack([force[free] for force in self.model.forces], axis=1)
        x = spla.splu(k).solve(f)
        norm = np.linalg.norm(f, axis=0)
        residual = np.linalg.norm(k @ x - f, axis=0) / np.where(norm > 0, norm, 1.0)
        out = []
        for column in x.T:
            u = np.zeros(p.n_dofs)
            u[free] = column
            out.append(u)
        return fem.Solution(out, float(residual.max()))

    def add_buckling(self, a: Analysis) -> float:
        if a.buckling is None:
            a.buckling = self.bending.factor(a.bending, a.membrane)
            a.membrane = []
        return a.buckling

    def _held(self, touched: NDArray[np.bool_]) -> bool:
        x_nodes = np.flatnonzero(touched & self.p.fixed[0::2])
        y_nodes = np.flatnonzero(touched & self.p.fixed[1::2])
        rows = np.concatenate([
            np.stack([np.ones(x_nodes.size), np.zeros(x_nodes.size), -self.y[x_nodes]], axis=1),
            np.stack([np.zeros(y_nodes.size), np.ones(y_nodes.size), self.x[y_nodes]], axis=1)])
        return rows.shape[0] > 0 and int(np.linalg.matrix_rank(rows)) == 3


@dataclass
class Outcome:
    best: tuple[int, int] | None  # outline, option
    value: float
    lower_bound: float
    complete: bool  # every cheaper part was tested
    rejected: dict[str, int]
    stopped: bool = False  # by the user, through ``progress``


class Search:
    def __init__(self, setup: FabricationSetup, cat: Catalogue):
        self.setup, self.cat = setup, cat
        self.analysers = {k: Analyser(setup, p) for k, p in setup.problems.items()}
        self.done: dict[tuple[int, str], Analysis] = {}
        self.wide: dict[int, bool] = {}

    def values(self, outline: int, option: int) -> dict[str, float]:
        """Stress, deflection and buckling factor of a part (buckling is computed if needed)."""
        o = self.cat.options[option]
        a = self.done[outline, o.stock.material.id]
        depth = o.layers * o.stock.thickness
        factor = self.analysers[o.stock.material.id].add_buckling(a)
        return {"stress_MPa": a.stress / depth, "deflection_mm": a.deflection / depth,
                "buckling_factor": factor * o.layers * o.stock.thickness ** 3}

    def reject(self, outline: int, option: int) -> str | None:
        """Why the part does not hold, or None if it meets every requirement."""
        piece = self.cat.pieces[outline]
        if outline not in self.wide:
            web = float(self.setup.catalogue["min_web_mm"])
            core = piece.buffer(-web / 2 * (1 - 1e-6))
            self.wide[outline] = core.geom_type == "Polygon" and not core.is_empty
        if not self.wide[outline]:
            return "too narrow"
        o = self.cat.options[option]
        key = (outline, o.stock.material.id)
        analyser = self.analysers[o.stock.material.id]
        if key not in self.done:
            self.done[key] = analyser.membrane(piece)
        a = self.done[key]
        if a.problem:
            return a.problem
        depth, r = o.layers * o.stock.thickness, self.setup.requirements
        if a.stress / depth > strength(self.setup, o.stock.material):
            return "stress"
        if r["max_deflection_mm"] is not None and a.deflection / depth > r["max_deflection_mm"]:
            return "deflection"
        factor = analyser.add_buckling(a) * o.layers * o.stock.thickness ** 3
        return "buckling" if factor < r["factor_of_safety"] else None

    def run(self, value: FloatArray, max_analyses: int, progress: Any = None) -> Outcome:
        """Part with the smallest ``value`` (per outline and option) that holds. A
        KeyboardInterrupt from ``progress`` ends the search like the limit on analyses."""
        flat = np.where(self.cat.allowed, value, np.inf).ravel()
        order = np.argsort(flat, kind="stable")[:self.cat.size]
        start = len(self.done)
        rejected: Counter[str] = Counter()
        n, stopped = value.shape[1], False
        for k, c in enumerate(order):
            if len(self.done) - start >= max_analyses:
                break
            if progress and k % 10 == 0:
                try:
                    progress(k, float(flat[c]))
                except KeyboardInterrupt:
                    stopped = True
                    break
            reason = self.reject(*divmod(int(c), n))
            if reason is None:
                v = float(flat[c])
                return Outcome(divmod(int(c), n), v, v, True, dict(rejected))
            rejected[reason] += 1
        else:
            return Outcome(None, np.inf, np.inf, True, dict(rejected))
        # Out of budget: everything before k failed, so its value is a lower bound. Look for any
        # part that holds, first up the list in growing steps, then from the dearest part down,
        # and move towards cheaper ones by bisection.
        bound, low, step, probes = float(flat[order[k]]), k - 1, 1, []
        while k < order.size:
            probes.append(k)
            k, step = k + step, step + max(1, step // 4)
        probes += range(order.size - 1, max(low, order.size - 1 - max_analyses), -1)

        def holds(position: int) -> bool:
            return self.reject(*divmod(int(order[position]), n)) is None

        high = next((q for q in probes if holds(q)), None)
        if high is None:
            return Outcome(None, np.inf, bound, False, dict(rejected), stopped)
        while high - low > 1:
            middle = (low + high) // 2
            low, high = (low, middle) if holds(middle) else (middle, high)
        c = order[high]
        return Outcome(divmod(int(c), n), float(flat[c]), bound, False, dict(rejected), stopped)


def strength(setup: FabricationSetup, material: Any) -> float:
    """Largest stress at limit load: yield, or ultimate divided by the factor of safety."""
    a = material.allowables
    return float(min(a.yield_MPa, a.ultimate_MPa / setup.requirements["factor_of_safety"]))
