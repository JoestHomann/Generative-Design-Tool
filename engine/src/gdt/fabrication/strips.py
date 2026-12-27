"""Parts welded from straight strips of one plate, found by branch and bound with a proof.

The catalogue: strips between the points of a grid (plus the points where loads and supports
act), each with a width and a number of layers. Every part of it meets the *strip rules*:

- The strips alone carry every load case as tension and compression, within the strength of
  strip and end welds and below the buckling load of a strip with hinged ends.
- The same holds for a small sideways force at every joint, so no joint can fold.
- They form a stable frame of hinged joints. So at least as many strips meet at a joint as it
  has free directions, and the same holds for the strips that touch any two joints, or all.
- No two strips cross or lie closer than MIN_ANGLE without a common joint or at one.

These rules and the cost are linear in yes/no choices. ``Model`` writes them as rows
low <= A x <= high in a fixed order the independent checker repeats. Any vector of row
multipliers gives a lower bound on the cost (``safe_bound``), whatever solver it came from. The
search tree with one vector per leaf is therefore a complete proof.

A part must also pass the same analysis of the whole welded part as a one-piece part. That is
not linear: parts that fail it are excluded one by one."""

from __future__ import annotations

import base64
import heapq
import itertools
import math
import zlib
from dataclasses import dataclass, field
from typing import Any

import highspy
import numpy as np
import scipy.sparse as sp
import shapely
from numpy.typing import NDArray

from .. import setup as topology_setup
from . import catalogue, search
from .setup import FabricationSetup, Stock, plate_setup

FloatArray = NDArray[np.float64]

MIN_ANGLE = 15.0  # degrees between strips at a joint
NOMINAL = 0.01  # sideways force at every joint, as a share of the largest load
GOLDEN = 2.399963229728653  # its direction turns by this angle from joint to joint
GAMMA_M2 = 1.25  # partial factor for welds, EN 1993-1-8
SLACK_COST = 50.0  # cost of leaving a nominal force unbalanced, in units of the cutoff
NAMES = {"tack": "Position and tack strips", "weld": "Weld strip ends and layers"}
UNITS = {"tack": "strip ends, layer joints and joints", "weld": "m of 3 mm weld or equal work"}
STRAINS = (1.0, 1.3, 1.7, 2.2, 3.0, 4.0, 6.0)
PROPOSED = 100  # strips a proposal may choose from
TOL = 1e-6


@dataclass(frozen=True)
class Strip:
    start: int
    end: int
    width: float
    layers: int


@dataclass
class Grid:
    points: FloatArray
    fixed: NDArray[np.bool_]  # (n, 2)
    loads: FloatArray  # (cases, n, 2) in kN


def grid(setup: FabricationSetup) -> Grid:
    raw, opt = setup.raw, setup.catalogue["strips"]
    w, h = float(raw["envelope"]["width_mm"]), float(raw["envelope"]["height_mm"])
    margin = min(max(opt["widths_mm"]) / 2, h / 2)
    points: list[tuple[float, float]] = []

    def add(x: float, y: float) -> int:
        for i, (a, b) in enumerate(points):
            if abs(a - x) <= TOL and abs(b - y) <= TOL:
                return i
        points.append((x, y))
        return len(points) - 1

    acting: list[tuple[int, int, float, float]] = []
    for c, lc in enumerate(raw["load_cases"]):
        for ld in lc["loads"]:
            if ld["type"] == "point":
                x, y = ld["x_mm"], ld["y_mm"]
            else:
                mid = (ld["from_mm"] + ld["to_mm"]) / 2
                x, y = {"left": (0.0, mid), "right": (w, mid), "bottom": (mid, 0.0),
                        "top": (mid, h)}[ld["edge"]]
            acting.append((c, add(float(x), float(y)), ld["fx_N"] / 1000, ld["fy_N"] / 1000))
    for j in range(opt["rows"]):
        for i in range(opt["columns"]):
            add(w * i / (opt["columns"] - 1),
                margin + (h - 2 * margin) * j / max(opt["rows"] - 1, 1))
    for s in raw["supports"]:
        inside = [s["x_mm"] - TOL <= x <= s["x_mm"] + s["width_mm"] + TOL
                  and s["y_mm"] - TOL <= y <= s["y_mm"] + s["height_mm"] + TOL for x, y in points]
        if not any(inside):
            add(s["x_mm"] + s["width_mm"] / 2, s["y_mm"] + s["height_mm"] / 2)
    fixed = np.zeros((len(points), 2), dtype=bool)
    for s in raw["supports"]:
        for i, (x, y) in enumerate(points):
            if (s["x_mm"] - TOL <= x <= s["x_mm"] + s["width_mm"] + TOL
                    and s["y_mm"] - TOL <= y <= s["y_mm"] + s["height_mm"] + TOL):
                fixed[i] |= ["x" in s["fix"], "y" in s["fix"]]
    loads = np.zeros((len(raw["load_cases"]), len(points), 2))
    for c, i, fx, fy in acting:
        loads[c, i] += [fx, fy]
    return Grid(np.array(points), fixed, loads)


def outline(a: FloatArray, b: FloatArray, width: float, over: float = 0.0) -> Any:
    """Rectangle around the line from a to b, longer by ``over`` at both ends."""
    along = (b - a) / np.hypot(*(b - a))
    side = np.array([-along[1], along[0]]) * width / 2
    a, b = a - over * along, b + over * along
    return shapely.Polygon([a - side, b - side, b + side, a + side])


def _cross(a: FloatArray, b: FloatArray) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def _distance(p: FloatArray, a: FloatArray, b: FloatArray) -> float:
    s = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return float(np.hypot(*(a + s * (b - a) - p)))


def weld_size(thickness: float) -> float:
    return max(3.0, 0.7 * thickness)


class Model:
    """The strip rules and the cost for one plate."""

    def __init__(self, setup: FabricationSetup, g: Grid, stock: Stock):
        self.setup, self.grid, self.stock = setup, g, stock
        self.strips = self._strips()
        self.members = sorted({(s.start, s.end) for s in self.strips})
        self.n_strips, self.n_joints = len(self.strips), len(g.points)
        self.minutes, self.joint_minutes, self.fixed_minutes, self.kg = self._work()
        self.excluded: list[list[int]] = []
        if self.strips:
            self._rows()

    # geometry
    def _strips(self) -> list[Strip]:
        g, opt, raw = self.grid, self.setup.catalogue["strips"], self.setup.raw
        w, h = raw["envelope"]["width_mm"], raw["envelope"]["height_mm"]
        envelope = shapely.box(0, 0, w, h)
        empty = catalogue.keep_out(raw.get("keep_out_regions", []))
        layers = [n for n in range(1, self.stock.max_layers + 1)
                  if n * self.stock.thickness <= self.setup.max_depth + TOL]
        out = []
        for i, j in itertools.combinations(range(len(g.points)), 2):
            a, b = g.points[i], g.points[j]
            if g.fixed[i].all() and g.fixed[j].all():
                continue
            for width in opt["widths_mm"]:
                piece = outline(a, b, width)
                whole = outline(a, b, width, width / 2)
                length = float(np.hypot(*(b - a)))
                if (length < width or shapely.area(shapely.intersection(whole, empty)) > TOL
                        or shapely.area(shapely.difference(piece, envelope)) > width ** 2 / 2):
                    continue
                if self.stock.sheet and (length + width > max(self.stock.sheet) + TOL
                                         or width > min(self.stock.sheet) + TOL):
                    continue
                out += [Strip(i, j, float(width), n) for n in layers]
        return out

    def length(self, s: Strip) -> float:
        """From joint to joint. The strip itself is half a width longer at both ends."""
        return float(np.hypot(*(self.grid.points[s.end] - self.grid.points[s.start])))

    def quantities(self, s: Strip) -> dict[str, tuple[int, float]]:
        """Pieces and quantity of each work step for one strip. Welds count in metres of the
        3 mm weld that takes the same time."""
        length, seams = self.length(s) + s.width, s.layers - 1
        edge = s.layers * 2 * (length + s.width) / 1000
        ends = 4 * s.width * s.layers / 1000 * (weld_size(self.stock.thickness) / 3) ** 2
        stitches = seams * catalogue.STITCHED * 2 * (length + s.width) / 1000
        return {"cut": (s.layers, edge), "deburr": (s.layers, edge),
                "tack": (2 + seams, 2.0 + seams), "weld": (2 + seams, ends + stitches)}

    def _work(self) -> tuple[FloatArray, float, float, FloatArray]:
        p, m = self.setup.processes, self.stock.material
        minutes = np.array([sum(p[k]["per_piece_min"] * n + p[k]["per_unit_min"] * q
                                for k, (n, q) in self.quantities(s).items() if k in p)
                            for s in self.strips])
        joint = p["tack"]["per_piece_min"] + p["tack"]["per_unit_min"]
        kg = np.array([(self.length(s) + s.width) * s.width * s.layers * self.stock.thickness * 1e-9
                       * m.density_kg_m3 * (1 + self.setup.weighting["offcut_fraction"])
                       for s in self.strips])
        return minutes, joint, sum(v["per_job_min"] for v in p.values()), kg

    def strengths(self, s: Strip) -> tuple[float, float]:
        """Largest tension and compression at limit load, kN."""
        m, t = self.stock.material, self.stock.thickness
        assert m.allowables is not None and m.weld_beta is not None
        safety = self.setup.requirements["factor_of_safety"]
        weld = (2 * s.width * s.layers * weld_size(t) * m.allowables.ultimate_MPa
                / (math.sqrt(3) * m.weld_beta * GAMMA_M2) / safety)
        tension = min(s.width * t * s.layers * search.strength(self.setup, m), weld)
        euler = (math.pi ** 2 * m.youngs_modulus_MPa * s.width * t ** 3 / 12 * s.layers
                 / self.length(s) ** 2 / safety)
        return tension / 1000, min(tension, euler) / 1000

    # rows
    def _rows(self) -> None:
        g, strips = self.grid, self.strips
        ns, nj, cases = self.n_strips, self.n_joints, len(g.loads) + 1
        self.nominal = NOMINAL * float(np.max(np.hypot(g.loads[..., 0], g.loads[..., 1])))
        balance = [(c, j, d) for c in range(cases) for j in range(nj) for d in (0, 1)
                   if not g.fixed[j, d]]
        nb = len(balance)
        self.n = ns + nj + cases * ns + 2 * nb
        strengths = np.array([self.strengths(s) for s in strips])
        force = ns + nj + ns * np.arange(cases)[:, None] + np.arange(ns)
        slack = ns + nj + cases * ns
        rows: list[tuple[list[int], list[float]]] = []
        low: list[float] = []
        high: list[float] = []

        def add(ix: list[int], v: list[float], lo: float, hi: float) -> None:
            rows.append((ix, v))
            low.append(lo)
            high.append(hi)

        for c in range(cases):
            for k in range(ns):
                add([int(force[c, k]), k], [1.0, -strengths[k, 0]], -np.inf, 0.0)
                add([int(force[c, k]), k], [-1.0, -strengths[k, 1]], -np.inf, 0.0)
        at: list[list[int]] = [[] for _ in range(nj)]
        for k, s in enumerate(strips):
            at[s.start].append(k)
            at[s.end].append(k)
        for r, (c, j, d) in enumerate(balance):
            ix, v = [], []
            for k in at[j]:
                s = strips[k]
                other = s.end if s.start == j else s.start
                ix.append(int(force[c, k]))
                v.append(float((g.points[other] - g.points[j])[d] / self.length(s)))
            ix += [slack + r, slack + nb + r]
            v += [1.0, -1.0]
            load = 0.0
            if c < len(g.loads):
                load = float(g.loads[c, j, d])
            else:
                ix.append(ns + j)
                v.append(self.nominal * (math.cos, math.sin)[d](GOLDEN * j))
            add(ix, v, -load, -load)
        group = {m: [k for k, s in enumerate(strips) if (s.start, s.end) == m]
                 for m in self.members}
        for m in self.members:
            for j in m:
                add([*group[m], ns + j], [1.0] * len(group[m]) + [-1.0], -np.inf, 0.0)
        for m, o in itertools.combinations(self.members, 2):
            if self._conflict(m, o):
                add(group[m] + group[o], [1.0] * (len(group[m]) + len(group[o])), -np.inf, 1.0)
        for m in self.members:
            for j in range(nj):
                if j in m:
                    continue
                gap = _distance(g.points[j], g.points[m[0]], g.points[m[1]])
                near = [k for k in group[m] if gap < strips[k].width / 2 - TOL]
                if near:
                    add([*near, ns + j], [1.0] * (len(near) + 1), -np.inf, 1.0)
        loaded = np.any(g.loads != 0, axis=(0, 2))
        free = 2 - g.fixed.sum(axis=1)
        groups = [[j] for j in range(nj) if free[j]]
        groups += [[i, j] for i, j in self.members if free[i] and free[j]]
        groups.append([j for j in range(nj) if free[j]])
        for joints in groups:
            touching = sorted({k for j in joints for k in at[j]})
            add(touching + [ns + j for j in joints],
                [-1.0] * len(touching) + [float(free[j]) for j in joints], -np.inf, 0.0)
        self.rows, self.low, self.high = rows, low, high
        self.lower, self.upper = np.zeros(self.n), np.ones(self.n)
        self.lower[ns:ns + nj][loaded] = 1.0
        for c in range(cases):
            self.lower[force[c]], self.upper[force[c]] = -strengths[:, 1], strengths[:, 0]
        self.upper[slack:] = 2 * float(np.abs(g.loads).sum()) + 2 * nj * self.nominal
        self.slack = slack

    def _conflict(self, m: tuple[int, int], o: tuple[int, int]) -> bool:
        p = self.grid.points
        shared = set(m) & set(o)
        if shared:
            j = shared.pop()
            a = p[m[0] if m[1] == j else m[1]] - p[j]
            b = p[o[0] if o[1] == j else o[1]] - p[j]
            return math.degrees(math.atan2(abs(_cross(a, b)), float(a @ b))) < MIN_ANGLE - TOL
        a, b, c, d = p[m[0]], p[m[1]], p[o[0]], p[o[1]]
        return (_cross(b - a, c - a) * _cross(b - a, d - a) < -TOL
                and _cross(d - c, a - c) * _cross(d - c, b - c) < -TOL)

    def exclude(self, chosen: list[int]) -> None:
        """Leave out exactly this selection of strips."""
        inside = set(chosen)
        self.excluded.append(sorted(chosen))
        self.rows.append((list(range(self.n_strips)),
                          [1.0 if k in inside else -1.0 for k in range(self.n_strips)]))
        self.low.append(-np.inf)
        self.high.append(len(inside) - 1.0)

    def matrix(self) -> sp.csr_matrix:
        sizes = [len(ix) for ix, _ in self.rows]
        return sp.csr_matrix((np.concatenate([v for _, v in self.rows]),
                              np.concatenate([ix for ix, _ in self.rows]).astype(np.int64),
                              np.concatenate([[0], np.cumsum(sizes)])),
                             shape=(len(self.rows), self.n))

    def costs(self, rate: float, price: float, cutoff: float) -> FloatArray:
        """Cost of every variable. The fixed job times are left out."""
        c = np.zeros(self.n)
        c[:self.n_strips] = rate * self.minutes + price * self.kg
        c[self.n_strips:self.n_strips + self.n_joints] = rate * self.joint_minutes
        c[self.slack:] = SLACK_COST * cutoff / self.nominal
        return c

    # whole part
    def depths(self, chosen: list[int], analyser: search.Analyser) -> tuple[
            FloatArray, FloatArray, FloatArray]:
        """Filled share, mean depth and bending stiffness of every element."""
        t, strips = self.stock.thickness, [self.strips[k] for k in chosen]
        envelope = shapely.box(0, 0, self.setup.raw["envelope"]["width_mm"],
                               self.setup.raw["envelope"]["height_mm"])
        p, share, total = self.grid.points, [], np.zeros(analyser.p.n_elements)
        for level in range(1, max(s.layers for s in strips) + 1):
            piece = shapely.union_all([outline(p[s.start], p[s.end], s.width, s.width / 2)
                                       for s in strips
                                       if s.layers >= level])
            share.append(analyser.fill(shapely.intersection(piece, envelope)))
            total += share[-1]
        return share[0], total * t, total * t ** 3

    def reject(self, chosen: list[int], analyser: search.Analyser) -> tuple[
            str | None, search.Analysis]:
        a = analyser.analyse(*self.depths(chosen, analyser))
        r = self.setup.requirements
        if a.problem:
            return a.problem, a
        if a.stress > search.strength(self.setup, self.stock.material):
            return "stress", a
        if r["max_deflection_mm"] is not None and a.deflection > r["max_deflection_mm"]:
            return "deflection", a
        factor = analyser.add_buckling(a)
        return ("buckling" if factor < r["factor_of_safety"] else None), a

    def work_steps(self, chosen: list[int]) -> list[dict[str, Any]]:
        strips = [self.strips[k] for k in chosen]
        joints = len({j for s in strips for j in (s.start, s.end)})
        out = []
        for key, p in self.setup.processes.items():
            parts = [self.quantities(s)[key] for s in strips]
            pieces, quantity = sum(n for n, _ in parts), sum(q for _, q in parts)
            if key == "tack":
                pieces, quantity = pieces + joints, quantity + joints
            out.append({"process": key, "name": NAMES.get(key, p["name"]), "pieces": pieces,
                        "quantity": float(quantity), "unit": UNITS.get(key, p["unit"]),
                        "minutes": float(p["per_job_min"] + p["per_piece_min"] * pieces
                                         + p["per_unit_min"] * quantity),
                        "origin": p["origin"]})
        return out

    def describe(self, chosen: list[int]) -> list[dict[str, Any]]:
        """The cutting list."""
        p = self.grid.points
        return [{"from_mm": p[s.start].tolist(), "to_mm": p[s.end].tolist(),
                 "length_mm": self.length(s) + s.width, "width_mm": s.width, "layers": s.layers}
                for s in (self.strips[k] for k in chosen)]


def safe_bound(matrix: sp.csr_matrix, low: FloatArray, high: FloatArray, lower: FloatArray,
               upper: FloatArray, cost: FloatArray, y: FloatArray) -> float:
    """Lower bound on cost @ x over low <= matrix @ x <= high, lower <= x <= upper, valid for
    any y: rounding or a poor y makes it weaker, never wrong."""
    side = np.where(y > 0, low, high)
    y = np.where(np.isfinite(side), y, 0.0)
    reduced = cost - matrix.T @ y
    return float(np.where(y != 0, y * np.where(np.isfinite(side), side, 0.0), 0.0).sum()
                 + np.minimum(reduced * lower, reduced * upper).sum())


@dataclass
class StripOutcome:
    best: list[int] | None = None
    cost: float = math.inf
    analysis: search.Analysis | None = None
    lower_bound: float = math.inf
    nodes: int = 0
    stopped: bool = False
    rejected: dict[str, int] = field(default_factory=dict)
    proof: dict[str, Any] = field(default_factory=dict)


def _highs() -> Any:
    create: Any = highspy.Highs
    h = create()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    return h


class _Lp:
    """Linear relaxation that keeps its last solution as a start for the next."""

    def __init__(self, model: Model, cost: FloatArray):
        self.h = _highs()
        a = model.matrix()
        lp = highspy.HighsLp()
        lp.num_col_, lp.num_row_ = model.n, a.shape[0]
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, model.lower, model.upper
        lp.row_lower_, lp.row_upper_ = np.array(model.low), np.array(model.high)
        lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = a.indptr, a.indices, a.data
        self.h.passModel(lp)
        self.count = model.n_strips + model.n_joints

    def add_row(self, row: tuple[list[int], list[float]], high: float) -> None:
        self.h.addRow(-highspy.kHighsInf, high, len(row[0]), np.array(row[0], dtype=np.int32),
                      np.array(row[1]))

    def solve(self, lower: FloatArray, upper: FloatArray) -> tuple[FloatArray, FloatArray]:
        n = self.count
        self.h.changeColsBounds(n, np.arange(n, dtype=np.int32), lower[:n], upper[:n])
        self.h.run()
        s = self.h.getSolution()
        return np.array(s.col_value), np.array(s.row_dual)


def propose(model: Model, cost: FloatArray, strain: float, usable: NDArray[np.bool_],
            nodes: int) -> list[int] | None:
    """A good part for loads multiplied by ``strain``. No proof, only a proposal: it searches
    the strips that the linear relaxation finds most useful."""
    a = model.matrix()
    low, high = np.array(model.low), np.array(model.high)
    limits = 2 * (len(model.grid.loads) + 1) * model.n_strips
    scale = sp.diags(np.where(np.arange(model.n) < model.n_strips, 1 / strain, 1.0))
    a = sp.vstack([a[:limits] @ scale, a[limits:]]).tocsr()
    h = _highs()
    h.setOptionValue("mip_rel_gap", 0.05)
    h.setOptionValue("mip_max_nodes", nodes)
    lp = highspy.HighsLp()
    lp.num_col_, lp.num_row_ = model.n, a.shape[0]
    upper = model.upper.copy()
    upper[model.slack:] = 0
    upper[:model.n_strips][~usable] = 0
    lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, model.lower, upper
    lp.row_lower_, lp.row_upper_ = low, high
    lp.a_matrix_.format_ = highspy.MatrixFormat.kRowwise
    lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = a.indptr, a.indices, a.data
    h.passModel(lp)
    h.run()
    solution = h.getSolution()
    if not solution.dual_valid:
        return None
    y = np.array(solution.row_dual)
    reduced = np.where(usable, (cost - a.T @ y)[:model.n_strips], np.inf)
    upper[np.argsort(reduced, kind="stable")[PROPOSED:]] = 0
    lp.col_upper_ = upper
    whole = highspy.HighsVarType.kInteger
    lp.integrality_ = [whole if j < model.n_strips + model.n_joints
                       else highspy.HighsVarType.kContinuous for j in range(model.n)]
    h.passModel(lp)
    h.run()
    if h.getInfo().primal_solution_status != 2:
        return None
    x = np.array(h.getSolution().col_value)[:model.n_strips]
    return [int(k) for k in np.flatnonzero(x > 0.5)]


def price(model: Model, cost: FloatArray, fixed: float, chosen: list[int]) -> float:
    joints = {j for k in chosen for j in (model.strips[k].start, model.strips[k].end)}
    return float(cost[chosen].sum() + cost[[model.n_strips + j for j in joints]].sum() + fixed)


def solve(model: Model, analyser: search.Analyser, rate: float, cutoff: float, gap: float,
          max_nodes: int, progress: Any = None) -> StripOutcome:
    """Cheapest part, and a proven lower bound on all of them. Parts at or above ``cutoff``,
    the cost of the best part known so far, are of no interest. A KeyboardInterrupt from
    ``progress`` ends the search; the bound reached by then is still proven."""
    out = StripOutcome()
    if not model.strips:
        out.proof = {"status": "no strips"}
        return out
    fixed = rate * model.fixed_minutes
    scale = cutoff if math.isfinite(cutoff) else 10 * float(
        (rate * model.minutes + model.stock.price * model.kg).max())
    cost = model.costs(rate, model.stock.price, scale)
    # No part costs more than this. A larger bound can only come from slack: nothing holds.
    dearest = fixed + float(cost[model.n_strips:model.n_strips + model.n_joints].sum()) + sum(
        max(cost[k] for k in range(model.n_strips)
            if (model.strips[k].start, model.strips[k].end) == m) for m in model.members)
    seen: dict[tuple[int, ...], bool] = {}

    rules = _Lp(model, cost)

    def balanced(chosen: list[int]) -> bool:
        """Can these strips carry the loads without the slack that only the relaxation has?"""
        lower, upper = model.lower.copy(), model.upper.copy()
        ends = [model.n_strips + j for k in chosen
                for j in (model.strips[k].start, model.strips[k].end)]
        upper[:model.n_strips + model.n_joints] = 0
        lower[[*chosen, *ends]] = upper[[*chosen, *ends]] = 1
        x, _ = rules.solve(lower, upper)
        return float(x[model.slack:].sum()) <= TOL * model.nominal

    def test(chosen: list[int]) -> bool:
        """Analyse a part once; remember it if it is the best, exclude it if it fails."""
        key = tuple(sorted(chosen))
        if key in seen:
            return seen[key]
        if not balanced(chosen):  # its bound already holds the cost of the slack
            seen[key] = False
            return False
        reason, a = model.reject(chosen, analyser)
        seen[key] = reason is None
        if reason is not None:
            out.rejected[reason] = out.rejected.get(reason, 0) + 1
            model.exclude(chosen)
            return False
        value = price(model, cost, fixed, chosen)
        if value < out.cost:
            out.best, out.cost, out.analysis = sorted(chosen), value, a
        return True

    columns = model.setup.catalogue["strips"]["columns"]
    wide = model.grid.points[:, 0] * (columns - 1) / float(model.setup.raw["envelope"]["width_mm"])
    known_point = np.any(model.grid.loads != 0, axis=(0, 2)) | model.grid.fixed.any(axis=1)
    coarse = known_point | (np.abs(wide / 2 - np.round(wide / 2)) < TOL)
    ends = np.array([[s.start, s.end] for s in model.strips])
    choices = [np.ones(model.n_strips, dtype=bool)]
    if columns >= 5 and columns % 2:
        choices.insert(0, coarse[ends].all(axis=1))
    for usable in choices:
        failed = 0.0
        for strain in STRAINS:
            chosen = propose(model, cost, strain, usable, 30)
            if chosen is not None and test(chosen):
                break
            failed = strain
        else:
            continue
        for _ in range(2 if failed else 0):  # the lightest that holds lies in between
            middle = (failed + strain) / 2
            chosen = propose(model, cost, middle, usable, 30)
            if chosen is not None and test(chosen):
                strain = middle
            else:
                failed = middle

    lp = _Lp(model, cost)
    known = len(model.rows)
    matrix, low, high = model.matrix(), np.array(model.low), np.array(model.high)
    count = model.n_strips + model.n_joints
    tree: dict[int, int] = {}  # node -> branching variable; children 2n + 1 (off), 2n + 2 (on)
    leaves: dict[int, tuple[float, FloatArray]] = {}
    fixings: dict[int, dict[int, int]] = {0: {}}

    def bound(node: int, before: FloatArray) -> tuple[float, FloatArray, FloatArray]:
        """Bound, relaxed solution and multipliers. The parent's multipliers stay valid, so
        they are kept if the new ones are no better."""
        lower, upper = model.lower.copy(), model.upper.copy()
        for j, v in fixings[node].items():
            lower[j] = max(lower[j], v)
            upper[j] = min(upper[j], v)
        if np.any(lower > upper):
            return math.inf, np.zeros(0), before
        before = np.concatenate([before, np.zeros(len(low) - before.size)])
        x, y = lp.solve(lower, upper)
        value, old = (safe_bound(matrix, low, high, lower, upper, cost, v) + fixed
                      for v in (y, before))
        return (value, x, y) if value >= old else (old, x, before)

    value, x, y = bound(0, np.zeros(0))
    leaves[0] = (value, y)
    points = {0: x}
    heap = [(value, 0)]
    while heap and out.nodes < max_nodes:
        value, node = heap[0]
        if progress:
            try:
                progress(out.nodes, value)
            except KeyboardInterrupt:
                out.stopped = True
                break
        if value >= min(out.cost, cutoff) / (1 + gap) or value > dearest:
            break
        heapq.heappop(heap)
        out.nodes += 1
        x = points.pop(node)[:count]
        part = np.abs(x - np.round(x))
        part[list(fixings[node])] = 0
        if part.max() <= 1e-6:
            chosen = [int(k) for k in np.flatnonzero(x[:model.n_strips] > 0.5)]
            if chosen:
                test(chosen)
            if len(model.rows) > known:
                for r in range(known, len(model.rows)):
                    lp.add_row(model.rows[r], model.high[r])
                known = len(model.rows)
                matrix, low, high = model.matrix(), np.array(model.low), np.array(model.high)
                value, x, y = bound(node, leaves[node][1])
                leaves[node], points[node] = (value, y), x
                heapq.heappush(heap, (value, node))
                continue
            open_ = [j for j in range(count) if j not in fixings[node]]
            if not open_:  # nothing left to decide; it stays a leaf with its bound
                continue
            pick = max(open_, key=lambda j: (x[j], -j))
        else:
            pick = int(np.argmax(part * (1 + cost[:count] / cost[:count].max())))
        tree[node] = pick
        _, before = leaves.pop(node)
        for v in (0, 1):
            child = 2 * node + 1 + v
            fixings[child] = {**fixings[node], pick: v}
            value_, x_, y_ = bound(child, before)
            leaves[child], points[child] = (value_, y_), x_
            if math.isfinite(value_):
                heapq.heappush(heap, (value_, child))
        del fixings[node]
    out.lower_bound = min([v for v, _ in leaves.values()], default=math.inf)
    out.proof = _proof(model, tree, leaves, scale, len(model.rows))
    out.proof["lower_bound_EUR"] = out.lower_bound
    if out.lower_bound > dearest:
        out.lower_bound = math.inf
    return out


def _proof(model: Model, tree: dict[int, int], leaves: dict[int, tuple[float, FloatArray]],
           scale: float, rows: int) -> dict[str, Any]:
    """The tree in preorder (branching variable, or -1 for a leaf) and one multiplier per row
    and leaf. A leaf solved before a part was excluded has zeros for the rows added later."""
    order: list[int] = []
    vectors: list[FloatArray] = []
    stack = [0]
    while stack:
        node = stack.pop()
        if node in tree:
            order.append(tree[node])
            stack += [2 * node + 2, 2 * node + 1]
        else:
            order.append(-1)
            y = leaves[node][1]
            vectors.append(np.concatenate([y, np.zeros(rows - y.size)]))
    data = np.array(vectors, dtype="<f8").tobytes()
    return {"status": "bounded", "stock": model.stock.id, "tree": order,
            "excluded": model.excluded, "slack_scale_EUR": scale, "rows": rows,
            "multipliers": base64.b64encode(zlib.compress(data, 9)).decode()}


def narrowed(raw: dict[str, Any], width: float) -> dict[str, Any]:
    """The setup with every edge load drawn together around its middle, onto the width of the
    narrowest strip. Its resultant stays the same."""
    cases = []
    for lc in raw["load_cases"]:
        loads = []
        for ld in lc["loads"]:
            if ld["type"] == "edge":
                mid = (ld["from_mm"] + ld["to_mm"]) / 2
                half = min(width, ld["to_mm"] - ld["from_mm"]) / 2
                ld = {**ld, "from_mm": mid - half, "to_mm": mid + half}
            loads.append(ld)
        cases.append({**lc, "loads": loads})
    return {**raw, "load_cases": cases}


def analyser(setup: FabricationSetup, stock: Stock, refine: int = 1) -> search.Analyser:
    """For the whole welded part, on the setup's mesh or one ``refine`` times finer."""
    raw = narrowed(setup.raw, min(setup.catalogue["strips"]["widths_mm"]))
    raw = {**raw, "element_size_mm": raw["element_size_mm"] / refine}
    return search.Analyser(setup, topology_setup.parse(plate_setup(raw), {}, stock.material))


def candidates(setup: FabricationSetup) -> tuple[Grid, list[Model], list[str]]:
    """The strip models of all stock, and why some stock has none."""
    notes = []
    if not {"tack", "weld"} <= set(setup.processes):
        return Grid(np.zeros((0, 2)), np.zeros((0, 2), dtype=bool), np.zeros((0, 0, 2))), [], [
            "Welded strips need the processes tack and weld."]
    g = grid(setup)
    models = []
    for s in setup.stock:
        if s.material.weld_beta is None:
            notes.append(f"{s.name}: no weld strength for {s.material.name} in the library.")
            continue
        models.append(Model(setup, g, s))
    return g, models, notes
