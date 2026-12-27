"""Independent check of parts welded from strips, and of the proof that none is much cheaper.

The proof is a tree of yes/no choices with one multiplier per constraint and leaf. This module
writes down the strips, costs and constraints itself, walks the tree, and computes the lower
bound of every leaf with plain arithmetic. No optimizer is involved: poor multipliers give a
weak bound, never a wrong one. Parts that the proof leaves out must fail the analysis here.

Order of the variables: strips, joints, strip forces (by load case, then strip), and two slacks
per force balance. Order of the constraints: see ``Rules``."""

from __future__ import annotations

import base64
import itertools
import math
import zlib
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.sparse as sp
import shapely
from numpy.typing import NDArray

from .verify import MIN_MARGIN, REL_TOL, Report, _close, _Invalid

if TYPE_CHECKING:
    from .fabrication import Plate

FArr = NDArray[np.float64]

RULES = {"min_angle_deg": 15.0, "nominal_side_force": 0.01, "gamma_M2": 1.25}
TURN = math.pi * (3 - math.sqrt(5))
STITCHED = 0.3
EPS = 1e-6


def _body(a: FArr, b: FArr, width: float, over: float) -> Any:
    d = (b - a) / math.dist(a, b)
    n = np.array([-d[1], d[0]]) * width / 2
    a, b = a - over * d, b + over * d
    return shapely.Polygon([a + n, b + n, b - n, a - n])


class Welded:
    def __init__(self, cert: dict[str, Any]):
        from .fabrication import Plate, regions

        self.cert, raw = cert, cert["setup"]
        self.w, self.h = float(raw["envelope"]["width_mm"]), float(raw["envelope"]["height_mm"])
        self.opt = cert["catalogue"]["strips"]
        self.empty = regions(raw.get("keep_out_regions", []))
        self.available = {"tack", "weld"} <= set(cert["processes"])
        self.stock = {s["id"]: s for s in cert["stock"]}
        self._points(raw)
        self.rules: dict[str, Rules] = {}
        if self.available:
            self.rules = {s["id"]: Rules(self, s) for s in cert["stock"]
                          if s["material"]["weld_beta"]}
        narrow = min(self.opt["widths_mm"])
        cases = [{**lc, "loads": [self._narrow(ld, narrow) for ld in lc["loads"]]}
                 for lc in raw["load_cases"]]
        self.plate: Plate = Plate(cert, cases)

    @staticmethod
    def _narrow(ld: dict[str, Any], width: float) -> dict[str, Any]:
        if ld["type"] == "point":
            return ld
        a, b = ld["from_mm"], ld["to_mm"]
        if b - a <= width:
            return ld
        return {**ld, "from_mm": (a + b - width) / 2, "to_mm": (a + b + width) / 2}

    def _points(self, raw: dict[str, Any]) -> None:
        points: list[tuple[float, float]] = []

        def index(x: float, y: float) -> int:
            for i, p in enumerate(points):
                if max(abs(p[0] - x), abs(p[1] - y)) <= EPS:
                    return i
            points.append((x, y))
            return len(points) - 1

        forces = []
        for c, lc in enumerate(raw["load_cases"]):
            for ld in lc["loads"]:
                if ld["type"] == "point":
                    at = (float(ld["x_mm"]), float(ld["y_mm"]))
                else:
                    s = (ld["from_mm"] + ld["to_mm"]) / 2
                    at = {"left": (0.0, s), "right": (self.w, s), "bottom": (s, 0.0),
                          "top": (s, self.h)}[ld["edge"]]
                forces.append((c, index(*at), ld["fx_N"], ld["fy_N"]))
        edge = min(max(self.opt["widths_mm"]) / 2, self.h / 2)
        columns, rows = self.opt["columns"], self.opt["rows"]
        for r, c in itertools.product(range(rows), range(columns)):
            index(self.w * c / (columns - 1), edge + (self.h - 2 * edge) * r / max(rows - 1, 1))

        def on(s: dict[str, Any], p: tuple[float, float]) -> bool:
            return bool(-EPS <= p[0] - s["x_mm"] <= s["width_mm"] + EPS
                        and -EPS <= p[1] - s["y_mm"] <= s["height_mm"] + EPS)

        for s in raw["supports"]:
            if not any(on(s, p) for p in points):
                index(s["x_mm"] + s["width_mm"] / 2, s["y_mm"] + s["height_mm"] / 2)
        self.points: FArr = np.array(points)
        self.fixed = np.array([[any(on(s, p) and d in s["fix"] for s in raw["supports"])
                                for d in "xy"] for p in points])
        self.loads = np.zeros((len(raw["load_cases"]), len(points), 2))
        for c, i, fx, fy in forces:
            self.loads[c, i] += np.array([fx, fy]) / 1000

    # the part
    def _find(self, part: dict[str, Any]) -> tuple[Rules, list[int]]:
        rules = self.rules.get(part["stock"])
        if rules is None:
            raise _Invalid("no welded parts exist for this stock")
        chosen = []
        for s in part["strips"]:
            match = [k for k, (i, j, w, n) in enumerate(rules.strips)
                     if np.allclose(self.points[i], s["from_mm"], rtol=0, atol=EPS)
                     and np.allclose(self.points[j], s["to_mm"], rtol=0, atol=EPS)
                     and (w, n) == (s["width_mm"], s["layers"])
                     and _close(rules.length(k) + w, s["length_mm"])]
            if len(match) != 1:
                raise _Invalid("a strip is not in the catalogue")
            chosen += match
        if not chosen or len(set(chosen)) != len(chosen):
            raise _Invalid("the part lists no strips, or one twice")
        return rules, sorted(chosen)

    def _depth(self, rules: Rules, chosen: list[int]) -> tuple[FArr, FArr, FArr]:
        t = float(rules.stock["thickness_mm"])
        frame = shapely.box(0, 0, self.w, self.h)
        shares = []
        for level in range(1, max(rules.strips[k][3] for k in chosen) + 1):
            bodies = [_body(self.points[i], self.points[j], w, w / 2)
                      for i, j, w, n in (rules.strips[k] for k in chosen) if n >= level]
            shares.append(self.plate.fill(shapely.unary_union(bodies).intersection(frame)))
        total: FArr = np.sum(shares, axis=0)
        return shares[0], total * t, total * t ** 3

    def _fails(self, rules: Rules, chosen: list[int], strictness: float) -> tuple[str | None, Any]:
        """The analysis of the whole part; the rules for strips are checked elsewhere."""
        fraction, depth, bending = self._depth(rules, chosen)
        m = rules.stock["material"]
        result = self.plate.solve(fraction, depth, m)
        if isinstance(result, str):
            return result, None
        forces, stress, deflection = result
        reason = self.plate.exceeds(stress, deflection, m, strictness)
        if reason is None and self.plate.buckles(
                bending, forces, m, self.cert["requirements"]["factor_of_safety"] * strictness):
            reason = "buckling"
        return reason, (bending, forces, stress, deflection)

    def _costs_match(self, part: dict[str, Any], rules: Rules, chosen: list[int]) -> bool:
        minutes = sum(s[2] for s in rules.steps(chosen).values())
        kg = float(rules.kg[chosen].sum())
        cost = (minutes * self.cert["weighting"]["labour_EUR_per_h"] / 60
                + kg * rules.stock["price_EUR_per_kg"])
        return (_close(part["minutes"], minutes) and _close(part["material_kg"], kg)
                and _close(part["cost_EUR"], cost))

    def check_part(self, part: dict[str, Any], steps: list[dict[str, Any]],
                   stated: dict[str, Any], report: Report) -> None:
        from .fabrication import check_steps, check_values

        rules, chosen = self._find(part)
        report.add("strips", _close(part["weld_mm"], rules.weld),
                   f"{len(chosen)} strips of the catalogue, {rules.weld:g} mm welds")
        check_steps(report, steps, rules.steps(chosen))
        report.add("material and cost", self._costs_match(part, rules, chosen),
                   f"{float(rules.kg[chosen].sum()):.6g} kg recomputed")
        why = rules.broken(chosen)
        report.add("rules for strips", why is None, why or "balance, strength, stability and "
                                                           "clearance of the strips met")
        reason, values = self._fails(rules, chosen, 1 - REL_TOL)
        if report.add("part holds", reason is None, "strength, deflection and buckling met"
                      if reason is None else f"fails: {reason}"):
            bending, forces, stress, deflection = values
            check_values(report, stated, stress, deflection, self.plate.buckling_factor_is(
                bending, forces, rules.stock["material"], float(stated["buckling_factor"])))

    def check_alternative(self, part: dict[str, Any], report: Report) -> None:
        rules, chosen = self._find(part)
        why = rules.broken(chosen) or self._fails(rules, chosen, 1 - REL_TOL)[0]
        report.add(f"alternative: {part['label']}",
                   why is None and self._costs_match(part, rules, chosen),
                   "holds, material and work recomputed; not checked that it is the best"
                   if why is None else f"fails: {why}")

    # the proof
    def check_bounds(self, proofs: list[dict[str, Any]], bound: float, report: Report) -> None:
        given = {p["stock"]: p for p in proofs}
        for name, rules in self.rules.items():
            if not rules.strips:
                continue
            if name not in given:
                report.add(f"welded parts of {name}", False, "the certificate has no proof")
                continue
            proof = given[name]
            for chosen in proof["excluded"]:
                if (not chosen or min(chosen) < 0 or max(chosen) >= len(rules.strips)
                        or len(set(chosen)) != len(chosen)):
                    raise _Invalid("the proof excludes strips that do not exist")
                if self._fails(rules, chosen, 1 + REL_TOL)[0] is None:
                    report.add(f"welded parts of {name}", False,
                               "the proof leaves out a part that holds")
                    return
            best, leaves = rules.lower_bound(proof)
            report.add(f"welded parts of {name}", best >= bound * (1 - MIN_MARGIN),
                       f"none below {best:.6g} EUR (needed {bound:.6g}), {leaves} cases, "
                       f"{len(proof['excluded'])} failing parts left out")


class Rules:
    """Strips, costs and constraints for one plate. The constraints, in order:

    1. per load case and strip: tension within strength, compression within strength;
    2. per load case, joint and free direction: forces balance (the last case is a small
       sideways force at every used joint);
    3. per pair of points and end: a strip uses its joints, and at most one strip lies there;
    4. per two pairs of points that cross or are too close in angle: only one of them;
    5. per pair of points and other joint within half a strip width: only one of them;
    6. per joint, per pair of joints and for all joints: enough strips for a stable frame;
    7. the excluded parts."""

    def __init__(self, welded: Welded, stock: dict[str, Any]):
        self.o, self.stock, cert = welded, stock, welded.cert
        self.processes, self.need = cert["processes"], cert["requirements"]
        self.t = float(stock["thickness_mm"])
        self.weld = max(3.0, 0.7 * self.t)
        frame = shapely.box(0, 0, welded.w, welded.h)
        depth = float(cert["setup"]["envelope"]["max_depth_mm"])
        layers = [n for n in range(1, stock["max_layers"] + 1) if n * self.t <= depth + EPS]
        p = welded.points
        self.strips: list[tuple[int, int, float, int]] = []
        for i, j in itertools.combinations(range(len(p)), 2):
            if welded.fixed[[i, j]].all():
                continue
            for w in welded.opt["widths_mm"]:
                length = math.dist(p[i], p[j])
                if (length < w or _body(p[i], p[j], w, w / 2).intersection(welded.empty).area > EPS
                        or _body(p[i], p[j], w, 0).difference(frame).area > w * w / 2):
                    continue
                if stock["sheet_mm"] and (length + w > max(stock["sheet_mm"]) + EPS
                                          or w > min(stock["sheet_mm"]) + EPS):
                    continue
                self.strips += [(i, j, float(w), n) for n in layers]
        self.lengths = np.array([math.dist(p[i], p[j]) for i, j, _, _ in self.strips])
        m, weighting = stock["material"], cert["weighting"]
        self.kg = np.array([(self.lengths[k] + w) * w * n * self.t / 1e9 * m["density_kg_m3"]
                            * (1 + weighting["offcut_fraction"])
                            for k, (_, _, w, n) in enumerate(self.strips)])
        self.rate = weighting["labour_EUR_per_h"] / 60
        if self.strips:
            self._limits()
            self._constraints()

    def length(self, k: int) -> float:
        return float(self.lengths[k])

    def _amounts(self, k: int) -> dict[str, tuple[int, float]]:
        _, _, w, n = self.strips[k]
        whole = self.lengths[k] + w
        edge = 2 * n * (whole + w) / 1000
        weld = (4 * n * w * (self.weld / 3) ** 2 + (n - 1) * STITCHED * 2 * (whole + w)) / 1000
        return {"cut": (n, edge), "deburr": (n, edge), "tack": (n + 1, n + 1.0),
                "weld": (n + 1, weld)}

    def steps(self, chosen: list[int]) -> dict[str, tuple[int, float, float]]:
        joints = len({j for k in chosen for j in self.strips[k][:2]})
        out = {}
        for key, p in self.processes.items():
            pieces = sum(self._amounts(k)[key][0] for k in chosen)
            quantity = sum(self._amounts(k)[key][1] for k in chosen)
            if key == "tack":
                pieces, quantity = pieces + joints, quantity + joints
            out[key] = (pieces, float(quantity), float(p["per_job_min"] + p["per_piece_min"] * pieces
                                                       + p["per_unit_min"] * quantity))
        return out

    def _limits(self) -> None:
        a, m = self.stock["material"]["allowables"], self.stock["material"]
        safety = self.need["factor_of_safety"]
        stress = min(a["yield_MPa"], a["ultimate_MPa"] / safety)
        shear = a["ultimate_MPa"] / math.sqrt(3) / (m["weld_beta"] * RULES["gamma_M2"])
        w = np.array([s[2] for s in self.strips])
        n = np.array([s[3] for s in self.strips])
        strip = w * n * self.t * stress
        weld = 2 * w * n * self.weld * shear / safety
        euler = math.pi ** 2 * m["youngs_modulus_MPa"] * n * w * self.t ** 3 / 12 / (
            self.lengths ** 2 * safety)
        self.pull = np.minimum(strip, weld) / 1000
        self.push = np.minimum(self.pull, euler / 1000)

    def _constraints(self) -> None:
        o, p = self.o, self.o.points
        ns, nj = len(self.strips), len(p)
        cases = len(o.loads) + 1
        side = RULES["nominal_side_force"] * float(np.linalg.norm(o.loads, axis=2).max())
        balance = [(c, j, d) for c in range(cases) for j in range(nj) for d in range(2)
                   if not o.fixed[j, d]]
        self.n = ns + nj + cases * ns + 2 * len(balance)
        rows: list[dict[int, float]] = []
        low: list[float] = []
        high: list[float] = []

        def add(row: dict[int, float], lo: float, hi: float) -> None:
            rows.append(row)
            low.append(lo)
            high.append(hi)

        for c, k in itertools.product(range(cases), range(ns)):
            q = ns + nj + c * ns + k
            add({q: 1.0, k: -self.pull[k]}, -math.inf, 0.0)
            add({q: -1.0, k: -self.push[k]}, -math.inf, 0.0)
        at: list[list[int]] = [[k for k, s in enumerate(self.strips) if j in s[:2]]
                               for j in range(nj)]
        first = ns + nj + cases * ns
        for r, (c, j, d) in enumerate(balance):
            row = {first + r: 1.0, first + len(balance) + r: -1.0}
            for k in at[j]:
                i0, i1 = self.strips[k][:2]
                far = i1 if i0 == j else i0
                row[ns + nj + c * ns + k] = float(p[far][d] - p[j][d]) / self.lengths[k]
            load = float(o.loads[c, j, d]) if c < cases - 1 else 0.0
            if c == cases - 1:
                row[ns + j] = side * (math.cos(TURN * j) if d == 0 else math.sin(TURN * j))
            add(row, -load, -load)
        lines = sorted({s[:2] for s in self.strips})
        on = {ends: [k for k, s in enumerate(self.strips) if s[:2] == ends] for ends in lines}
        for ends in lines:
            for j in ends:
                add({**{k: 1.0 for k in on[ends]}, ns + j: -1.0}, -math.inf, 0.0)
        for one, two in itertools.combinations(lines, 2):
            if self._clash(one, two):
                add({k: 1.0 for k in on[one] + on[two]}, -math.inf, 1.0)
        for ends in lines:
            line = shapely.LineString(p[list(ends)])
            for j in range(nj):
                gap = line.distance(shapely.Point(p[j]))
                near = [k for k in on[ends] if j not in ends
                        and gap < self.strips[k][2] / 2 - EPS]
                if near:
                    add({**{k: 1.0 for k in near}, ns + j: 1.0}, -math.inf, 1.0)
        free = (~o.fixed).sum(axis=1)
        loose = [j for j in range(nj) if free[j]]
        groups = ([(j,) for j in loose] + [e for e in lines if free[e[0]] and free[e[1]]]
                  + [tuple(loose)])
        for group in groups:
            row = {k: -1.0 for j in group for k in at[j]}
            add({**row, **{ns + j: float(free[j]) for j in group}}, -math.inf, 0.0)
        self.rows, self.low, self.high = rows, low, high

        cost = np.zeros(self.n)
        rate, processes = self.rate, self.processes
        for k in range(ns):
            work = sum(q["per_piece_min"] * self._amounts(k)[key][0]
                       + q["per_unit_min"] * self._amounts(k)[key][1]
                       for key, q in processes.items())
            cost[k] = rate * work + self.stock["price_EUR_per_kg"] * self.kg[k]
        tack = processes["tack"]
        cost[ns:ns + nj] = rate * (tack["per_piece_min"] + tack["per_unit_min"])
        self.cost = cost
        self.job = rate * sum(q["per_job_min"] for q in processes.values())
        self.least, self.most = np.zeros(self.n), np.ones(self.n)
        self.least[ns:ns + nj] = np.any(o.loads != 0, axis=(0, 2))
        self.least[ns + nj:first] = np.tile(-self.push, cases)
        self.most[ns + nj:first] = np.tile(self.pull, cases)
        self.most[first:] = 2 * float(np.abs(o.loads).sum()) + 2 * nj * side
        self.first_slack, self.side = first, side

    def _clash(self, one: tuple[int, int], two: tuple[int, int]) -> bool:
        p = self.o.points
        common = [j for j in one if j in two]
        if common:
            u, v = (p[sum(e) - common[0]] - p[common[0]] for e in (one, two))
            angle = math.atan2(abs(float(u[0] * v[1] - u[1] * v[0])), float(u @ v))
            return math.degrees(angle) < RULES["min_angle_deg"] - EPS

        def turn(a: FArr, b: FArr, c: FArr) -> float:
            return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

        a, b, c, d = p[one[0]], p[one[1]], p[two[0]], p[two[1]]
        return turn(a, b, c) * turn(a, b, d) < -EPS and turn(c, d, a) * turn(c, d, b) < -EPS

    def _matrix(self, rows: list[dict[int, float]]) -> Any:
        i = np.repeat(np.arange(len(rows)), [len(r) for r in rows])
        j = np.fromiter((k for r in rows for k in r), dtype=np.int64)
        v = np.fromiter((x for r in rows for x in r.values()), dtype=np.float64)
        return sp.csr_matrix((v, (i, j)), shape=(len(rows), self.n))

    def broken(self, chosen: list[int]) -> str | None:
        """The rule a part breaks, or None. A linear program finds
        strip forces that balance the loads, if there are any."""
        from scipy.optimize import linprog

        ns, nj = len(self.strips), len(self.o.points)
        x = np.zeros(ns + nj)
        x[chosen] = 1
        x[[ns + j for k in chosen for j in self.strips[k][:2]]] = 1
        if np.any(x[ns:] < self.least[ns:ns + nj]):
            return "no strip reaches a load"
        matrix = self._matrix(self.rows)
        fixed, moving = matrix[:, :ns + nj] @ x, matrix[:, ns + nj:self.first_slack].tocsr()
        still = np.diff(moving.indptr) == 0
        low, high = np.array(self.low), np.array(self.high)
        if np.any(fixed[still] > high[still] + EPS):
            return "strips cross, lie too close or do not form a stable frame"
        cases = len(self.o.loads) + 1
        use = np.array([ns * c + k for c in range(cases) for k in chosen])
        same = ~still & (low == high)
        loose = 1 + REL_TOL
        bounds = [(-self.push[k] * loose, self.pull[k] * loose) for _ in range(cases)
                  for k in chosen]
        balance = moving[same][:, use].toarray()
        result = linprog(np.zeros(use.size), A_eq=balance, b_eq=(low - fixed)[same],
                         bounds=bounds, method="highs")
        return None if result.status == 0 else "the strips cannot carry the loads"

    def lower_bound(self, proof: dict[str, Any]) -> tuple[float, int]:
        """Smallest cost any part can have according to the tree, and the number of leaves."""
        ns, nj = len(self.strips), len(self.o.points)
        rows, high = list(self.rows), list(self.high)
        low = self.low + [-math.inf] * len(proof["excluded"])
        for chosen in proof["excluded"]:
            inside = set(chosen)
            rows.append({k: 1.0 if k in inside else -1.0 for k in range(ns)})
            high.append(len(inside) - 1.0)
        tree = proof["tree"]
        leaves = tree.count(-1)
        size = 8 * leaves * len(rows)
        data = zlib.decompressobj().decompress(base64.b64decode(proof["multipliers"]), size + 1)
        if len(data) != size:
            raise _Invalid("the proof has the wrong number of multipliers")
        multipliers = np.frombuffer(data, dtype="<f8").reshape(leaves, len(rows))
        if not np.all(np.isfinite(multipliers)):
            raise _Invalid("the proof has invalid multipliers")
        matrix, lo, hi = self._matrix(rows).T.tocsr(), np.array(low), np.array(high)
        # Slack is not part of any real part, so any cost >= 0 for it gives a valid bound.
        cost = self.cost.copy()
        scale = float(proof["slack_scale_EUR"])
        if not (math.isfinite(scale) and scale >= 0):
            raise _Invalid("the proof has an invalid slack cost")
        cost[self.first_slack:] = 50 * scale / self.side

        best, leaf, place = math.inf, 0, 0
        stack: list[dict[int, int]] = [{}]
        while stack:
            if place >= len(tree):
                raise _Invalid("the tree of the proof is incomplete")
            choice, fixed = tree[place], stack.pop()
            place += 1
            if choice != -1:
                if not isinstance(choice, int) or not 0 <= choice < ns + nj or choice in fixed:
                    raise _Invalid("the tree of the proof branches on an invalid choice")
                stack += [{**fixed, choice: 1}, {**fixed, choice: 0}]
                continue
            y = multipliers[leaf]
            leaf += 1
            least, most = self.least.copy(), self.most.copy()
            for k, v in fixed.items():
                least[k], most[k] = max(least[k], v), min(most[k], v)
            if np.any(least > most):
                continue
            limit = np.where(y > 0, lo, hi)
            y = np.where(np.isfinite(limit), y, 0.0)
            rest = cost - matrix @ y
            value = (float(np.sum(y[y != 0] * limit[y != 0]))
                     + float(np.sum(np.where(rest > 0, rest * least, rest * most))))
            best = min(best, value + self.job)
        if place != len(tree):
            raise _Invalid("the tree of the proof has loose ends")
        return best, leaves
