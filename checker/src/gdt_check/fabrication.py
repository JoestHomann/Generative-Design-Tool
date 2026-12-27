"""Independent re-verification of a fabrication certificate.

Shares no code with the engine. It lists the catalogue itself, recomputes material, work and
cost, re-analyses the part, and confirms that every part cheaper than the stated lower bound
fails a requirement. Buckling is not solved as an eigenvalue problem here: a plate buckles below
a load factor exactly when its stiffness at that factor has a negative pivot.

The geometry library shapely is the only component both programs use for this."""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import shapely
from numpy.typing import NDArray

from . import strips
from .verify import MIN_MARGIN, REL_TOL, STRETCH_GAP, TARGET_GAP, Report, _close, _Invalid, _Mesh

FArr = NDArray[np.float64]

VALUE_TOL = 1e-5  # agreement of stress, deflection and buckling factor
DEFAULTS: dict[str, dict[str, Any]] = {
    "requirements": {"factor_of_safety": 1.5, "fitting_factor": 1.15, "max_deflection_mm": None},
    "weighting": {"labour_EUR_per_h": 60.0, "offcut_fraction": 0.15, "count_cut_outs": False},
    "catalogue": {"stations": 2, "max_layers": 3, "kinds": ["one piece", "strips"]},
}
STRIP_DEFAULTS = {"columns": 5, "rows": 3, "widths_mm": None, "max_nodes": 200, "gap": 0.02}
CIRCLE_SEGMENTS = 64
STITCHED = 0.3
SMALLEST_FRACTION = 0.02
STRESS_FRACTION = 0.5
MAX_RESIDUAL = 1e-9


def check(cert: dict[str, Any], library: dict[str, Any] | None = None) -> Report:
    report = Report()
    try:
        _check(cert, report, library)
    except _Invalid as exc:
        report.add("schema", False, str(exc))
    except (KeyError, TypeError, ValueError, IndexError, StopIteration) as exc:
        report.add("schema", False, f"malformed certificate: {exc!r}")
    return report


def _check(cert: dict[str, Any], report: Report, library: dict[str, Any] | None) -> None:
    if cert.get("schema") != "gdt-certificate" or cert.get("schema_version") != 1:
        raise _Invalid("not a version-1 gdt certificate")
    proof = cert["proof"]
    if proof.get("status") != "certified":
        report.add("status", False, f"certificate makes no certified claim "
                                    f"(status: {proof.get('status')})")
        return
    raw = cert["setup"]
    if raw.get("mode") != "fabrication" or raw.get("schema_version") != 2:
        raise _Invalid("the setup is not a fabrication setup")
    if not (_check_inputs(cert, report) and _check_stock(cert, library, report)):
        return
    kinds = cert["catalogue"]["kinds"]
    parts = _Parts(cert) if "one piece" in kinds else None
    count = parts.count if parts else 0
    report.add("catalogue", count == cert["catalogue"]["parts"],
               f"{count} parts in one piece, certificate {cert['catalogue']['parts']}")
    pieces = _Judge(cert, parts) if parts and count else None
    welded = strips.Welded(cert) if "strips" in kinds else None

    part, cost, bound = cert["part"], float(proof["cost_EUR"]), float(proof["lower_bound_EUR"])
    report.add("part", _close(cost, float(part["cost_EUR"])), "cost as in the proof")
    judge = welded if part["kind"] == "strips" else pieces
    if judge is None:
        raise _Invalid("the part is of a kind the catalogue does not hold")
    judge.check_part(part, cert["work_steps"], cert["checks"], report)

    if pieces is not None and parts is not None:
        cheaper = np.argwhere(parts.allowed & (parts.cost < bound * (1 - MIN_MARGIN)))
        holding = next(((int(i), int(k)) for i, k in cheaper
                        if pieces.fails(int(i), int(k), 1 + REL_TOL) is None), None)
        report.add("cheaper parts", holding is None,
                   f"all {len(cheaper)} parts in one piece below {bound:.6g} EUR fail"
                   if holding is None else
                   f"a part for {parts.cost[holding]:.6g} EUR meets every requirement")
    if welded is not None:
        welded.check_bounds(proof.get("strips", []), bound, report)
    gap = (cost - bound) / bound
    t = proof["target"]
    report.add("gap", 0 < bound <= cost and abs(gap - proof["gap"]) <= 1e-9
               and abs(100 * gap - proof["gap_percent"]) <= 1e-7
               and t["met"] == (gap <= TARGET_GAP) and t["stretch_met"] == (gap <= STRETCH_GAP),
               f"recomputed {100 * gap:.4f} %, certificate {proof['gap_percent']:.4f} %")
    for other in cert.get("alternatives", []):
        judge = welded if other["kind"] == "strips" else pieces
        if judge is None:
            raise _Invalid("an alternative is of a kind the catalogue does not hold")
        judge.check_alternative(other, report)


def check_steps(report: Report, listed: list[dict[str, Any]],
                steps: dict[str, tuple[int, float, float]]) -> None:
    have = {s["process"]: s for s in listed}
    report.add("work steps", have.keys() == steps.keys() and len(have) == len(listed) and all(
        _close(have[p]["minutes"], m) and _close(have[p]["quantity"], q)
        and have[p]["pieces"] == n for p, (n, q, m) in steps.items()),
        f"{len(steps)} steps, {sum(s[2] for s in steps.values()):.4g} min recomputed")


def _check_inputs(cert: dict[str, Any], report: Report) -> bool:
    """The resolved values must be those of the setup, or the documented defaults."""
    raw: dict[str, Any] = cert["setup"]
    bad: list[str] = []
    for section, defaults in DEFAULTS.items():
        expected = {**defaults, **raw.get(section, {})}
        bad += [f"{section}.{k}" for k, v in expected.items() if cert[section].get(k) != v
                and k != "strips"
                and not (v is None and k in ("outline_step_mm", "min_web_mm"))]
    cat = cert["catalogue"]
    if raw.get("catalogue", {}).get("outline_step_mm") is None and not _close(
            cat["outline_step_mm"], raw["envelope"]["height_mm"] / 10):
        bad.append("catalogue.outline_step_mm")
    if raw.get("catalogue", {}).get("min_web_mm") is None and not _close(
            cat["min_web_mm"], 2 * max(s["thickness_mm"] for s in cert["stock"])):
        bad.append("catalogue.min_web_mm")
    h = raw["element_size_mm"]
    for k, v in {**STRIP_DEFAULTS, **raw.get("catalogue", {}).get("strips", {})}.items():
        if cat["strips"].get(k) != ([n * h for n in (2, 3, 4, 6)] if v is None else v):
            bad.append(f"catalogue.strips.{k}")
    if cat["strip_rules"] != strips.RULES:
        bad.append("rules for strips")
    if (cat["circle_segments"], cat["stitched_fraction"]) != (CIRCLE_SEGMENTS, STITCHED):
        bad.append("catalogue conventions")
    model = cert["model"]
    if (model["smallest_fraction"], model["stress_fraction"], model["element_size_mm"]) != (
            SMALLEST_FRACTION, STRESS_FRACTION, raw["element_size_mm"]):
        bad.append("model conventions")
    unchanged = []
    for key, change in raw.get("processes", {}).items():
        used = cert["processes"].get(key)
        if (used is not None) != change.get("available", True):
            bad.append(f"processes.{key}")
        elif used is not None:
            bad += [f"processes.{key}.{k}" for k, v in change.items()
                    if k != "available" and used[k] != v]
    for key, used in cert["processes"].items():
        if any(used[k] < 0 for k in ("per_job_min", "per_piece_min", "per_unit_min")):
            bad.append(f"processes.{key}")
        if key not in raw.get("processes", {}):
            unchanged.append(key)
    note = f"; default rates used for: {', '.join(unchanged)}" if unchanged else ""
    return report.add("inputs", not bad, f"differ from the setup: {', '.join(bad)}" if bad else
                      f"requirements, weighting and catalogue follow the setup{note}")


def _check_stock(cert: dict[str, Any], library: dict[str, Any] | None, report: Report) -> bool:
    wanted, stock = cert["setup"]["stock"], cert["stock"]
    bad: list[str] = []
    if [e if isinstance(e, str) else e["id"] for e in wanted] != [s["id"] for s in stock]:
        return report.add("stock", False, "the certificate used other stock than the setup lists")
    named = []
    for entry, used in zip(wanted, stock):
        if isinstance(entry, str):
            named.append(entry)
            spec: dict[str, Any] = {"id": used["material"]["id"]}
        else:
            spec = entry["material"]
            if (entry["thickness_mm"] != used["thickness_mm"]
                    or entry["price_EUR_per_kg"] != used["price_EUR_per_kg"]
                    or entry.get("sheet_mm") != used["sheet_mm"]
                    or used["max_layers"] != min(entry.get("max_layers", math.inf),
                                                 cert["catalogue"]["max_layers"])):
                bad.append(used["id"])
        m = used["material"]
        have = (m["youngs_modulus_MPa"], m["poissons_ratio"], m["density_kg_m3"],
                m["allowables"]["yield_MPa"], m["allowables"]["ultimate_MPa"],
                m["weld_beta"] or 0.0)
        want = _expected_material(spec, library)
        if want is not None and not all(_close(float(a), float(b)) for a, b in zip(have, want)):
            bad.append(m["id"])
    note = f"; values of {', '.join(named)} as stated in the certificate" if named else ""
    if library is None:
        note += "; library materials not verified (no material library given)"
    return report.add("stock", not bad, f"values differ: {', '.join(bad)}" if bad else
                      f"{len(stock)} entries{note}")


def _expected_material(spec: dict[str, Any],
                       library: dict[str, Any] | None) -> tuple[float, ...] | None:
    if "custom" in spec:
        c = spec["custom"]
        return (1000 * c["youngs_modulus_GPa"], c["poissons_ratio"], c["density_kg_m3"],
                c["yield_MPa"], c["ultimate_MPa"], 0.0)
    if library is None:
        return None
    m = next((m for m in library["materials"] if m["id"] == spec["id"]), None)
    if m is None:
        raise _Invalid(f"{spec['id']!r} is not in the material library")
    elastic = (1000 * m["youngs_modulus"]["value"], m["poissons_ratio"]["value"],
               m["density"]["value"])
    weld = m["fillet_weld"]["beta_w"] if m.get("fillet_weld") else 0.0
    if m.get("strength_minimum"):
        s = m["strength_minimum"]
        return (*elastic, s["ReH_MPa"], s["Rm_MPa"], weld)
    if m.get("design_allowables"):
        fits = [a for a in m["design_allowables"]
                if all(str(a.get(k)) == str(v) for k, v in spec["allowable"].items())
                ] if spec.get("allowable") else [
                    m["design_allowables"][m.get("default_allowable", 0)]]
        return (*elastic, fits[0]["Fty_min_MPa"], fits[0]["Ftu_min_MPa"], weld)
    typical = m["strength_typical"]
    return (*elastic, min(t["Rp02_MPa"] for t in typical), min(t["Rm_MPa"] for t in typical),
            weld)


def regions(regions: list[dict[str, Any]]) -> Any:
    out = []
    for r in regions:
        if r["shape"] == "rect":
            x0, y0 = r["x_mm"], r["y_mm"]
            x1, y1 = x0 + r["width_mm"], y0 + r["height_mm"]
            out.append(shapely.Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)]))
        else:  # polygon around the circle, touching it at the middle of each side
            s = 2 * math.pi / CIRCLE_SEGMENTS
            big = r["r_mm"] / math.cos(s / 2)
            out.append(shapely.Polygon([(r["cx_mm"] + big * math.cos(n * s),
                                         r["cy_mm"] + big * math.sin(n * s))
                                        for n in range(CIRCLE_SEGMENTS)]))
    return shapely.unary_union(out)


class _Parts:
    """Every part of the catalogue with its material, work and cost."""

    def __init__(self, cert: dict[str, Any]):
        raw, cat = cert["setup"], cert["catalogue"]
        w, h = float(raw["envelope"]["width_mm"]), float(raw["envelope"]["height_mm"])
        step, stations = float(cat["outline_step_mm"]), int(cat["stations"])
        n = round(h / step)
        pairs = [(a * step, b * step) for a in range(n + 1) for b in range(a + 1, n + 1)]
        xs = [w * s / (stations - 1) for s in range(stations)]
        hole = regions(raw.get("keep_out_regions", []))
        solid = [shapely.difference(regions([r]), hole) for r in raw.get("preserved_regions", [])]
        loads = [self._where(ld, w, h) for lc in raw["load_cases"] for ld in lc["loads"]]
        self.pieces: list[Any] = []
        heights = []
        for combo in itertools.product(pairs, repeat=stations):
            lower = [(x, c[0]) for x, c in zip(xs, combo)]
            upper = [(x, c[1]) for x, c in zip(xs, combo)]
            piece = shapely.Polygon(lower + upper[::-1])
            if not hole.is_empty:
                piece = piece.difference(hole)
            if (piece.geom_type != "Polygon" or piece.is_empty
                    or any((ld.distance(piece) if ld.geom_type == "Point"
                            else ld.difference(piece).length) > 1e-6 for ld in loads)
                    or any(s.difference(piece).area > 1e-6 * s.area for s in solid)):
                continue
            self.pieces.append(piece)
            heights.append([c[0] for c in combo] + [c[1] for c in combo])
        self.heights: FArr = np.array(heights).reshape(len(heights), 2 * stations)
        if not heights:
            self.count = 0
            return
        self.processes = cert["processes"]
        self.stock = {s["id"]: s for s in cert["stock"]}
        layered = "tack" in self.processes and "weld" in self.processes
        depth = float(raw["envelope"]["max_depth_mm"])
        self.options = [(s["id"], c) for s in cert["stock"] for c in range(1, s["max_layers"] + 1)
                        if c * s["thickness_mm"] <= depth + 1e-6 and (c == 1 or layered)]
        self.edge = np.array([p.exterior.length + sum(r.length for r in p.interiors)
                              for p in self.pieces])
        self.outer = np.array([p.exterior.length for p in self.pieces])
        weighting = cert["weighting"]
        area = np.array([shapely.Polygon(p.exterior).area if weighting["count_cut_outs"]
                         else p.area for p in self.pieces])
        shape = (len(self.pieces), len(self.options))
        self.time, self.mass, self.cost = np.zeros(shape), np.zeros(shape), np.zeros(shape)
        self.allowed = np.ones(shape, dtype=bool)
        tall = self.heights[:, stations:].max(axis=1) - self.heights[:, :stations].min(axis=1)
        for k, (sid, c) in enumerate(self.options):
            s = self.stock[sid]
            self.mass[:, k] = (area * c * s["thickness_mm"] / 1e9 * s["material"]["density_kg_m3"]
                               * (1 + weighting["offcut_fraction"]))
            self.time[:, k] = sum(m for _, _, m in self._work(self.edge, self.outer, c).values())
            self.cost[:, k] = (self.time[:, k] * weighting["labour_EUR_per_h"] / 60
                               + self.mass[:, k] * s["price_EUR_per_kg"])
            if s["sheet_mm"]:
                a, b = sorted(s["sheet_mm"])
                self.allowed[:, k] = ((np.minimum(tall, w) <= a + 1e-6)
                                      & (np.maximum(tall, w) <= b + 1e-6))
        self.count = int(self.allowed.sum())

    @staticmethod
    def _where(ld: dict[str, Any], w: float, h: float) -> Any:
        if ld["type"] == "point":
            return shapely.Point(ld["x_mm"], ld["y_mm"])
        a, b = ld["from_mm"], ld["to_mm"]
        fixed = {"left": 0.0, "right": w, "bottom": 0.0, "top": h}[ld["edge"]]
        upright = ld["edge"] in ("left", "right")
        return shapely.LineString([(fixed, a), (fixed, b)] if upright
                                  else [(a, fixed), (b, fixed)])

    def _work(self, edge: Any, outer: Any, layers: int) -> dict[str, tuple[int, Any, Any]]:
        amounts = {"cut": (layers, layers * edge / 1000), "deburr": (layers, layers * edge / 1000),
                   "tack": (layers - 1, 0 * edge + layers - 1),
                   "weld": (layers - 1, (layers - 1) * STITCHED * outer / 1000)}
        out = {}
        for key, (pieces, q) in amounts.items():
            if key in self.processes and pieces > 0:
                p = self.processes[key]
                out[key] = (pieces, q, p["per_job_min"] + p["per_piece_min"] * pieces
                            + p["per_unit_min"] * q)
        return out

    def steps(self, i: int, k: int) -> dict[str, tuple[int, float, float]]:
        return self._work(self.edge[i], self.outer[i], self.options[k][1])

    def find(self, part: dict[str, Any]) -> tuple[int, int]:
        same = np.all(np.abs(self.heights - np.array(part["heights_mm"])) <= 1e-6, axis=1)
        option = (part["stock"], part["layers"])
        if not same.any() or option not in self.options:
            raise _Invalid("the part is not in the catalogue")
        i, k = int(np.flatnonzero(same)[0]), self.options.index(option)
        if not self.allowed[i, k]:
            raise _Invalid("the part does not fit on the sheet")
        return i, k


def _membrane_matrices(e: float, nu: float, h: float) -> tuple[FArr, FArr]:
    """Stiffness of the square bilinear plane-stress element of thickness 1, and the matrix
    that gives the stress at its centre."""
    d = e / (1 - nu * nu) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    sx, sy = np.array([-1, 1, 1, -1]), np.array([-1, -1, 1, 1])

    def strain(xi: float, eta: float) -> FArr:
        dx, dy = sx * (1 + sy * eta) / (2 * h), sy * (1 + sx * xi) / (2 * h)
        b = np.zeros((3, 8))
        b[0, ::2], b[1, 1::2], b[2, ::2], b[2, 1::2] = dx, dy, dy, dx
        return b

    g = 1 / math.sqrt(3)
    k = np.zeros((8, 8))
    for xi, eta in itertools.product((-g, g), repeat=2):
        k += strain(xi, eta).T @ d @ strain(xi, eta) * h * h / 4
    return k, d @ strain(0, 0)


def _plate_matrices(e: float, nu: float, h: float) -> tuple[FArr, FArr]:
    """Bending stiffness of the 12-parameter rectangular Kirchhoff element of thickness 1 from
    its explicit shape functions, and its geometric stiffness for unit forces xx, yy, xy."""
    p = np.polynomial.polynomial
    sx, sy = (-1, 1, 1, -1), (-1, -1, 1, 1)
    functions = []  # coefficient arrays c[i, j] of xi^i eta^j
    for a, b in zip(sx, sy):
        corner = np.outer([1, a], [1, b])
        rest = np.zeros((3, 3))
        rest[0, 0], rest[1, 0], rest[0, 1], rest[2, 0], rest[0, 2] = 2, a, b, -1, -1
        bump = np.zeros((4, 4))
        for (i, j), value in np.ndenumerate(corner):
            bump[i:i + 3, j:j + 3] += value * rest[:min(3, 4 - i), :min(3, 4 - j)]
        along_x = p.polymul(p.polymul([1, a], [1, a]), [-1, a])
        along_y = p.polymul(p.polymul([1, b], [1, b]), [-1, b])
        tx, ty = np.zeros((4, 4)), np.zeros((4, 4))
        tx[:, :2] = np.outer(along_x, [1, b]) * a * h / 16
        ty[:2, :] = np.outer([1, a], along_y) * b * h / 16
        functions += [bump / 8, tx, ty]
    c = np.stack(functions, axis=2)
    s = 2 / h
    second = [p.polyder(c, 2, axis=0) * s * s, p.polyder(c, 2, axis=1) * s * s,
              2 * p.polyder(p.polyder(c, axis=0), axis=1) * s * s]
    first = [p.polyder(c, axis=0) * s, p.polyder(c, axis=1) * s]
    d = e / (12 * (1 - nu * nu)) * np.array([[1, nu, 0], [nu, 1, 0], [0, 0, (1 - nu) / 2]])
    points, weights = np.polynomial.legendre.leggauss(5)
    k, g = np.zeros((12, 12)), np.zeros((3, 12, 12))
    for (x, wx), (y, wy) in itertools.product(zip(points, weights), repeat=2):
        w = wx * wy * h * h / 4
        curvature = np.stack([p.polyval2d(x, y, f) for f in second])
        gx, gy = (p.polyval2d(x, y, f) for f in first)
        k += w * curvature.T @ d @ curvature
        g += w * np.stack([np.outer(gx, gx), np.outer(gy, gy),
                           np.outer(gx, gy) + np.outer(gy, gx)])
    return k, g


class Plate:
    """Analysis of a flat part whose depth may differ from element to element."""

    def __init__(self, cert: dict[str, Any], load_cases: list[dict[str, Any]]):
        raw = cert["setup"]
        env, h = raw["envelope"], float(raw["element_size_mm"])
        self.mesh = _Mesh({
            "envelope": {**env, "thickness_mm": 1.0},
            "mesh": {"nx": round(env["width_mm"] / h), "ny": round(env["height_mm"] / h)},
            "preserved_regions": raw.get("preserved_regions", []),
            "keep_out_regions": raw.get("keep_out_regions", []), "supports": raw["supports"],
            "load_cases": [{"weight": 1.0, **lc} for lc in load_cases]})
        self.need = cert["requirements"]
        n = self.mesh.nx + 1
        node = np.arange(self.mesh.n_nodes)
        self.xy = np.stack([(node % n) * h, (node // n) * h], axis=1)
        self.sideways = np.zeros((self.mesh.n_nodes, 3), dtype=bool)
        for s in raw["lateral_supports"] if "lateral_supports" in raw else raw["supports"]:
            low = np.array([s["x_mm"], s["y_mm"]])
            high = low + [s["width_mm"], s["height_mm"]]
            on = np.all((self.xy >= low - 1e-6 * h) & (self.xy <= high + 1e-6 * h), axis=1)
            self.sideways[on, 0] = True
            if s.get("hold") == "clamped" or s.get("fix") == "xy":
                self.sideways[on] = True
        self.corner = self.mesh.corners()
        self.cells = np.array([shapely.box(*self.xy[c[0]], *self.xy[c[2]])
                               for c in self.corner], dtype=object)
        self.matrices: dict[str, tuple[FArr, FArr, FArr, FArr]] = {}

    def fill(self, piece: Any) -> FArr:
        share = shapely.area(shapely.intersection(piece, self.cells)) / self.mesh.h ** 2
        out: FArr = np.minimum(np.where(share < SMALLEST_FRACTION, 0, share), 1)
        return out

    def _elements(self, m: dict[str, Any]) -> tuple[FArr, FArr, FArr, FArr]:
        if m["id"] not in self.matrices:
            e, nu = float(m["youngs_modulus_MPa"]), float(m["poissons_ratio"])
            self.matrices[m["id"]] = (*_membrane_matrices(e, nu, self.mesh.h),
                                      *_plate_matrices(e, nu, self.mesh.h))
        return self.matrices[m["id"]]

    def solve(self, fraction: FArr, depth: FArr, m: dict[str, Any]) -> Any:
        """(membrane forces, largest stress, deflection) at limit load, or the reason why the
        loads cannot be carried."""
        mesh = self.mesh
        ke, centre, _, _ = self._elements(m)
        used = np.flatnonzero(fraction)
        dofs = np.stack([2 * self.corner, 2 * self.corner + 1], axis=2).reshape(-1, 8)
        present = np.zeros(2 * mesh.n_nodes, dtype=bool)
        present[dofs[used]] = True
        if any(np.any(f[~present]) for f in mesh.forces):
            return "load beside the material"
        held = np.flatnonzero(present & mesh.fixed)
        x, y = self.xy[held // 2].T
        motion = np.stack([held % 2 == 0, held % 2 == 1, np.where(held % 2 == 0, -y, x)], axis=1)
        if np.linalg.matrix_rank(motion.astype(float)) < 3:
            return "not held by the supports"
        k, free = _assemble(dofs[used], depth[used, None, None] * ke, mesh.fixed)
        solve = spla.splu(k).solve
        worst = deflection = 0.0
        forces = []
        factor = np.where(mesh.preserved, self.need["fitting_factor"], 1.0)
        for f in mesh.forces:
            u = np.zeros(2 * mesh.n_nodes)
            u[free] = solve(f[free])
            if np.linalg.norm(k @ u[free] - f[free]) > MAX_RESIDUAL * np.linalg.norm(f[free]):
                return "no reliable solution"
            s = u[dofs] @ centre.T
            forces.append(s * depth[:, None])
            sx, sy, txy = s.T
            mises = np.sqrt(sx ** 2 + sy ** 2 - sx * sy + 3 * txy ** 2) * factor
            worst = max(worst, float(mises[fraction >= STRESS_FRACTION].max()))
            at = np.flatnonzero(f.reshape(-1, 2).any(axis=1))
            deflection = max(deflection, float(np.linalg.norm(u.reshape(-1, 2)[at], axis=1).max()))
        return forces, worst, deflection

    def exceeds(self, stress: float, deflection: float, m: dict[str, Any],
                strictness: float) -> str | None:
        a = m["allowables"]
        if stress * strictness > min(a["yield_MPa"],
                                     a["ultimate_MPa"] / self.need["factor_of_safety"]):
            return "stress"
        limit = self.need["max_deflection_mm"]
        if limit is not None and deflection * strictness > limit:
            return "deflection"
        return None

    def buckles(self, bending: FArr, forces: list[FArr], m: dict[str, Any],
                factor: float) -> bool:
        """Does the plate buckle sideways at or below ``factor`` times the given forces?
        ``bending`` is relative to a full plate of thickness 1."""
        _, _, bend, geometric = self._elements(m)
        used = np.flatnonzero(bending)
        dofs = (3 * self.corner[used][:, :, None] + np.arange(3)).reshape(-1, 12)
        present = np.zeros(self.sideways.size, dtype=bool)
        present[dofs] = True
        held = np.flatnonzero(present & self.sideways.ravel())
        x, y = self.xy[held // 3].T
        kind = held % 3
        motion = np.stack([kind == 0, np.where(kind == 0, x, kind == 1),
                           np.where(kind == 0, y, kind == 2)], axis=1).astype(float)
        if held.size == 0 or np.linalg.matrix_rank(motion) < 3:
            return True
        for n in forces:
            element = (bending[used, None, None] * bend
                       + factor * np.tensordot(n[used], geometric, axes=1))
            matrix, _ = _assemble(dofs, element, self.sideways.ravel())
            if _negative_pivot(matrix):
                return True
        return False

    def buckling_factor_is(self, bending: FArr, forces: list[FArr], m: dict[str, Any],
                           factor: float) -> bool:
        if not math.isfinite(factor):
            return not self.buckles(bending, forces, m, 1e6)
        return (not self.buckles(bending, forces, m, factor * (1 - VALUE_TOL))
                and self.buckles(bending, forces, m, factor * (1 + VALUE_TOL)))


def check_values(report: Report, stated: dict[str, Any], stress: float, deflection: float,
                 factor_ok: bool) -> None:
    report.add("stated values", abs(stress / stated["stress_MPa"] - 1) <= VALUE_TOL
               and abs(deflection / stated["deflection_mm"] - 1) <= VALUE_TOL and factor_ok,
               f"stress {stress:.6g} MPa, deflection {deflection:.6g} mm, buckling factor "
               f"{float(stated['buckling_factor']):.6g}")


class _Judge:
    """Decides whether a one-piece part meets the requirements. A strictness below 1 forgives
    and above 1 tightens the limits by that factor, so rounding cannot turn a pass in one
    program into a failure in the other."""

    def __init__(self, cert: dict[str, Any], parts: _Parts):
        self.plate = Plate(cert, cert["setup"]["load_cases"])
        self.parts, self.web = parts, float(cert["catalogue"]["min_web_mm"])
        self.safety = float(cert["requirements"]["factor_of_safety"])
        self.results: dict[tuple[int, str], Any] = {}

    def _analyse(self, i: int, m: dict[str, Any]) -> Any:
        """(fraction, membrane forces, stress, deflection) for thickness 1, or a reason."""
        key = (i, m["id"])
        if key not in self.results:
            piece = self.parts.pieces[i]
            core = piece.buffer(-self.web / 2 * (1 - 1e-6))
            if core.is_empty or core.geom_type != "Polygon":
                self.results[key] = "too narrow"
            else:
                fraction = self.plate.fill(piece)
                result = self.plate.solve(fraction, fraction, m)
                self.results[key] = result if isinstance(result, str) else (fraction, *result)
        return self.results[key]

    def _sizes(self, k: int) -> tuple[dict[str, Any], float, float]:
        name, layers = self.parts.options[k]
        stock = self.parts.stock[name]
        t = float(stock["thickness_mm"])
        return stock["material"], layers * t, layers * t ** 3

    def fails(self, i: int, k: int, strictness: float) -> str | None:
        m, depth, bending = self._sizes(k)
        result = self._analyse(i, m)
        if isinstance(result, str):
            return result
        fraction, forces, stress, deflection = result
        reason = self.plate.exceeds(stress / depth, deflection / depth, m, strictness)
        if reason is None and self.plate.buckles(fraction * bending, forces, m,
                                                 self.safety * strictness):
            reason = "buckling"
        return reason

    def _costs_match(self, part: dict[str, Any], i: int, k: int) -> bool:
        p = self.parts
        return (_close(part["minutes"], p.time[i, k]) and _close(part["cost_EUR"], p.cost[i, k])
                and _close(part["material_kg"], p.mass[i, k]))

    def check_part(self, part: dict[str, Any], steps: list[dict[str, Any]],
                   stated: dict[str, Any], report: Report) -> None:
        i, k = self.parts.find(part)
        piece = self.parts.pieces[i]
        ring = shapely.Polygon(part["outer_mm"], part["cut_outs_mm"])
        same = float(shapely.area(shapely.symmetric_difference(ring, piece)))
        m, depth, bending = self._sizes(k)
        report.add("outline", same <= 1e-6 * piece.area and _close(part["depth_mm"], depth),
                   f"{part['layers']} x {part['stock']}, outline and cut-outs as in the catalogue")
        check_steps(report, steps, self.parts.steps(i, k))
        report.add("material and cost", self._costs_match(part, i, k),
                   f"{self.parts.mass[i, k]:.6g} kg, {self.parts.cost[i, k]:.6g} EUR recomputed")
        problem = self.fails(i, k, 1 - REL_TOL)
        if report.add("part holds", problem is None, "strength, deflection and buckling met"
                      if problem is None else f"fails: {problem}"):
            fraction, forces, stress, deflection = self._analyse(i, m)
            check_values(report, stated, stress / depth, deflection / depth,
                         self.plate.buckling_factor_is(fraction * bending, forces, m,
                                                       float(stated["buckling_factor"])))

    def check_alternative(self, part: dict[str, Any], report: Report) -> None:
        i, k = self.parts.find(part)
        why = self.fails(i, k, 1 - REL_TOL)
        report.add(f"alternative: {part['label']}", why is None and self._costs_match(part, i, k),
                   "holds, material and work recomputed; not checked that it is the best"
                   if why is None else f"fails: {why}")


def _assemble(dofs: NDArray[np.int64], element: FArr,
              fixed: NDArray[np.bool_]) -> tuple[Any, NDArray[np.int64]]:
    free = np.setdiff1d(dofs, np.flatnonzero(fixed))
    place = np.full(fixed.size, -1)
    place[free] = np.arange(free.size)
    n = dofs.shape[1]
    rows = np.repeat(place[dofs], n, axis=1).ravel()
    cols = np.tile(place[dofs], (1, n)).ravel()
    keep = (rows >= 0) & (cols >= 0)
    return sp.csc_matrix((element.ravel()[keep], (rows[keep], cols[keep])),
                         shape=(free.size, free.size)), free


def _negative_pivot(matrix: Any) -> bool:
    """A symmetric matrix is positive definite exactly if elimination without row exchanges
    gives only positive pivots."""
    try:
        lu = spla.splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                       options={"SymmetricMode": True})
    except RuntimeError:  # exactly singular
        return True
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return True
    return bool(np.any(lu.U.diagonal() <= 0))
