"""Independent check of the shape-independent proof in a certificate.

Shares no code with the engine and solves no equations: the certificate supplies explicit
fields, and this module evaluates them pointwise.

Upper bound. The Airy function phi is bicubic Hermite on each element with nodal values phi,
phi_x, phi_y, phi_xy, hence C1, hence its stresses sxx = phi_yy, syy = phi_xx, sxy = -phi_xy
are in equilibrium inside the envelope. Checked: the stress vanishes in every empty element,
matches the load on every loaded edge, is zero on free edges and has no component along
directions a roller leaves free. By the principle of minimum complementary energy the exact
compliance is at most the energy of this stress.

Lower bound. For a displacement u that is zero on the supports, level t >= 0 and Poisson's
ratio p, every shape with area at most V has

    compliance * E t >= 2 work(u) - t V - integral of max(w - t, 0) + 2 (p - nu) B,

B being the integral of det(stress), the same for every equilibrated stress field if the only
supports are one straight roller holding x and one holding y (otherwise p = nu is required).
Here B is obtained by integrating det(stress) of the Airy field over the whole envelope.
"""

from __future__ import annotations

import base64
import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

FArr = NDArray[np.float64]
BArr = NDArray[np.bool_]

STRESS_TOL = 1e-6   # admissible violation relative to the largest stress
CLAIM_TOL = 1e-6    # agreement of claimed and recomputed numbers
MIN_MARGIN = 1e-7
POINTS = 5          # samples per direction for the convex integrand

Edge = tuple[tuple[int, int], tuple[int, int]]


class ProofError(Exception):
    pass


def _decode(data: str, size: int) -> FArr:
    x = np.frombuffer(zlib.decompress(base64.b64decode(data)), dtype="<f8").astype(np.float64)
    if x.size != size or not np.all(np.isfinite(x)):
        raise ProofError("a field has the wrong length or invalid values")
    return x


def _cubic(t: FArr) -> list[FArr]:
    """Coefficients of the cubic with end values and end slopes; returns value, first and
    second derivative at t as arrays (len(t), 4) for (value0, slope0, value1, slope1)."""
    # Solve for monomial coefficients instead of quoting the Hermite functions.
    m = np.linalg.inv(np.array([[1.0, 0, 0, 0], [0, 1, 0, 0], [1, 1, 1, 1], [0, 1, 2, 3]]))
    powers = [np.stack([np.ones_like(t), t, t**2, t**3], axis=1),
              np.stack([np.zeros_like(t), np.ones_like(t), 2 * t, 3 * t**2], axis=1),
              np.stack([np.zeros_like(t), np.zeros_like(t), 2 * np.ones_like(t), 6 * t], axis=1)]
    return [p @ m for p in powers]


class _Field:
    """Second derivatives of the Airy function, element by element."""

    def __init__(self, dofs: FArr, nx: int, ny: int):
        d = dofs.reshape(ny + 1, nx + 1, 4)
        # c[ey, ex, a, b]: a indexes (value0, slope0, value1, slope1) in x, b the same in y
        self.c = np.empty((ny, nx, 4, 4))
        for i in (0, 1):
            for j in (0, 1):
                corner = d[j:ny + j, i:nx + i]
                self.c[:, :, 2 * i, 2 * j] = corner[:, :, 0]
                self.c[:, :, 2 * i + 1, 2 * j] = corner[:, :, 1]
                self.c[:, :, 2 * i, 2 * j + 1] = corner[:, :, 2]
                self.c[:, :, 2 * i + 1, 2 * j + 1] = corner[:, :, 3]
        # Remove the affine part (no stress) so that large holes cause no cancellation.
        base = self.c[:, :, 0, 0].copy()
        gx, gy = self.c[:, :, 1, 0].copy(), self.c[:, :, 0, 1].copy()
        for i in (0, 1):
            for j in (0, 1):
                self.c[:, :, 2 * i, 2 * j] -= base + i * gx + j * gy
                self.c[:, :, 2 * i + 1, 2 * j] -= gx
                self.c[:, :, 2 * i, 2 * j + 1] -= gy

    def stress(self, x: FArr, y: FArr) -> tuple[FArr, FArr, FArr]:
        """(sxx, syy, sxy), each (ny, nx, len(x), len(y))."""
        hx, hy = _cubic(x), _cubic(y)
        return (np.einsum("jiab,pa,qb->jipq", self.c, hx[0], hy[2]),
                np.einsum("jiab,pa,qb->jipq", self.c, hx[2], hy[0]),
                -np.einsum("jiab,pa,qb->jipq", self.c, hx[1], hy[1]))


def _supports(setup: dict[str, Any], nx: int, ny: int, h: float) -> dict[Edge, str]:
    """Supported element edges on the envelope's boundary with the directions they hold."""
    held: dict[Edge, str] = {}
    border: list[Edge] = ([((i, j), (i + 1, j)) for j in (0, ny) for i in range(nx)]
                          + [((i, j), (i, j + 1)) for i in (0, nx) for j in range(ny)])
    for s in setup["supports"]:
        eps = 1e-6 * h
        x0, x1 = s["x_mm"] - eps, s["x_mm"] + s["width_mm"] + eps
        y0, y1 = s["y_mm"] - eps, s["y_mm"] + s["height_mm"] + eps
        hit = False
        for edge in border:
            if all(x0 <= p[0] * h <= x1 and y0 <= p[1] * h <= y1 for p in edge):
                held[edge] = "".join(sorted(set(held.get(edge, "") + s["fix"])))
                hit = True
        inner = [(i, j) for i in range(max(1, int(x0 / h)), min(nx, int(x1 / h) + 1))
                 for j in range(max(1, int(y0 / h)), min(ny, int(y1 / h) + 1))
                 if x0 <= i * h <= x1 and y0 <= j * h <= y1]
        if not hit or inner:
            raise ProofError("a support is a point or lies inside the envelope")
    return held


def _loads(case: dict[str, Any], nx: int, ny: int, h: float) -> dict[Edge, tuple[FArr, bool, bool]]:
    """Per loaded edge: force per element width, and whether the edge is the first or last of
    its loaded length (where the tangential part ramps to zero)."""
    total: dict[Edge, FArr] = {}
    for ld in case["loads"]:
        if ld["type"] != "edge":
            raise ProofError("point loads are not covered")
        a, b = ld["from_mm"] / h, ld["to_mm"] / h
        if max(abs(a - round(a)), abs(b - round(b))) > 1e-6:
            raise ProofError("an edge load does not start and end on element borders")
        along_x = ld["edge"] in ("bottom", "top")
        a_, b_ = max(round(a), 0), min(round(b), nx if along_x else ny)
        for s in range(a_, b_):
            fixed = {"bottom": 0, "left": 0, "top": ny, "right": nx}[ld["edge"]]
            edge: Edge = (((s, fixed), (s + 1, fixed)) if along_x
                          else ((fixed, s), (fixed, s + 1)))
            total[edge] = total.get(edge, np.zeros(2)) + np.array([ld["fx_N"], ld["fy_N"]]
                                                                  ) / (b_ - a_)
    out = {}
    for edge, q in total.items():
        axis = 0 if edge[0][1] == edge[1][1] else 1
        step = (1, 0) if axis == 0 else (0, 1)
        shear = q[axis]

        def continues(sign: int, edge: Edge = edge, step: tuple[int, int] = step,
                      axis: int = axis, shear: float = shear) -> bool:
            (ax, ay), (bx, by) = edge
            dx, dy = sign * step[0], sign * step[1]
            value = total.get(((ax + dx, ay + dy), (bx + dx, by + dy)), np.zeros(2))[axis]
            return bool(abs(value - shear) <= 1e-9 * abs(shear))
        out[edge] = (q, not continues(-1), not continues(1))
    return out


def _load_at(entry: tuple[FArr, bool, bool], axis: int, t: FArr) -> FArr:
    """Force density (len(t), 2) on a loaded edge."""
    q, first, last = entry
    slope = _cubic(t)[1]
    out = np.tile(q, (t.size, 1))
    out[:, axis] = slope @ np.array([0.0, 0.0 if first else q[axis], q[axis],
                                     0.0 if last else q[axis]])
    return out


def _check_equilibrium(field: _Field, solid: BArr, held: dict[Edge, str],
                       loads: dict[Edge, tuple[FArr, bool, bool]], nx: int, ny: int) -> float:
    """Largest violation of stress-free voids and of the prescribed tractions, relative to
    the largest stress in the part."""
    t = np.array([0.0, 0.21, 0.5, 0.83, 1.0])
    inside = np.stack(field.stress(t, t))
    largest = float(np.abs(inside).max())
    worst = float(np.abs(inside[:, ~solid]).max(initial=0.0))
    ends = np.array([0.0, 1.0])
    vertical, horizontal = field.stress(ends, t), field.stress(t, ends)
    for j in range(ny):
        for i, side in ((0, 0), (nx - 1, 1)):
            n = 2 * side - 1
            traction = n * np.stack([vertical[0][j, i, side], vertical[2][j, i, side]], axis=1)
            edge: Edge = ((side * nx, j), (side * nx, j + 1))
            worst = max(worst, _violation(traction, edge, 1, held, loads, t))
    for i in range(nx):
        for j, side in ((0, 0), (ny - 1, 1)):
            n = 2 * side - 1
            traction = n * np.stack([horizontal[2][j, i, :, side], horizontal[1][j, i, :, side]],
                                    axis=1)
            edge = ((i, side * ny), (i + 1, side * ny))
            worst = max(worst, _violation(traction, edge, 0, held, loads, t))
    return worst / largest if largest > 0 else 0.0


def _violation(traction: FArr, edge: Edge, axis: int, held: dict[Edge, str],
               loads: dict[Edge, tuple[FArr, bool, bool]], t: FArr) -> float:
    fix = held.get(edge, "")
    if fix and edge in loads:
        raise ProofError("an edge load overlaps a support")
    wanted = _load_at(loads[edge], axis, t) if edge in loads else np.zeros((t.size, 2))
    free = [k for k, c in enumerate("xy") if c not in fix]
    return float(np.abs(traction[:, free] - wanted[:, free]).max(initial=0.0))


def _determinate(held: dict[Edge, str]) -> bool:
    """Exactly one straight, unbroken roller holding x and one holding y."""
    if sorted(set(held.values())) != ["x", "y"]:
        return False
    for direction in "xy":
        edges = sorted(e for e, f in held.items() if f == direction)
        steps = {(b[0] - a[0], b[1] - a[1]) for a, b in edges}
        if len(steps) != 1 or any(edges[k][1] != edges[k + 1][0] for k in range(len(edges) - 1)):
            return False
    return True


def _density(u: FArr, nx: int, ny: int, p: float, grid: FArr) -> FArr:
    """Twice the strain energy density for E t = 1, shape (ny, nx, points, points)."""
    d = u.reshape(ny + 1, nx + 1, 2)
    a, b, c, e = d[:-1, :-1], d[:-1, 1:], d[1:, :-1], d[1:, 1:]
    y = grid[None, None, None, :, None]
    x = grid[None, None, :, None, None]
    dx = (b - a)[:, :, None, None] * (1 - y) + (e - c)[:, :, None, None] * y
    dy = (c - a)[:, :, None, None] * (1 - x) + (e - b)[:, :, None, None] * x
    exx, eyy, gxy = np.broadcast_arrays(dx[..., 0], dy[..., 1], dx[..., 1] + dy[..., 0])
    # plane stress split into dilatation and deviator
    out: FArr = (exx + eyy) ** 2 / (2 * (1 - p)) + ((exx - eyy) ** 2 + gxy**2) / (2 * (1 + p))
    return out


def recompute(cert: dict[str, Any], solid: BArr, preserved: BArr, keep_out: BArr, nx: int,
              ny: int, h: float) -> dict[str, Any]:
    """Everything the shape-independent proof claims, recomputed from its fields."""
    proof, setup, material = cert["shape_bounds"], cert["setup"], cert["material"]
    nu = float(material["poissons_ratio"])
    scale = float(material["youngs_modulus_MPa"]) * float(setup["envelope"]["thickness_mm"])
    shape = (ny, nx)
    solid, preserved, keep_out = (m.reshape(shape) for m in (solid, preserved, keep_out))
    if len(proof["load_cases"]) != len(setup["load_cases"]):
        raise ProofError("load cases of the proof and the setup differ")
    held = _supports(setup, nx, ny, h)
    determinate = _determinate(held)
    gauss, gw = np.polynomial.legendre.leggauss(5)
    gauss, gw = (gauss + 1) / 2, gw / 2
    area = np.outer(gw, gw)
    grid = np.linspace(0.0, 1.0, POINTS)
    tw = np.full(POINTS, 1.0 / (POINTS - 1))
    tw[[0, -1]] /= 2
    trapezoid = np.outer(tw, tw)

    upper = work = shift = 0.0
    density = np.zeros((*shape, POINTS, POINTS))
    violation = support_motion = 0.0
    for claim, case in zip(proof["load_cases"], setup["load_cases"]):
        weight, p = float(case["weight"]), float(claim["proof_poissons_ratio"])
        if not -1 < p < 1:
            raise ProofError("Poisson's ratio of the proof is outside (-1, 1)")
        loads = _loads(case, nx, ny, h)
        field = _Field(_decode(claim["airy"], 4 * (nx + 1) * (ny + 1)), nx, ny)
        violation = max(violation, _check_equilibrium(field, solid, held, loads, nx, ny))
        sxx, syy, sxy = field.stress(gauss, gauss)
        energy = sxx**2 + syy**2 - 2 * nu * sxx * syy + 2 * (1 + nu) * sxy**2
        upper += weight * float(np.sum(energy[solid] * area))
        if p != nu:
            if not determinate:
                raise ProofError("a changed Poisson's ratio needs statically determinate rollers")
            shift += weight * 2 * (p - nu) * float(np.sum((sxx * syy - sxy**2) * area))
        u = _decode(claim["displacement"], 2 * (nx + 1) * (ny + 1))
        d = u.reshape(ny + 1, nx + 1, 2)
        for (a, b), fix in held.items():
            for k, c in enumerate("xy"):
                if c in fix:
                    support_motion = max(support_motion, abs(d[a[1], a[0], k]),
                                         abs(d[b[1], b[0], k]))
        for (a, b), entry in loads.items():
            axis = 0 if a[1] == b[1] else 1
            moved = np.outer(1 - gauss, d[a[1], a[0]]) + np.outer(gauss, d[b[1], b[0]])
            work += weight * float(np.sum(gw * np.sum(_load_at(entry, axis, gauss) * moved,
                                                      axis=1)))
        density += weight * _density(u, nx, ny, p, grid)

    level = float(proof["level"])
    if level < 0:
        raise ProofError("negative volume multiplier")
    room = float(setup["material_budget"]) * nx * ny - float(preserved.sum())
    free = ~preserved & ~keep_out
    relaxed = (level * room + float(np.sum(np.maximum(density[free] - level, 0.0) * trapezoid))
               + float(np.sum(density[preserved] * trapezoid)))
    return {"upper": upper / scale, "lower": (2 * work - relaxed + shift) / scale,
            "violation": violation, "support_motion": support_motion,
            "determinate": determinate}
