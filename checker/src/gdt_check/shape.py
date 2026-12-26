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
BLOCK = 100_000      # elements handled at once
POINTS = 5          # samples per direction for the convex integrand

Edge = tuple[tuple[int, int], tuple[int, int]]


class ProofError(Exception):
    pass


def decode(data: str, size: int) -> FArr:
    """Numbers stored with all first bytes together, then all second bytes and so on."""
    planes = np.frombuffer(zlib.decompress(base64.b64decode(data)), dtype=np.uint8)
    x = np.frombuffer(planes.reshape(8, -1).T.tobytes(), dtype="<f8").astype(np.float64)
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
                       loads: dict[Edge, tuple[FArr, bool, bool]], nx: int, ny: int,
                       start: int) -> tuple[float, float]:
    """For some rows of elements from row ``start``: the largest violation of stress-free voids
    and of the prescribed tractions, and the largest stress."""
    t = np.array([0.0, 0.21, 0.5, 0.83, 1.0])
    inside = np.stack(field.stress(t, t))
    largest = float(np.abs(inside).max())
    worst = float(np.abs(inside[:, ~solid]).max(initial=0.0))
    ends = np.array([0.0, 1.0])
    vertical = field.stress(ends, t)
    for j in range(solid.shape[0]):
        for i, side in ((0, 0), (nx - 1, 1)):
            n = 2 * side - 1
            traction = n * np.stack([vertical[0][j, i, side], vertical[2][j, i, side]], axis=1)
            edge: Edge = ((side * nx, start + j), (side * nx, start + j + 1))
            worst = max(worst, _violation(traction, edge, 1, held, loads, t))
    for j, side in ((0, 0), (ny - 1, 1)):
        if not start <= j < start + solid.shape[0]:
            continue
        horizontal = [x[j - start] for x in field.stress(t, ends)]
        n = 2 * side - 1
        for i in range(nx):
            traction = n * np.stack([horizontal[2][i, :, side], horizontal[1][i, :, side]], axis=1)
            edge = ((i, side * ny), (i + 1, side * ny))
            worst = max(worst, _violation(traction, edge, 0, held, loads, t))
    return worst, largest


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


def _to_frame(setup: dict[str, Any], masks: list[BArr], side: str
              ) -> tuple[dict[str, Any], list[BArr]]:
    """Setup and element masks (ny, nx) reflected or transposed so that ``side`` is left.

    Works on corner points: each point goes to (depth from the supported side, position along
    it), and each force vector is transformed the same way."""
    w, h = setup["envelope"]["width_mm"], setup["envelope"]["height_mm"]
    def to(x: float, y: float) -> tuple[float, float]:
        return {"left": (x, y), "right": (w - x, y), "bottom": (y, x), "top": (h - y, x)}[side]

    def vector(x: float, y: float) -> tuple[float, float]:
        return {"left": (x, y), "right": (-x, y), "bottom": (y, x), "top": (-y, x)}[side]

    swap = side in ("bottom", "top")

    def support(s: dict[str, Any]) -> dict[str, Any]:
        a = to(s["x_mm"], s["y_mm"])
        b = to(s["x_mm"] + s["width_mm"], s["y_mm"] + s["height_mm"])
        return {"x_mm": min(a[0], b[0]), "y_mm": min(a[1], b[1]), "width_mm": abs(a[0] - b[0]),
                "height_mm": abs(a[1] - b[1]),
                "fix": "".join({"x": "y", "y": "x"}[c] if swap else c for c in s["fix"])}

    depth, along = (h, w) if swap else (w, h)

    def load(ld: dict[str, Any]) -> dict[str, Any]:
        if ld["type"] != "edge":
            raise ProofError("point loads are not covered")
        t0, t1 = ld["from_mm"], ld["to_mm"]
        first, last = {"bottom": ((t0, 0.0), (t1, 0.0)), "top": ((t0, h), (t1, h)),
                       "left": ((0.0, t0), (0.0, t1)), "right": ((w, t0), (w, t1))}[ld["edge"]]
        a, b = to(*first), to(*last)
        fx, fy = vector(ld["fx_N"], ld["fy_N"])
        if a[1] == b[1]:
            edge, lo, hi = ("bottom" if a[1] == 0 else "top"), a[0], b[0]
        else:
            edge, lo, hi = ("left" if a[0] == 0 else "right"), a[1], b[1]
        return {"type": "edge", "edge": edge, "from_mm": min(lo, hi), "to_mm": max(lo, hi),
                "fx_N": fx, "fy_N": fy}

    out = {**setup, "supports": [support(s) for s in setup["supports"]],
           "envelope": {**setup["envelope"], "width_mm": depth, "height_mm": along},
           "load_cases": [{**c, "loads": [load(ld) for ld in c["loads"]]}
                          for c in setup["load_cases"]]}
    turned = [{"left": m, "right": m[:, ::-1], "bottom": m.T, "top": m[::-1].T}[side]
              for m in masks]
    return out, turned


def _gradient(dofs: FArr, nx: int, ny: int, side: str) -> FArr:
    """Nodal dofs (phi, phi_x, phi_y, phi_xy) in the frame that has ``side`` on the left."""
    swap, mirror = side in ("bottom", "top"), side in ("right", "top")
    d = dofs.reshape(ny + 1, nx + 1, 4)
    if swap:
        d = d.transpose(1, 0, 2)[:, :, [0, 2, 1, 3]]
    if mirror:
        d = d[:, ::-1] * np.array([1.0, -1.0, 1.0, -1.0])
    return d


class _Identity:
    """For all load cases together let P be the stacked gradients of the functions phi, and
    Q(x, y) = P(x, y) - P(x, 0). With X = dP/dx, Y = dP/dy and an antisymmetric matrix W(x),
    all stress fields that carry the loads satisfy

        integral X^T W Y = known - 1/2 integral Q^T W' Y.

    ``known`` follows from the loads alone, or from the loads and the forces c that the first
    columns pass on. So it can be read off any admissible fields; here those that prove the
    upper bound are used, and no separate account of loads and reactions is needed."""

    def __init__(self, fields: list[FArr], w: FArr):
        ny, nx = fields[0].shape[0] - 1, fields[0].shape[1] - 1
        t, weight = np.polynomial.legendre.leggauss(5)
        t, weight = (t + 1) / 2, weight / 2
        value, first, second = _cubic(t)
        at_zero = _cubic(np.array([0.0]))
        slope = np.diff(w, axis=0)
        here = w[:-1, None] + slope[:, None] * t[None, :, None, None]
        # P at the nodes of the lower and upper side
        self.lower = np.concatenate([d[0][:, 1:3] for d in fields], axis=1)
        self.upper = np.concatenate([d[-1][:, 1:3] for d in fields], axis=1)

        def row(d: FArr, j: int) -> FArr:
            """[element, a, b]: value or slope at either end, in x (a) and y (b)."""
            c = np.empty((nx, 4, 4))
            for i in (0, 1):
                for k in (0, 1):
                    corner = d[j + k, i:nx + i]
                    c[:, 2 * i, 2 * k], c[:, 2 * i + 1, 2 * k] = corner[:, 0], corner[:, 1]
                    c[:, 2 * i, 2 * k + 1], c[:, 2 * i + 1, 2 * k + 1] = corner[:, 2], corner[:, 3]
            return c

        base = []
        for d in fields:
            bottom = row(d, 0)
            base.append(np.stack([np.einsum("gab,xa,b->gx", bottom, first, at_zero[0][0]),
                                  np.einsum("gab,xa,b->gx", bottom, value, at_zero[1][0])], 2))
        self.total = 0.0
        for j in range(ny):
            across, up, inside = [], [], []
            for d, start in zip(fields, base):
                e = row(d, j)
                # an affine part has no stress; without it, large holes cause no cancellation
                g0, g1, g2 = e[:, 0, 0].copy(), e[:, 1, 0].copy(), e[:, 0, 1].copy()
                for i in (0, 1):
                    for k in (0, 1):
                        e[:, 2 * i, 2 * k] -= g0 + i * g1 + k * g2
                        e[:, 2 * i + 1, 2 * k] -= g1
                        e[:, 2 * i, 2 * k + 1] -= g2
                syy = np.einsum("gab,xa,yb->gxy", e, second, value)
                sxx = np.einsum("gab,xa,yb->gxy", e, value, second)
                mixed = np.einsum("gab,xa,yb->gxy", e, first, first)
                shift = np.stack([g1, g2], axis=1)[:, None] - start
                across += [syy, mixed]
                up += [mixed, sxx]
                inside += [np.einsum("gab,xa,yb->gxy", e, first, value) + shift[..., 0, None],
                           np.einsum("gab,xa,yb->gxy", e, value, first) + shift[..., 1, None]]
            x_, y_, q_ = np.stack(across, 3), np.stack(up, 3), np.stack(inside, 3)
            self.total += float(np.einsum("gxyi,gxij,gxyj,x,y->", x_, here, y_, weight, weight,
                                          optimize=True))
            self.total += 0.5 * float(np.einsum("gxyi,gij,gxyj,x,y->", q_, slope, y_, weight,
                                                weight, optimize=True))


def _translation(proof: dict[str, Any], nx: int, cases: int) -> FArr:
    """W at the column borders, from its entries above the diagonal, row by row."""
    upper = np.triu_indices(2 * cases, 1)
    entries = decode(proof["translation"], (nx + 1) * upper[0].size).reshape(nx + 1, -1)
    w = np.zeros((nx + 1, 2 * cases, 2 * cases))
    w[:, upper[0], upper[1]] = entries
    return w - w.transpose(0, 2, 1)


def _strains(u: FArr, x: float, y: float) -> FArr:
    """(exx, eyy, gxy) of one load case per element, from nodal rows of u."""
    ll, lr, ul, ur = u[:-1, :-1], u[:-1, 1:], u[1:, :-1], u[1:, 1:]
    dx = (lr - ll) * (1 - y) + (ur - ul) * y
    dy = (ul - ll) * (1 - x) + (ur - lr) * x
    return np.stack([dx[..., 0], dy[..., 1], dx[..., 1] + dy[..., 0]], axis=-1)


def _lower(proof: dict[str, Any], setup: dict[str, Any], preserved: BArr, keep_out: BArr,
           nu: float) -> tuple[float, float]:
    """Lower bound times E t from a translation W(x), and the largest support motion.

    W is linear on every column and constant beside loads and supports. Either the supports are
    statically determinate rollers, or W is zero outside the columns first..last, which are
    free of supports. They end at the free side opposite to the stated one, or at further
    supports. Every shape satisfies

        compliance * E t >= known + 1/2 integral q^T W' q' - integral q'^T S q'
                            + 2 work(u) - (volume term of w),

    with S = (H / 2 pi, or H / pi) |W'| / 2, R = weighted plane-stress form - X^T W Y - Y^T S Y
    and w = (strain(u) - e)^T R^-1 (strain(u) - e). See ADR 0002 to 0007."""
    side = proof["left_side"]
    if side not in ("left", "right", "bottom", "top"):
        raise ProofError("unknown side")
    ny, nx = preserved.shape
    fields = [_gradient(decode(a, 4 * (nx + 1) * (ny + 1)), nx, ny, side) for a in proof["airy"]]
    setup, (preserved, keep_out) = _to_frame(setup, [preserved, keep_out], side)
    ny, nx = preserved.shape
    h = float(setup["envelope"]["width_mm"]) / nx
    held = _supports(setup, nx, ny, h)
    count = len(fields)
    w = _translation(proof, nx, count)
    scales = np.array(proof["scales"], dtype=float)
    if scales.shape != (2 * count,) or not (np.isfinite(scales).all() and scales.min() > 0):
        raise ProofError("invalid scales")
    first, last = int(proof["first_column"]), int(proof["last_column"])
    open_end, rollers = proof["free_end"], proof["rollers"]
    if not (isinstance(open_end, bool) and isinstance(rollers, bool) and 0 <= first < last <= nx
            and (last == nx or not open_end)):
        raise ProofError("invalid stretch")
    if rollers:
        if not (_determinate(held) and open_end and first == 0):
            raise ProofError("the supports are not statically determinate rollers")
        for a in range(count):
            for b in range(count):
                if a != b and w[:, 2 * a:2 * a + 2, 2 * b:2 * b + 2].any():
                    raise ProofError("coupled load cases on rollers are not covered")
    elif w.any():
        for a_, b_ in held:
            if max(a_[0], b_[0]) > first and (open_end or min(a_[0], b_[0]) < last):
                raise ProofError("a support lies inside the stretch")
        if w[:first + 1].any() or (not open_end and w[last:].any()):
            raise ProofError("the translation does not vanish at the supports")
    slope = np.diff(w, axis=0)
    all_loads = [_loads(case, nx, ny, h) for case in setup["load_cases"]]
    blocked = np.zeros(nx, dtype=bool)
    for a_, b_ in [*held, *(edge for loads in all_loads for edge in loads)]:
        if a_[1] == b_[1]:
            blocked[a_[0]] = True
    if slope[blocked].any():
        raise ProofError("the translation varies beside a load or support")
    varies = slope.any(axis=(1, 2))

    identity = _Identity(fields, w)
    del fields
    full = np.zeros((ny + 1, nx, 2 * count))
    full[:, varies] = decode(proof["reference"], (ny + 1) * int(varies.sum()) * 2 * count
                             ).reshape(ny + 1, -1, 2 * count)
    size = np.abs(full).max(initial=1e-300)
    if np.abs(full[0]).max() > 1e-9 * size:
        raise ProofError("the reference field does not start at zero")
    # Y = dP/dy of one case from (sxx, syy, sxy); X likewise
    up = np.kron(np.eye(count), [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0]])
    across = np.kron(np.eye(count), [[0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
    known = identity.total
    extra = np.zeros((nx, 3 * count))
    gain = identity.upper[:-1] - identity.lower[:-1]   # Q at the upper end of each line
    if open_end:
        if np.abs((full[-1] - gain)[varies]).max(initial=0.0) > 1e-7 * size:
            raise ProofError("the reference field has wrong end values")
    else:
        inside = np.flatnonzero(blocked[first:last])
        lines = int(inside[0]) if inside.size else last - first
        below = identity.lower[:-1] - identity.lower[first]
        rise = np.diff(identity.upper, axis=0)[first:last]
        passed = np.einsum("cij,cj->i", (w[:-1] + w[1:])[first:last] / 2, rise)
        # terms linear in the unknown forces: move them from ``known`` to the prestrain
        known += 0.5 * float(np.einsum("ci,cij,cj->", below, slope, gain) + gain[first] @ passed)
        extra = np.einsum("cij,cj,ia->ca", slope, below, up) / 4
        extra[first:first + lines] -= passed @ up / (4 * lines)

    # |W'| with the scales, by the eigenvalues of -Z^2
    root = np.sqrt(scales)
    z = slope / np.outer(root, root)
    values, vectors = np.linalg.eigh(np.einsum("cki,ckj->cij", z, z))
    absolute = np.einsum("cik,ck,cjk->cij", vectors, np.sqrt(np.maximum(values, 0.0)), vectors)
    strength = ny / (4 * np.pi if open_end else 2 * np.pi) * absolute * np.outer(root, root)
    strength[~varies] = 0.0

    importance = [float(case["weight"]) for case in setup["load_cases"]]
    plain = np.kron(np.diag(importance), [[1, -nu, 0], [-nu, 1, 0], [0, 0, 2 * (1 + nu)]])
    grid = np.linspace(0.0, 1.0, POINTS)
    tw = np.full(POINTS, 1.0 / (POINTS - 1))
    tw[[0, -1]] /= 2
    trapezoid = np.outer(tw, tw)
    flexibility = []
    for x in grid:
        form = across.T @ (w[:-1] * (1 - x) + w[1:] * x) @ up
        r = plain - (form + form.transpose(0, 2, 1)) / 2 - up.T @ strength @ up
        if np.linalg.eigvalsh(r).min() <= 0:
            raise ProofError("the translated energy is not convex")
        flexibility.append(np.linalg.inv(r))

    gauss, gw = np.polynomial.legendre.leggauss(5)
    gauss, gw = (gauss + 1) / 2, gw / 2
    total, motion = known, 0.0
    us = []
    for claim, loads in zip(proof["load_cases"], all_loads):
        u = decode(claim["displacement"], 2 * (nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1, 2)
        for (a_, b_), fix in held.items():
            for k, c in enumerate("xy"):
                if c in fix:
                    motion = max(motion, abs(u[a_[1], a_[0], k]), abs(u[b_[1], b_[0], k]))
        for (a_, b_), entry in loads.items():
            axis = 0 if a_[1] == b_[1] else 1
            moved = np.outer(1 - gauss, u[a_[1], a_[0]]) + np.outer(gauss, u[b_[1], b_[0]])
            total += 2 * float(np.sum(gw * np.sum(_load_at(entry, axis, gauss) * moved, axis=1)))
        us.append(u)
    level = float(proof["level"])
    if level < 0:
        raise ProofError("negative volume multiplier")
    room = float(setup["material_budget"]) * nx * ny - float(preserved.sum())
    free = ~preserved & ~keep_out
    total -= level * room
    turn = np.einsum("ia,cij->caj", up, slope) / 2
    push = np.einsum("ia,cij->caj", up, strength)
    middle = full[-1] / 2
    for rows in _blocks(ny, nx):
        q = full[rows.start:rows.stop + 1]
        dq = np.diff(q, axis=0)
        total += float(np.einsum("rci,cij,rcj->", q[:-1], slope, dq, optimize=True) / 2
                       - np.einsum("rci,cij,rcj->", dq, strength, dq, optimize=True))
        density = np.empty((rows.stop - rows.start, nx, POINTS, POINTS))
        steady = np.einsum("caj,rcj->rca", push, dq) + extra
        for iy, y in enumerate(grid):
            e = steady + np.einsum("caj,rcj->rca", turn, q[:-1] + y * dq - middle)
            for ix, x in enumerate(grid):
                strain = np.concatenate([_strains(u[rows.start:rows.stop + 1], x, y)
                                         for u in us], axis=-1) - e
                density[:, :, ix, iy] = np.einsum("rci,rci->rc", strain, np.einsum(
                    "cij,rcj->rci", flexibility[ix], strain))
        total -= (float(np.sum(np.maximum(density[free[rows]] - level, 0.0) * trapezoid))
                  + float(np.sum(density[preserved[rows]] * trapezoid)))
    return total, motion


def _blocks(ny: int, nx: int) -> list[slice]:
    """Rows of elements in portions, because fine meshes do not fit into memory at once."""
    size = max(1, BLOCK // nx)
    return [slice(j, min(j + size, ny)) for j in range(0, ny, size)]


def recompute(cert: dict[str, Any], solid: BArr, preserved: BArr, keep_out: BArr, nx: int,
              ny: int, h: float) -> dict[str, Any]:
    """Everything the shape-independent proof claims, recomputed from its fields. They may live
    on a mesh that divides every element of the design into ``refinement`` squared parts."""
    proof, setup, material = cert["shape_bounds"], cert["setup"], cert["material"]
    parts = proof["refinement"]
    if parts not in (1, 2, 4) or proof["method"] != "translation":
        raise ProofError("unknown proof method or refinement")
    solid, preserved, keep_out = (
        np.repeat(np.repeat(m.reshape(ny, nx), parts, axis=0), parts, axis=1)
        for m in (solid, preserved, keep_out))
    nx, ny, h = parts * nx, parts * ny, h / parts
    nu = float(material["poissons_ratio"])
    scale = float(material["youngs_modulus_MPa"]) * float(setup["envelope"]["thickness_mm"])
    if not len(proof["load_cases"]) == len(proof["airy"]) == len(setup["load_cases"]):
        raise ProofError("load cases of the proof and the setup differ")
    held = _supports(setup, nx, ny, h)
    gauss, gw = np.polynomial.legendre.leggauss(5)
    gauss, gw = (gauss + 1) / 2, gw / 2
    area = np.outer(gw, gw)
    upper = violation = 0.0
    for case, airy in zip(setup["load_cases"], proof["airy"]):
        loads = _loads(case, nx, ny, h)
        dofs = decode(airy, 4 * (nx + 1) * (ny + 1)).reshape(ny + 1, nx + 1, 4)
        worst = largest = 0.0
        for rows in _blocks(ny, nx):
            field = _Field(dofs[rows.start:rows.stop + 1], nx, rows.stop - rows.start)
            found = _check_equilibrium(field, solid[rows], held, loads, nx, ny, rows.start)
            worst, largest = max(worst, found[0]), max(largest, found[1])
            sxx, syy, sxy = field.stress(gauss, gauss)
            energy = sxx**2 + syy**2 - 2 * nu * sxx * syy + 2 * (1 + nu) * sxy**2
            upper += float(case["weight"]) * float(np.sum(energy[solid[rows]] * area))
        violation = max(violation, worst / largest if largest > 0 else 0.0)
    lower, support_motion = _lower(proof, setup, preserved, keep_out, nu)
    return {"upper": upper / scale, "lower": lower / scale, "violation": violation,
            "support_motion": support_motion}
