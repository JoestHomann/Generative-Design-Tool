"""Lower bound B(c) for a given section force c in a stretch between supports, and the grid over c.

With c known, every line of the ramps has known end values, so the constant is H / 2 pi, and the
force condition itself enters with a multiplier t (a jump of the displacements)."""
import json
import sys
import time
from dataclasses import replace

import numpy as np

sys.path[:0] = ['engine/src']
from gdt import faded_bound as F, linsolve, materials, setup as S, shape_bounds as sb

LIB = materials.load_library(None)


class Known(F._Cases):
    """Loads in the format of a free end, for the section force c."""

    def __init__(self, problem, stretch, loads, open_stretch):
        super().__init__(problem, stretch, loads)
        first = open_stretch.first
        inside = np.flatnonzero(loads.blocked[first:open_stretch.last])
        count = int(inside[0]) if inside.size else open_stretch.last - first
        self.cut = slice(first, first + count)
        self.N = np.eye(2 * self.count)
        self.t = np.zeros(len(self.N))

    def prepare(self, fade, solve=True):
        if not super().prepare(fade, solve):
            return False
        self.base = self.lower, self.upper, self.constant
        n = self.cut.stop - self.cut.start
        self.jump = self.up.T @ self.N.T / n            # strain per unit of t
        if solve:
            ce = [np.einsum('cij,jt->cit', c, self.jump) for c in self.m.stiffness]
            places = ([(F._GRID[a], F._GRID[b], ce[a], w, k) for k, (a, b, w) in enumerate(F._POINTS)]
                      if self.points else [(x, y, ce[F._CENTRE], .25, None) for x, y in F._GAUSS])
            v = self.load.shape[2]
            self.jload = np.zeros((self.nx, v, 8 * self.count, len(self.N)))
            self.jj = np.zeros((self.nx, v, len(self.N), len(self.N)))
            self.je = np.zeros((self.ny, self.nx, v, len(self.N)))
            for x, y, c, w, k in places:
                at, share = (0, w) if k is None else (k, 1.)
                b = F.strain_matrix(x, y, self.count)
                e = self.lower * (1 - y) + self.upper * y
                self.jload[self.cut, at] += share * np.einsum('ib,cit->cbt', b, c)[self.cut]
                self.jj[self.cut, at] += share * np.einsum('is,cit->cst', self.jump, c)[self.cut]
                self.je[:, self.cut, at] += share * np.einsum('rci,cit->rct', e, c)[:, self.cut]
            self.load0, self.self0 = self.load, self.self_energy
        else:
            self._shift()
        return True

    def _shift(self):
        lo, hi, k = self.base
        self.lower, self.upper = lo.copy(), hi.copy()
        e = self.jump @ self.t
        self.lower[:, self.cut] += e
        self.upper[:, self.cut] += e
        self.constant = k - 2 * self.t @ self.force_c

    def solve(self, density):
        weighted = density * self.weights
        dofs = self.equations.dofs.reshape(self.ny, self.nx, -1)
        def assemble(f):
            return np.bincount(dofs.ravel(), weights=f.ravel(), minlength=self.force.size)
        rhs = [self.force + assemble(np.einsum('rcp,rcpi->rci', weighted, self.load0))]
        rhs += [assemble(np.einsum('rcp,cpi->rci', weighted, self.jload[..., k])) for k in range(self.t.size)]
        us = self.equations.solve_many(self.ke, weighted, np.array(rhs).T)
        ue = us[dofs]                                      # r c i k
        # force(t) = J^T sum rho C (B u - e0 - J t) = c
        f = np.einsum('rcp,cpit,rcik->tk', weighted, self.jload, ue, optimize=True)
        f0 = f[:, 0] - np.einsum('rcp,rcpt->t', weighted, self.je)
        m = np.einsum('rcp,cpst->st', weighted, self.jj) - f[:, 1:]
        self.t = np.linalg.solve(m, f0 - self.force_c)
        self.u = us @ np.r_[1., self.t]
        self._shift()
        self.load = self.load0 + np.einsum('cpit,t->cpi', self.jload, self.t)
        self.self_energy = self.self0 + 2 * self.je @ self.t + np.einsum('s,cpst,t->cp', self.t, self.jj, self.t)
        ue = self.u[dofs]
        return (np.einsum('rci,cpij,rcj->rcp', ue, self.ke, ue, optimize=True)
                - 2 * np.einsum('rci,rcpi->rcp', ue, self.load) + self.self_energy)


def solve_many(self, stiffness, density, rhs):
    out = self.solve(stiffness, density, rhs[:, 0])
    _, free, keep, slot, indices, indptr, solver = self.pattern
    import scipy.sparse as sp
    i, j = np.triu_indices(self.dofs.shape[1])
    entry = np.einsum('rcp,cpk->rck', density, stiffness[:, :, i, j]).reshape(-1, i.size)
    data = np.bincount(slot, weights=entry[self.pattern[0]].ravel()[keep], minlength=indices.size)
    u = np.zeros((self.n, rhs.shape[1]))
    u[:, 0] = out
    u[free, 1:] = solver.solve(sp.csr_matrix((data, indices, indptr), shape=(free.size,) * 2), rhs[free][:, 1:])
    return u


F.Equations.solve_many = solve_many


class KnownRelaxation(F.Relaxation):
    def __init__(self, open_relax):
        r = open_relax
        s = r.stretch
        super().__init__(r.problem, s, r.cases.loads, r.work)
        self.open_loads, self.open_stretch = r.cases.loads, s
        self.stretch = replace(s, free_end=True)
        self.set_force(np.zeros(2 * r.cases.count))

    def set_force(self, c):
        o, s = self.open_loads, self.open_stretch
        first, last = s.first, s.last
        nx = self.problem.nx
        rise = np.zeros_like(o.above)
        rise[first:last] = np.cumsum(o.above[first:last], 0) - o.above[first:last]
        end = np.zeros_like(rise)
        end[first:last] = c + rise[first:last] - o.below[first:last]
        loads = F.Loads(o.blocked, o.swept - np.einsum('i,cj->cij', c, o.above), o.sides, o.below, end,
                        np.zeros_like(end), np.zeros_like(end))
        old = getattr(self, 'known_cases', None)
        k = Known(self.problem, self.stretch, loads, s)
        if old is not None:
            k.__dict__['equations'] = old.equations
        k.force_c = np.asarray(c, float)
        self.cases = self.known_cases = k
        self.step = 1.

    def profile(self, ramp):
        keep, self.stretch = self.stretch, self.open_stretch
        self.cases.loads = self.open_loads if False else self.cases.loads
        try:
            return super().profile(ramp)
        finally:
            self.stretch = keep


def relaxation(raw):
    p = S.parse(raw, LIB)
    edges = sb.boundary(p)
    st = F.stretches(p, [(e.a, e.b) for e in edges[0] if e.fix])[0]
    p = replace(F.problem_in_frame(p, st.side), thickness=1.)
    return sb._faded_relaxation(p, st)


def ends(nx, V):
    raw = json.load(open('/tmp/r/both_960.json'))
    raw['mesh'] = {'nx': nx, 'ny': nx // 3}
    raw['material_budget'] = V
    raw['min_member_size_mm'] = 240 / nx
    return raw



def quadratic(K, fade, q):
    """The part of the constant that is quadratic in the reference."""
    keep = K.cases.reference
    K.cases.reference = q
    out = K.cases.prestrain(fade, K.cases.materials(fade), slice(0, K.problem.ny))[2]
    K.cases.reference = keep
    return out


def lowest(b, d):
    """min over the simplex of sum w_i b_i - sum_{i<j} w_i w_j d_ij."""
    from itertools import combinations
    n, best = len(b), min(b)
    for m in range(2, n + 1):
        for ix in map(list, combinations(range(n), m)):
            # f = b w - 1/2 w' D w,  gradient b - D w = mu
            a = np.zeros((m + 1, m + 1)); a[:m, :m] = -d[np.ix_(ix, ix)]; a[:m, m] = 1; a[m, :m] = 1
            try:
                w = np.linalg.solve(a, np.r_[-np.asarray(b)[ix], 1.])[:m]
            except np.linalg.LinAlgError:
                continue
            if w.min() >= 0:
                best = min(best, np.asarray(b)[ix] @ w - .5 * w @ d[np.ix_(ix, ix)] @ w)
    return best


def star(K, fade, c0, ring, box, updates=4, log=print, plain=1.):
    """Bound for every section force: centre, inner ring and corners of the box as vertices of a
    triangulation, plain bound outside. ``box`` = (low, high) relative to c0."""
    from itertools import product
    from scipy.spatial import Delaunay
    corners = [[side[k] for k, side in zip(ix, zip(*box))] for ix in product((0, 1), repeat=len(c0))]
    offs = np.array([np.zeros(len(c0)), *ring, *corners], float)
    pts = [c0 + o for o in offs]
    b, qs, ts = [], [], []
    for c in pts:
        K.set_force(c)
        K.evaluate(fade, updates)
        K.cases.prepare(fade); K.cases.solve(K.density); v = K._bound(fade)
        b.append(v.value); qs.append(K.cases.reference.copy()); ts.append(K.cases.t.copy())
    n = len(pts)
    d = np.zeros((n, n))
    for i in range(n):
        for j in range(i):
            d[i, j] = d[j, i] = quadratic(K, fade, qs[i] - qs[j]) - 2 * (ts[i] - ts[j]) @ (pts[i] - pts[j])
    cells = Delaunay(offs / np.abs(offs).max(0)).simplices
    inner = [lowest(np.array(b)[f], d[np.ix_(f, f)]) for f in cells]
    zero = F.Fade(np.zeros_like(fade.entries), np.ones_like(fade.scales))
    outer = []
    for k in range(len(c0)):
        for side, sign in zip(box, (-1., 1.)):
            K.set_force(pts[0]); K.cases.N = sign * np.eye(len(c0))[k:k + 1]; K.cases.t = np.zeros(1)
            K.cases.force_c = K.cases.N @ (c0 + np.array(side))
            K.cases.prepare(zero)
            K._optimize(K.density)
            outer.append(K._bound(zero).value if K.cases.t[0] <= 0 else np.nan)
    rel = lambda v: np.round(100 * (np.array(v) / plain - 1), 2)
    log('  vertices', rel(b), 'inner', rel(inner), 'outer', rel(outer), 'total', rel(min(inner + outer)))
    return b, inner, outer
