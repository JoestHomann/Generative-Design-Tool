"""Lower bound for a stretch between supports, from bounds for given section forces (ADR 0008).

The force c that a stretch between supports passes on is unknown. For any given c the bound of
faded_bound.py is much better, because the first-order field is then known at both ends of
every line. This module proves one bound for every c from a few given ones.

1. Inside a box around the most favourable force. Take proofs at some forces c_i with the same
   translation: displacements u_i, multipliers t_i, references q_i, levels l_i, values b_i. For
   c = sum w_i c_i with weights w_i >= 0, sum w_i = 1, use the fields sum w_i u_i and so on.
   The part of the bound that is integrated over the material is convex in all fields together,
   and the works and loads are linear. Only the constant

       C = 1/2 integral q^T W' q' - integral q'^T S q' - 2 t c

   is quadratic. For any quadratic form C(sum w_i x_i) = sum w_i C(x_i) - sum_(i<j) w_i w_j
   C(x_i - x_j). So for every such c

       bound(c) >= sum w_i b_i - sum_(i<j) w_i w_j C(x_i - x_j).

   The box is divided into simplices with the c_i as corners, and the right side is minimized
   over the weights in each simplex. Simplices with a low minimum are divided further.
2. Outside the box one component of c lies beyond a limit. There a plain relaxation (W = 0)
   with a multiplier of the right sign for this one component is enough: carrying such a force
   costs stiffness in every shape.

Only the proof at the most favourable force has to be sharp, so only that one uses the finest
mesh. The others stay on a coarser one.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import combinations, product
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import Delaunay

from . import faded_bound, fem, linsolve, shape_bounds
from .faded_bound import Fade, FadedBound, Passed, Relaxation, Stretch
from .setup import Problem
from .shape_bounds import Carried

FloatArray = NDArray[np.float64]
Item = TypeVar("Item")
Result = TypeVar("Result")

COVER_ELEMENTS = 5_000      # largest mesh for the proofs far from the best force
SHARP_ELEMENTS = 20_000     # largest mesh that is solved for the proofs near it
SHORTFALL = 1e-3            # accepted loss against the proof at the best force, relative
MAX_POINTS = 60
PROGRESS = 3e-4             # relative
TOLERANCE = 1e-4            # likewise
CLOSEST = 0.03              # distance of two points, relative to the box
PATIENCE = 2                # rounds that raise the bound by less than PROGRESS
UPDATES = 3                 # of the references on the coarse mesh
ROUNDS = 2                  # the same on finer ones
STEP = 0.25                 # first step of the references towards the relaxed solution
ROUND_POINTS = 4            # new points per round
SHARPEN_ELEMENTS = 60_000   # their fields are improved further on meshes finer than this
FINE_ELEMENTS = 200_000     # and even finer than this
SHARPEN_BELOW = 0.03        # if their value exceeds the target by less than this
FINE_BELOW = 0.015          # likewise for the even finer mesh
SHARPEN_WEIGHT = 0.05       # and they matter at the minimum
RING_RISE = 0.015           # of the bound at the first points around the best force, relative
NEAR = 0.9                  # a minimum with a larger weight is at a corner
LIMIT_STEPS = 8
LIMIT_EXCESS = 0.01         # accepted excess of the plain bound at a limit, relative
FIRST_LIMIT = 0.15          # distance of the first limit tried, relative to the force
FIRST_STEP = 0.04           # of the force, to find the most favourable one
RECENTRE_STEPS = 5


@dataclass
class Fields:
    """What proves the bound for one force, or beyond one limit."""

    value: float                      # times E t
    condition: Passed
    columns: int                      # of the mesh of the fields
    level: float
    displacements: list[FloatArray]
    reference: FloatArray             # (rows + 1, columns on which W changes, 2 K)


@dataclass
class ForceBound:
    value: float
    stretch: Stretch
    fade: Fade                        # on the finest mesh of any of the fields
    points: list[Fields]              # the first one belongs to the most favourable force
    cells: list[list[int]]            # simplices, as indices of points
    low: FloatArray                   # corners of the box
    high: FloatArray
    outside: list[tuple[int, int, Fields]]     # component, side (-1 or 1)


def lowest(values: FloatArray, bends: FloatArray) -> tuple[float, FloatArray]:
    """Minimum over the simplex of sum w_i values_i - sum_(i<j) w_i w_j bends_ij, and the
    weights. Every face is searched for a point where the derivative vanishes."""
    n = values.size
    k = int(np.argmin(values))
    best, weights = float(values[k]), np.eye(n)[k]
    for size in range(2, n + 1):
        for face in map(list, combinations(range(n), size)):
            a = np.zeros((size + 1, size + 1))
            a[:size, :size] = -bends[np.ix_(face, face)]
            a[:size, size] = a[size, :size] = 1.0
            try:
                w = np.linalg.solve(a, np.r_[-values[face], 1.0])[:size]
            except np.linalg.LinAlgError:
                continue
            if w.min() < 0:
                continue
            value = float(values[face] @ w - 0.5 * w @ bends[np.ix_(face, face)] @ w)
            if value < best:
                best, weights = value, np.zeros(n)
                weights[face] = w
    return best, weights


class _Cover:
    def __init__(self, framed: Problem, coarse: Problem, stretch: Stretch, fade: Fade,
                 halvings: int, start: Relaxation):
        self.framed, self.coarse, self.stretch, self.fade = framed, coarse, stretch, fade
        # Solved relaxations per level (halvings of the coarse mesh), with their force. The next
        # one starts from the closest of them. The plain ones are kept apart.
        self.solved: dict[tuple[int, bool], list[tuple[FloatArray, Relaxation]]] = {
            (0, True): [(start.cases.loads.passed.values, start)],  # type: ignore[union-attr]
            (0, False): [(start.cases.loads.passed.values, start)]}  # type: ignore[union-attr]
        self.local = threading.local()
        finest = framed.nx * 2 ** halvings // coarse.nx

        def level(limit: int) -> int:
            k = 0
            while coarse.n_elements * 4 ** (k + 1) <= limit and 2 ** k < finest:
                k += 1
            return k
        self.rough, self.sharp = level(COVER_ELEMENTS), level(SHARP_ELEMENTS)
        # work and loads are those of the finest mesh, where shear loads fade out at their ends
        self.finest = framed
        for _ in range(halvings):
            self.finest = replace(shape_bounds.finer(self.finest), thickness=1.0)
        self.finest_fade = fade
        while len(self.finest_fade.entries) <= self.finest.nx:
            self.finest_fade = self.finest_fade.refined()
        self.edges = shape_bounds.boundary(self.finest)
        between = replace(stretch, free_end=False, passes=False)
        self.loads = shape_bounds._faded_loads(
            self.finest, self.edges, between.scaled(self.finest.nx // coarse.nx))
        self.between = between.scaled(self.finest.nx // coarse.nx)

    def in_parallel(self, prove: Callable[[Item], Result], items: list[Item]) -> list[Result]:
        """The results in the order of the items. Each item starts from the proofs known before
        the first of them or its own, so the results do not depend on the number of threads."""
        def one(item: Item) -> tuple[Result, list[Any]]:
            self.local.own = []
            return prove(item), self.local.own
        out = linsolve.in_threads(one, items)
        for _, own in out:
            for key, known in own:
                self.solved.setdefault(key, []).append(known)
        return [result for result, _ in out]

    def proof(self, force: FloatArray, level: int, condition: Passed | None = None,
              rounds: int = ROUNDS) -> Carried | None:
        """Solved on the mesh of a level for a given force. With ``condition``, a plain
        relaxation under this condition only, which ``force`` should meet."""
        translated = condition is None
        fade = self.fade if translated else Fade(np.zeros_like(self.fade.entries),
                                                 self.fade.scales)
        key = level, translated
        own = getattr(self.local, "own", None)
        near = self.solved.get(key, []) + [known for k, known in own or [] if k == key]
        if not near:                       # the first one on this level
            state = self.proof(force, level - 1, condition, rounds)
            state = None if state is None else state.finer(rounds)
        else:
            _, start = min(near, key=lambda n: float(np.linalg.norm(n[0] - force)))
            for _ in range(level):
                fade = fade.refined()
            r = shape_bounds._faded_relaxation(start.problem, start.stretch, force)
            if condition is not None:
                r.cases.loads.passed = replace(
                    condition, lines=r.cases.loads.lines(start.stretch))
            # one solver per mesh and thread
            mine = self.local.__dict__.setdefault("equations", {})
            r.cases.__dict__["equations"] = mine.setdefault(level, r.cases.equations)
            r.density, r.step = start.density, STEP
            r.cases.reference = _with_end(start.cases.reference, r.cases.loads.end)
            bound = (r.evaluate(fade, max(rounds, UPDATES)) if level == 0
                     else r.polish(fade, rounds, STEP))
            state = None if bound is None else Carried.begin(self.framed, r, fade, bound)
        if state is not None:
            if own is None:
                self.solved.setdefault(key, []).append((force, state.relaxation))
            else:
                own.append((key, (force, state.relaxation)))
        return state

    def sharper(self, state: Carried | None, elements: int) -> Carried | None:
        """Carried to finer meshes until they have so many elements."""
        while (state is not None and state.problem.nx < self.finest.nx
               and state.problem.n_elements < elements):
            state = state.finer(0)
        return state

    def finished(self, state: Carried) -> bool:
        return state.problem.nx >= self.finest.nx or state.problem.n_elements >= FINE_ELEMENTS

    def fields(self, state: Carried) -> Fields:
        """The proof with the value that holds for the loads of the finest mesh."""
        cases, bound = state.relaxation.cases, state.bound
        passed = cases.loads.passed
        assert passed is not None
        us, nx, ny = bound.displacements, state.problem.nx, state.problem.ny
        value = bound.value
        if nx < self.finest.nx:
            force = passed.directions.T @ passed.values
            loads = self.loads.with_force(self.between, force)
            loads.passed = passed
            fade = self.finest_fade if state.fade.entries.any() else Fade(
                np.zeros_like(self.finest_fade.entries), self.finest_fade.scales)
            value += loads.known(fade) - cases.loads.known(state.fade)
            for k, u in enumerate(us):
                value -= 2 * state.relaxation.work(k, u)
                columns = nx
                while columns < self.finest.nx:
                    u = fem.prolonged(u, columns, columns * ny // nx)
                    columns *= 2
                value += 2 * shape_bounds.external_work(self.finest, self.edges[k], u)
        return Fields(value, passed, nx, bound.level, us, bound.reference)

    def bend(self, a: Fields, b: Fields) -> float:
        """C of the difference of two proofs."""
        columns = max(a.columns, b.columns)
        fade = self.fade
        while len(fade.entries) <= columns:
            fade = fade.refined()
        rows = columns * self.coarse.ny // self.coarse.nx
        problem = self.framed
        m = faded_bound._materials(columns, rows, problem.material.poissons_ratio,
                                   np.array([lc.weight for lc in problem.load_cases]), fade,
                                   self.stretch)
        assert m is not None
        q = _on_mesh(a, columns) - _on_mesh(b, columns)
        varying = fade.varying()
        rise = np.diff(q, axis=0)
        out = (0.5 * np.einsum("rci,cij,rcj->", q[:-1], m.slope[varying], rise, optimize=True)
               - np.einsum("rci,cij,rcj->", rise, m.strength[varying], rise, optimize=True))
        jump = (a.condition.jump - b.condition.jump) @ (a.condition.values - b.condition.values)
        return float(out - 2 * jump)


def _with_end(q: FloatArray, end: FloatArray) -> FloatArray:
    """A reference changed linearly along every line so that it ends at ``end``."""
    out: FloatArray = q + np.linspace(0.0, 1.0, len(q))[:, None, None] * (end - q[-1])
    return out


def _halved(q: FloatArray) -> FloatArray:
    """The same reference on the mesh with half the element size."""
    wide = np.repeat(q, 2, axis=1)
    out: FloatArray = np.empty((2 * len(wide) - 1, *wide.shape[1:]))
    out[::2], out[1::2] = wide, (wide[:-1] + wide[1:]) / 2
    return out


def _on_mesh(fields: Fields, columns: int) -> FloatArray:
    q, have = fields.reference, fields.columns
    while have < columns:
        q, have = _halved(q), 2 * have
    return q


def _towards_best(evaluate: Callable[[FloatArray], FloatArray | None], force: FloatArray
                  ) -> tuple[FloatArray, FloatArray]:
    """The force for which the bound is lowest, and the slope of ``evaluate`` there, which returns
    the derivative of the bound times -1/2. Newton's method with differences for the first slopes
    and Broyden's updates after that."""
    step = FIRST_STEP * float(np.abs(force).max())
    t = evaluate(force)
    if t is None:
        return force, np.zeros((force.size, force.size))
    columns = [evaluate(force + step * e) for e in np.eye(force.size)]
    if any(c is None for c in columns):
        return force, np.zeros((force.size, force.size))
    slope = np.array([(c - t) / step for c in columns if c is not None]).T
    slope = (slope + slope.T) / 2
    best, least = force, float(np.abs(t).max())
    for _ in range(RECENTRE_STEPS):
        if not np.linalg.eigvalsh((slope + slope.T) / 2).max() < 0:   # the bound is convex in c
            break
        move = -np.linalg.solve(slope, t)
        move *= min(1.0, 6 * step / float(np.abs(move).max()))
        force = force + move
        new = evaluate(force)
        if new is None:
            break
        slope = slope + np.outer(new - t - slope @ move, move) / float(move @ move)
        t = new
        if np.abs(t).max() < least:
            best, least = force, float(np.abs(t).max())
        if np.abs(move).max() < 0.1 * step:
            break
    return best, (slope + slope.T) / 2


def with_best_force(coarse: Problem, relaxation: Relaxation
                    ) -> tuple[FadedBound, Relaxation, Fade] | None:
    """The bound for the most favourable section force on the coarse mesh, with a translation
    chosen for it. ``relaxation`` treats the same stretch with an unknown force."""
    cases, between = relaxation.cases, relaxation.stretch
    nothing = Fade(np.zeros((coarse.nx + 1, len(faded_bound.pairs(cases.count)))),
                   np.ones(2 * cases.count))
    relaxation.restart()
    if relaxation.evaluate(nothing, 1) is None or relaxation.density is None:
        return None
    force = cases.field(relaxation.density)[-1, between.first]
    stretch = replace(between, free_end=True, passes=True)

    def given(force: FloatArray, density: FloatArray | None) -> Relaxation:
        r = shape_bounds._faded_relaxation(coarse, stretch, force)
        r.cases.__dict__["equations"] = cases.equations
        r.density = density
        return r
    first = given(force, relaxation.density)
    fade = first.search([])
    if not fade.entries.any():
        return None
    first.restart()
    if first.evaluate(fade, faded_bound.REFERENCE_UPDATES) is None:
        return None

    pull = cases.loads.pull(between, fade)

    def descent(force: FloatArray) -> FloatArray | None:
        r = given(force, first.density)
        found, passed = r.evaluate(fade, UPDATES), r.cases.loads.passed
        return None if found is None or passed is None else passed.jump - pull / 2
    last = given(_towards_best(descent, force)[0], first.density)
    bound = last.evaluate(fade, faded_bound.REFERENCE_UPDATES)
    return None if bound is None else (bound, last, fade)


def cover(framed: Problem, coarse: Problem, relaxation: Relaxation, fade: Fade,
          halvings: int) -> ForceBound | None:
    """The bound for every force, starting from the relaxation on the coarse mesh with the most
    favourable force."""
    passed = relaxation.cases.loads.passed
    assert passed is not None and relaxation.density is not None
    work = _Cover(framed, coarse, relaxation.stretch, fade, halvings, relaxation)

    pull = work.loads.pull(work.between, work.finest_fade)

    def descent(force: FloatArray) -> FloatArray | None:
        state = work.proof(force, work.rough)
        condition = None if state is None else state.relaxation.cases.loads.passed
        return None if condition is None else condition.jump - pull / 2
    centre, slope = _towards_best(descent, passed.values)
    first = work.proof(centre, work.sharp, rounds=faded_bound.POLISH_ROUNDS)
    while first is not None and first.problem.nx < work.finest.nx:
        first = first.finer()
    if first is None:
        return None
    points = [work.fields(first)]
    target = points[0].value * (1 - SHORTFALL)

    # without a condition the plain relaxation passes on the force it likes best
    free = Passed(slice(0, 1), np.zeros((0, centre.size)), np.zeros(0), np.zeros(0))
    unlimited = work.proof(centre, work.rough, free)
    if unlimited is None:
        return None
    plain = work.fields(unlimited).value
    outside = []
    low, high = np.empty(centre.size), np.empty(centre.size)
    sides = list(product(range(centre.size), (-1, 1)))
    limits = work.in_parallel(lambda s: _limit(work, centre, plain, *s, target), sides)
    for (k, side), found in zip(sides, limits):
        if found is None:
            return None
        outside.append((k, side, found))
        (low if side < 0 else high)[k] = side * found.condition.values[0]

    states = {0: first}                    # of the sharp proofs

    def prove(wanted: list[tuple[FloatArray, bool, int | None]]) -> bool:
        """New points, or sharper proofs for existing ones: force, whether the proof is to be
        sharp, and the index of an existing point."""
        def one(item: tuple[FloatArray, bool, int | None]) -> tuple[Carried, Fields] | None:
            force, sharp, at = item
            if at in states:
                state = work.sharper(states[at], FINE_ELEMENTS)
            elif sharp:
                state = work.sharper(work.proof(force, work.sharp), SHARPEN_ELEMENTS)
            else:
                state = work.proof(force, work.rough)
            return None if state is None else (state, work.fields(state))
        for (_, sharp, at), found in zip(wanted, work.in_parallel(one, wanted)):
            if found is None:
                return False
            if at is None:
                at = len(points)
                points.append(found[1])
            else:
                points[at] = found[1]
            if sharp:
                states[at] = found[0]
            fresh.append(at)
        return True

    def snapped(place: FloatArray) -> FloatArray:
        """Exactly on the border if close to it: flat cells there would be useless."""
        place = np.where(place - low < 2 * CLOSEST * size, low, place)
        return np.where(high - place < 2 * CLOSEST * size, high, place)

    size = high - low
    fresh = [0]
    ring = [place for place in map(snapped, _ring(centre, slope, points[0].value))
            if (place >= low).all() and (place <= high).all()]
    if not prove([*((place, True, None) for place in ring),
                  *((np.array(corner), False, None) for corner in product(*zip(low, high)))]):
        return None
    bends = np.zeros((0, 0))
    reached: list[float] = []
    best: tuple[float, list[list[int]]] = (-np.inf, [])
    while True:
        bends = np.pad(bends, (0, len(points) - len(bends)))
        for i in fresh:
            for j in range(len(points)):
                bends[i, j] = bends[j, i] = work.bend(points[i], points[j]) if i != j else 0.0
        fresh = []
        forces = np.array([p.condition.values for p in points])
        cells = Delaunay((forces - low) / size).simplices.tolist()
        values = np.array([p.value for p in points])
        # no division gets above the sharpest proofs themselves
        target = min(target, float(min(values[c] for c, state in states.items()
                                       if work.finished(state))) * (1 - TOLERANCE))
        results = sorted(((*lowest(values[c], bends[np.ix_(c, c)]), c) for c in cells),
                         key=lambda r: r[0])
        if results[0][0] > best[0]:
            best = results[0][0], cells
        reached.append(best[0])
        if results[0][0] >= target or len(points) >= MAX_POINTS:
            break
        if len(reached) > PATIENCE and reached[-1] - reached[-1 - PATIENCE] < PROGRESS * target:
            break
        wanted: list[tuple[FloatArray, bool, int | None]] = []
        for value, weights, cell in results:
            if value >= target or len(wanted) >= ROUND_POINTS:
                break
            # Near the best force the bound is hardly above the target, so there all corners need
            # sharp proofs. Only if they have them, the cell is too large.
            weak = [(values[c], c) for c, w in zip(cell, weights) if w > SHARPEN_WEIGHT
                    and (values[c] < target * (1 + SHARPEN_BELOW) if c not in states else
                         values[c] < target * (1 + FINE_BELOW) and not work.finished(states[c]))]
            if weak:
                c = min(weak)[1]
                if all(at != c for _, _, at in wanted):
                    wanted.append((forces[c], True, c))
                continue
            place = weights @ forces[cell]
            if weights.max() > NEAR:       # the middle of the longest side at that corner
                corner = cell[int(np.argmax(weights))]
                far = max(cell, key=lambda c: float(np.linalg.norm((forces[c] - forces[corner])
                                                                   / size)))
                place = (forces[corner] + forces[far]) / 2
            place = snapped(place)
            now = np.array([*forces, *(force for force, _, at in wanted if at is None)])
            apart = np.linalg.norm((now - place) / size, axis=1)
            if (apart[:len(forces)].min() < CLOSEST
                    or apart[len(forces):].min(initial=1.0) < 2 * CLOSEST):
                continue
            near = values[int(np.argmin(apart[:len(forces)]))]
            wanted.append((place, bool(near < target * (1 + 2 * SHARPEN_BELOW)), None))
        if not wanted:
            break
        if not prove(wanted):
            return None
    value = min(best[0], *(f.value for _, _, f in outside))
    return ForceBound(value, relaxation.stretch.scaled(work.finest.nx // coarse.nx),
                      work.finest_fade, points, best[1], low, high, outside)


def _ring(centre: FloatArray, slope: FloatArray, value: float) -> list[FloatArray]:
    """Points around the centre at which the bound is higher by RING_RISE. The bound is about
    value - (c - centre)^T slope (c - centre)."""
    sizes, axes = np.linalg.eigh(-slope)
    if sizes.min() <= 0 or centre.size != 2:
        return []
    angles = np.pi / 3 * np.arange(6)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return list(centre + np.sqrt(RING_RISE * value) * unit @ (axes / np.sqrt(sizes)).T)


def _limit(work: _Cover, centre: FloatArray, plain: float, k: int, side: int, target: float
           ) -> Fields | None:
    """The plain bound for forces beyond a limit of component k, chosen so that it reaches the
    target. ``plain`` is the plain bound without any limit. In between, the bound grows about
    with the square of the distance, and its derivative is -2 t."""
    size = centre.size
    limit = side * centre[k] + FIRST_LIMIT * float(np.abs(centre).max())
    aim = target * (1 + LIMIT_EXCESS / 2)
    best = None
    for _ in range(LIMIT_STEPS):
        condition = Passed(slice(0, 1), side * np.eye(size)[k:k + 1], np.array([limit]), np.zeros(1))
        force = centre.copy()
        force[k] = side * limit
        state = work.proof(force, work.rough, condition)
        if state is None:
            return None
        found = work.fields(state)
        slope, gain = -2 * float(found.condition.jump[0]), found.value - plain
        if slope > 0 and found.value >= target:
            if best is None or found.value < best.value:
                best = found
            if found.value <= target * (1 + LIMIT_EXCESS):
                break
        if slope <= 0 or gain <= 0:
            limit += FIRST_LIMIT * float(np.abs(centre).max())
        else:
            limit += 2 * gain / slope * (float(np.sqrt((aim - plain) / gain)) - 1)
    return best
