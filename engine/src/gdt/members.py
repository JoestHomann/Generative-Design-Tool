"""Measures whether a design keeps the minimum member size."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import binary_dilation, distance_transform_edt, maximum_filter

from .binarize import is_removable
from .setup import Problem

ROUNDS = 12   # of thickening


def too_thin(problem: Problem, design: NDArray[np.bool_], extra: float = 0.0
             ) -> NDArray[np.bool_]:
    """Material that no disc with the minimum member size as diameter can reach while staying
    inside the part. The part is taken to continue beyond the envelope's border, so a member
    along the border may be thinner. Sizes below two elements are always kept. ``extra`` asks
    for a width that is this many elements larger."""
    # On halved elements, bars of odd and even width have their middle at element centres.
    solid = np.repeat(np.repeat(design.reshape(problem.ny, problem.nx), 2, axis=0), 2, axis=1)
    width = 2 * problem.min_member_size / problem.h
    if width < 4:
        return np.zeros(design.size, dtype=bool)
    width += 2 * extra
    pad = int(np.ceil(width)) + 1
    padded = np.pad(solid, pad, mode="edge")
    if padded.all():
        return np.zeros(design.size, dtype=bool)
    centres = distance_transform_edt(padded) >= width / 2
    covered = distance_transform_edt(~centres) < width / 2
    thin = solid & ~covered[pad:-pad, pad:-pad]
    quarters = thin.reshape(problem.ny, 2, problem.nx, 2)
    out: NDArray[np.bool_] = quarters.all(axis=(1, 3)).ravel()
    return out


def _discs(problem: Problem, design: NDArray[np.bool_], thin: NDArray[np.bool_]
           ) -> NDArray[np.bool_]:
    """Elements within half the minimum member size of the middle line of the thin places."""
    solid = np.repeat(np.repeat(design.reshape(problem.ny, problem.nx), 2, axis=0), 2, axis=1)
    where = np.repeat(np.repeat(thin.reshape(problem.ny, problem.nx), 2, axis=0), 2, axis=1)
    depth = distance_transform_edt(np.pad(solid, 1, mode="edge"))[1:-1, 1:-1]
    half = problem.min_member_size / problem.h  # in halved elements
    # Shallow ridges run into corners; they are no middle lines of members.
    middle = (solid & (depth >= maximum_filter(depth, size=3) - 1e-9) & (depth >= 0.35 * half)
              & (depth < half) & (distance_transform_edt(~where) <= half))
    if not middle.any():
        return np.zeros(design.size, dtype=bool)
    close = distance_transform_edt(~middle) < half
    out: NDArray[np.bool_] = close.reshape(problem.ny, 2, problem.nx, 2).any(axis=(1, 3)).ravel()
    return out


def thickened(problem: Problem, design: NDArray[np.bool_], density: NDArray[np.float64]
              ) -> NDArray[np.bool_]:
    """Draws discs with the minimum member size as diameter along the middle of members that
    are too thin. The material comes from the surface of thicker places, where the density
    before rounding was lowest."""
    ny, nx = problem.ny, problem.nx
    around = np.ones((3, 3), dtype=bool)
    loaded = np.zeros((ny + 1) * (nx + 1), dtype=bool)
    for lc in problem.load_cases:
        loaded |= (lc.force[0::2] != 0) | (lc.force[1::2] != 0)
    nodes = loaded.reshape(ny + 1, nx + 1)
    touched = (nodes[:-1, :-1] | nodes[:-1, 1:] | nodes[1:, :-1] | nodes[1:, 1:]).ravel()
    best = design
    fewest = int(too_thin(problem, design).sum())
    current = design.copy()
    for _ in range(ROUNDS):
        thin = too_thin(problem, current)
        if not thin.any():
            break
        added = _discs(problem, current, thin) & ~current & problem.free
        near = binary_dilation((thin | added).reshape(ny, nx), around).ravel()
        current = current | added
        spare = current & problem.free & ~touched & ~near & ~too_thin(problem, current, 2.0)
        excess = int(current.sum()) - problem.max_solid
        grid = np.pad(current.reshape(ny, nx), 1)
        candidates = np.flatnonzero(spare)
        for e in candidates[np.argsort(density[candidates], kind="stable")]:
            if excess <= 0:
                break
            j, i = e // nx + 1, e % nx + 1
            if is_removable(grid[j - 1:j + 2, i - 1:i + 2]):
                grid[j, i] = False
                excess -= 1
        if excess > 0:
            break
        current = grid[1:-1, 1:-1].ravel().copy()
        left = int(too_thin(problem, current).sum())
        if left < fewest:
            best, fewest = current, left
    return best
