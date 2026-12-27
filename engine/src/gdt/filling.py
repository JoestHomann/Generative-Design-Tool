"""Distributes a material budget over elements."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def fill(rate: FloatArray, low: FloatArray, high: FloatArray, room: float,
         share: FloatArray | float = 1.0) -> FloatArray:
    """y = clip(t * rate, low, high) with t chosen so that sum(y * share) = room.

    The sum grows with t and is linear between kinks, so Newton's method needs few steps; a
    bracket makes it safe. Without a solution y is ``low`` or ``high``."""
    if float(np.sum(high * share)) <= room:
        return high
    if float(np.sum(low * share)) >= room:
        return low
    below, above = 0.0, np.inf
    t = room / float(np.sum(rate * share))
    y = high
    for _ in range(100):
        wanted = t * rate
        y = np.clip(wanted, low, high)
        excess = float(np.sum(y * share)) - room
        if abs(excess) <= 1e-9 * room:
            break
        below, above = (below, t) if excess > 0 else (t, above)
        growth = float(np.sum((rate * share)[(wanted > low) & (wanted < high)]))
        t = t - excess / growth if growth > 0 else np.inf
        if not below < t < above:
            t = (below + above) / 2 if np.isfinite(above) else 2 * below
        if np.isfinite(above) and above - below <= 1e-14 * above:
            break
    return y
