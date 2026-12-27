"""Distribution of a material budget (filling.py)."""

from __future__ import annotations

import numpy as np
import pytest

from gdt.filling import fill


def test_budget_is_met_for_very_uneven_rates() -> None:
    rng = np.random.default_rng(0)
    for spread in (0.1, 1.0, 5.0):
        for _ in range(100):
            x, share = rng.random(300), rng.random(300) + 0.01
            rate = x * np.exp(rng.normal(0.0, spread, 300))
            low, high = np.maximum(1e-5, x - 0.3), np.minimum(1.0, x + 0.3)
            room = float(np.sum((low + rng.random() * (high - low)) * share))
            y = fill(rate, low, high, room, share)
            assert float(np.sum(y * share)) == pytest.approx(room, rel=1e-7)
            assert np.all((y >= low) & (y <= high))
            inside = (y > low) & (y < high)
            if inside.any():
                factor = y[inside] / rate[inside]
                assert np.ptp(factor) <= 1e-9 * factor.max()


def test_budget_outside_the_limits() -> None:
    low, high = np.full(4, 0.2), np.full(4, 0.5)
    assert np.array_equal(fill(np.ones(4), low, high, 3.0), high)
    assert np.array_equal(fill(np.ones(4), low, high, 0.1), low)
