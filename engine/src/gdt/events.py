"""What a run is doing, for whoever watches it (such as the desktop app).

The listener is set for the duration of one run with ``listening``. It gets one of the events
below, must be quick, and cannot influence the result.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray

PhaseName = Literal["optimizing", "proof on the mesh", "stress check", "proof against every shape",
                    "one-piece parts", "welded strips", "finer mesh"]


@dataclass(frozen=True)
class Phase:
    """A new part of the run has started."""

    name: PhaseName


@dataclass(frozen=True)
class Design:
    """The densities the optimizer has just analysed. Read them during the call only."""

    nx: int
    ny: int
    density: NDArray[np.float64]  # element index ey * nx + ex


Event = Phase | Design
Listener = Callable[[Event], None]

_listener: ContextVar[Listener | None] = ContextVar("gdt_listener", default=None)


@contextmanager
def listening(listener: Listener | None) -> Iterator[None]:
    token = _listener.set(listener)
    try:
        yield
    finally:
        _listener.reset(token)


def emit(event: Event) -> None:
    listener = _listener.get()
    if listener is not None:
        listener(event)
