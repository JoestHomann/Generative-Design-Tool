"""Generative Design Tool engine: 2D topology optimization with a certified optimality gap."""

from ._version import __version__
from .api import Issue, Result, Validation, optimize, run, validate
from .setup import SetupError

__all__ = ["__version__", "Issue", "Result", "SetupError", "Validation", "optimize", "run",
           "validate"]
