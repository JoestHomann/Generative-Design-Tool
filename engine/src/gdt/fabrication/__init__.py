"""Fabrication mode: the cheapest part from given stock, in material and labour.

See docs/specs/fabrication-mode.md. This version searches parts cut in one piece from plate, in
one or more identical layers."""

from .api import Result, optimize, run
from .setup import FabricationSetup, parse

__all__ = ["FabricationSetup", "Result", "optimize", "parse", "run"]
