"""Fabrication mode: the cheapest part from given stock, in material and labour.

See docs/specs/fabrication-mode.md. This version searches flat parts: cut in one piece from
plate, in one or more identical layers, or welded from straight strips."""

from .api import Result, optimize, run, validate
from .setup import (FabricationSetup, default_processes, defaults, format_issues, is_fabrication,
                    parse, stock_library)

__all__ = ["FabricationSetup", "Result", "default_processes", "defaults", "format_issues",
           "is_fabrication", "optimize", "parse", "run", "stock_library", "validate"]
