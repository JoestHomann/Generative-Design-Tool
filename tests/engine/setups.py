"""Problem setups used across the engine tests (plain setup-file dictionaries)."""

from __future__ import annotations

import copy
from typing import Any

Setup = dict[str, Any]


def tension_bar(nx: int = 20, ny: int = 4, length: float = 100.0, height: float = 20.0,
                thickness: float = 2.0, force: float = 1000.0) -> Setup:
    """Plate pulled by a uniform traction on its right edge.

    Left edge fixed in x, bottom-left node also fixed in y. Fully solid
    (budget 1.0), so the result is the plain elastic solution.
    """
    return {
        "schema_version": 1,
        "envelope": {"width_mm": length, "height_mm": height, "thickness_mm": thickness},
        "mesh": {"nx": nx, "ny": ny},
        "material": {"id": "al-7075-t6"},
        "material_budget": 1.0,
        "min_member_size_mm": 0.0,
        "preserved_regions": [],
        "keep_out_regions": [],
        "supports": [
            {"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": height, "fix": "x"},
            {"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 0.0, "fix": "y"},
        ],
        "load_cases": [
            {"name": "tension", "weight": 1.0, "loads": [
                {"type": "edge", "edge": "right", "from_mm": 0.0, "to_mm": height,
                 "fx_N": force, "fy_N": 0.0},
            ]},
        ],
    }


def cantilever(nx: int = 40, ny: int = 20, width: float = 80.0, height: float = 40.0,
               budget: float = 0.4, force: float = 1000.0) -> Setup:
    """Left edge clamped, downward point load at the middle of the right edge."""
    return {
        "schema_version": 1,
        "envelope": {"width_mm": width, "height_mm": height, "thickness_mm": 5.0},
        "mesh": {"nx": nx, "ny": ny},
        "material": {"id": "ti-6al-4v"},
        "material_budget": budget,
        "min_member_size_mm": 2.0 * width / nx,
        "preserved_regions": [],
        "keep_out_regions": [],
        "supports": [
            {"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": height, "fix": "xy"},
        ],
        "load_cases": [
            {"name": "tip", "weight": 1.0, "loads": [
                {"type": "point", "x_mm": width, "y_mm": height / 2, "fx_N": 0.0, "fy_N": -force},
            ]},
        ],
    }


def mbb_beam(nx: int = 60, ny: int = 20, budget: float = 0.5) -> Setup:
    """Half MBB beam: symmetry line on the left, roller bottom right, load top left."""
    width, height = 3.0 * nx, 3.0 * ny
    return {
        "schema_version": 1,
        "envelope": {"width_mm": width, "height_mm": height, "thickness_mm": 3.0},
        "mesh": {"nx": nx, "ny": ny},
        "material": {"id": "al-2024-t3"},
        "material_budget": budget,
        "min_member_size_mm": 6.0,
        "preserved_regions": [],
        "keep_out_regions": [],
        "supports": [
            {"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": height, "fix": "x"},
            {"x_mm": width, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 0.0, "fix": "y"},
        ],
        "load_cases": [
            {"name": "centre load", "weight": 1.0, "loads": [
                {"type": "point", "x_mm": 0.0, "y_mm": height, "fx_N": 0.0, "fy_N": -2000.0},
            ]},
        ],
    }


def bracket(nx: int = 60, ny: int = 30, budget: float = 0.35) -> Setup:
    """Wall bracket: two bolt pads on the left (preserved), bolt hole keep-out,
    load pad on the right, two load cases."""
    width, height = 2.0 * nx, 2.0 * ny
    pad = height / 6
    return {
        "schema_version": 1,
        "envelope": {"width_mm": width, "height_mm": height, "thickness_mm": 4.0},
        "mesh": {"nx": nx, "ny": ny},
        "material": {"id": "ti-6al-4v"},
        "material_budget": budget,
        "min_member_size_mm": 4.0,
        "preserved_regions": [
            {"shape": "rect", "x_mm": 0.0, "y_mm": 0.0, "width_mm": pad, "height_mm": pad},
            {"shape": "rect", "x_mm": 0.0, "y_mm": height - pad, "width_mm": pad, "height_mm": pad},
            {"shape": "rect", "x_mm": width - pad, "y_mm": height / 2 - pad / 2,
             "width_mm": pad, "height_mm": pad},
        ],
        "keep_out_regions": [
            {"shape": "circle", "cx_mm": width / 2, "cy_mm": height / 2, "r_mm": height / 8},
        ],
        "supports": [
            {"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": pad, "fix": "xy"},
            {"x_mm": 0.0, "y_mm": height - pad, "width_mm": 0.0, "height_mm": pad, "fix": "xy"},
        ],
        "load_cases": [
            {"name": "down", "weight": 1.0, "loads": [
                {"type": "point", "x_mm": width, "y_mm": height / 2, "fx_N": 0.0, "fy_N": -3000.0},
            ]},
            {"name": "outward", "weight": 0.5, "loads": [
                {"type": "point", "x_mm": width, "y_mm": height / 2, "fx_N": 2000.0, "fy_N": 0.0},
            ]},
        ],
    }


def with_changes(setup: Setup, **changes: Any) -> Setup:
    """Deep copy of a setup with top-level keys replaced."""
    new = copy.deepcopy(setup)
    new.update(changes)
    return new


def rolling_beam(nx: int = 60, ny: int = 20, budget: float = 0.5) -> Setup:
    """Half of a three-point-bending beam with distributed loads: symmetry line on the left,
    a roller pad bottom right and a load pad top left, each a tenth of the height wide."""
    h = 2.0
    pad = max(1, round(ny / 10)) * h
    width, height = nx * h, ny * h
    return {
        "schema_version": 1,
        "envelope": {"width_mm": width, "height_mm": height, "thickness_mm": 4.0},
        "mesh": {"nx": nx, "ny": ny},
        "material": {"id": "al-7075-t6"},
        "material_budget": budget,
        "min_member_size_mm": 2.0 * h,
        "supports": [
            {"x_mm": 0.0, "y_mm": 0.0, "width_mm": 0.0, "height_mm": height, "fix": "x"},
            {"x_mm": width - pad, "y_mm": 0.0, "width_mm": pad, "height_mm": 0.0, "fix": "y"},
        ],
        "load_cases": [{"name": "bending", "weight": 1.0, "loads": [
            {"type": "edge", "edge": "top", "from_mm": 0.0, "to_mm": pad,
             "fx_N": 0.0, "fy_N": -2000.0}]}],
    }


def clamped_shear_panel(nx: int = 40, ny: int = 20, budget: float = 0.5) -> Setup:
    """Clamped left edge, tangential (shear) load spread over the middle of the right edge."""
    s = cantilever(nx=nx, ny=ny, budget=budget)
    s["load_cases"] = [
        {"name": "shear", "weight": 1.0, "loads": [
            {"type": "edge", "edge": "right", "from_mm": 12.0, "to_mm": 28.0,
             "fx_N": 0.0, "fy_N": -1000.0}]},
        {"name": "pull", "weight": 0.5, "loads": [
            {"type": "edge", "edge": "right", "from_mm": 12.0, "to_mm": 28.0,
             "fx_N": 1500.0, "fy_N": 0.0}]}]
    return s


def clamped_panel_on(side: str, budget: float = 0.4) -> Setup:
    """The same panel clamped on one side and sheared on the opposite one, in all four
    orientations (40 x 20 elements, or 20 x 40 when standing)."""
    long, short = 80.0, 40.0
    lying = side in ("left", "right")
    width, height = (long, short) if lying else (short, long)
    s = cantilever(nx=int(width / 2), ny=int(height / 2), width=width, height=height,
                   budget=budget)
    s["min_member_size_mm"] = 4.0
    s["supports"] = [{"x_mm": width if side == "right" else 0.0,
                      "y_mm": height if side == "top" else 0.0,
                      "width_mm": 0.0 if lying else width, "height_mm": height if lying else 0.0,
                      "fix": "xy"}]
    opposite = {"left": "right", "right": "left", "bottom": "top", "top": "bottom"}[side]
    s["load_cases"] = [{"name": "shear", "weight": 1.0, "loads": [
        {"type": "edge", "edge": opposite, "from_mm": 12.0, "to_mm": 28.0,
         "fx_N": 0.0 if lying else 1000.0, "fy_N": -1000.0 if lying else 0.0}]}]
    return s


def bridge(kind: str = "pads", budget: float = 0.5, nx: int = 60, ny: int = 20) -> Setup:
    """Beam 3:1 loaded in the middle of its top edge. ``kind`` is how it is held:
    "pads" (clamped feet at both ends of the lower side), "ends" (both ends clamped) or
    "end and pad" (left end clamped, one foot at the right end of the lower side)."""
    s = cantilever(nx=nx, ny=ny, width=120.0, height=40.0, budget=budget)

    def foot(x: float) -> dict[str, Any]:
        return {"x_mm": x, "y_mm": 0.0, "width_mm": 12.0, "height_mm": 0.0, "fix": "xy"}

    def end(x: float) -> dict[str, Any]:
        return {"x_mm": x, "y_mm": 0.0, "width_mm": 0.0, "height_mm": 40.0, "fix": "xy"}

    s["supports"] = {"pads": [foot(0.0), foot(108.0)], "ends": [end(0.0), end(120.0)],
                     "end and pad": [end(0.0), foot(108.0)]}[kind]
    s["load_cases"] = [{"name": "middle", "weight": 1.0, "loads": [
        {"type": "edge", "edge": "top", "from_mm": 52.0, "to_mm": 68.0,
         "fx_N": 300.0, "fy_N": -1000.0}]}]
    return s
