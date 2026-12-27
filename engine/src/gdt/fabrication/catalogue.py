"""The finite list of one-piece parts, with the material and work steps of each.

An outline runs over the full width of the envelope. Its lower and upper edge are straight lines
between ``stations`` evenly spaced positions, at heights that are multiples of the outline step.
The keep-out regions are cut out of it. Material and work follow from the geometry alone."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import shapely
from numpy.typing import NDArray

from ..setup import SetupError
from .setup import FabricationSetup, Stock

FloatArray = NDArray[np.float64]

STITCHED = 0.3  # share of the outline that is welded between two layers
CIRCLE_SEGMENTS = 64
MAX_OUTLINES = 500_000
TOL = 1e-6


@dataclass(frozen=True)
class Option:
    stock: Stock
    layers: int


@dataclass
class Catalogue:
    heights: FloatArray  # (n, 2 * stations): lower edge left to right, then upper edge
    pieces: NDArray[np.object_]  # shapely polygons with the cut-outs
    options: list[Option]
    area: FloatArray  # mm^2 that counts as material
    edge: FloatArray  # mm of cut edge, inner and outer
    outer: FloatArray  # mm of outer edge
    allowed: NDArray[np.bool_]  # (n, options)

    @property
    def size(self) -> int:
        return int(self.allowed.sum())


def keep_out(regions: list[dict[str, Any]]) -> Any:
    """Union of the regions. Circles become polygons that enclose them."""
    shapes = []
    for r in regions:
        if r["shape"] == "rect":
            shapes.append(shapely.box(r["x_mm"], r["y_mm"], r["x_mm"] + r["width_mm"],
                                      r["y_mm"] + r["height_mm"]))
        else:
            angle = 2 * np.pi * np.arange(CIRCLE_SEGMENTS) / CIRCLE_SEGMENTS
            radius = r["r_mm"] / math.cos(math.pi / CIRCLE_SEGMENTS)
            shapes.append(shapely.Polygon(np.stack([r["cx_mm"] + radius * np.cos(angle),
                                                    r["cy_mm"] + radius * np.sin(angle)], axis=1)))
    return shapely.union_all(shapes)


def _load_shapes(raw: dict[str, Any]) -> list[Any]:
    w, h = raw["envelope"]["width_mm"], raw["envelope"]["height_mm"]
    out = []
    for lc in raw["load_cases"]:
        for ld in lc["loads"]:
            if ld["type"] == "point":
                out.append(shapely.Point(ld["x_mm"], ld["y_mm"]))
                continue
            a, b = ld["from_mm"], ld["to_mm"]
            out.append(shapely.LineString({"left": [(0, a), (0, b)], "right": [(w, a), (w, b)],
                                           "bottom": [(a, 0), (b, 0)],
                                           "top": [(a, h), (b, h)]}[ld["edge"]]))
    return out


def build(setup: FabricationSetup) -> Catalogue:
    raw, cat = setup.raw, setup.catalogue
    width, height = float(raw["envelope"]["width_mm"]), float(raw["envelope"]["height_mm"])
    step, stations = float(cat["outline_step_mm"]), int(cat["stations"])
    levels = round(height / step)
    if math.comb(levels + 1, 2) ** stations > MAX_OUTLINES:
        raise SetupError([f"catalogue: more than {MAX_OUTLINES} outlines; use a larger "
                          f"outline_step_mm or fewer stations"])
    spans = list(itertools.combinations(range(levels + 1), 2))
    pick = np.array(list(itertools.product(range(len(spans)), repeat=stations)))
    chosen = np.array(spans, dtype=float)[pick] * step  # (n, stations, 2)
    heights = np.concatenate([chosen[:, :, 0], chosen[:, :, 1]], axis=1)

    x = np.linspace(0, width, stations)
    ring = np.concatenate([np.stack([np.broadcast_to(x, (len(pick), stations)),
                                     chosen[:, :, 0]], axis=2),
                           np.stack([np.broadcast_to(x[::-1], (len(pick), stations)),
                                     chosen[:, ::-1, 1]], axis=2)], axis=1)
    pieces = shapely.polygons(ring)
    empty = keep_out(raw.get("keep_out_regions", []))
    if not shapely.is_empty(empty):
        pieces = shapely.difference(pieces, empty)
    ok = (shapely.get_type_id(pieces) == 3) & ~shapely.is_empty(pieces)
    for shape in _load_shapes(raw):
        if shapely.get_type_id(shape) == 0:
            ok &= shapely.distance(shape, pieces) <= TOL
        else:
            ok &= shapely.length(shapely.difference(shape, pieces)) <= TOL
    for r in raw.get("preserved_regions", []):
        solid = shapely.difference(keep_out([r]), empty)
        ok &= shapely.area(shapely.difference(solid, pieces)) <= TOL * shapely.area(solid)
    if not ok.any():
        raise SetupError(["catalogue: no outline is in one piece and reaches all loads and "
                          "preserved regions; use a smaller outline_step_mm"])
    heights, pieces = heights[ok], pieces[ok]
    outer = shapely.length(shapely.get_exterior_ring(pieces))
    area = shapely.area(pieces)
    if setup.weighting["count_cut_outs"]:
        area = shapely.area(shapely.polygons(shapely.get_exterior_ring(pieces)))

    layered = {"tack", "weld"} <= set(setup.processes)
    options = [Option(s, n) for s in setup.stock for n in range(1, s.max_layers + 1)
               if n * s.thickness <= setup.max_depth + TOL and (n == 1 or layered)]
    tall = heights[:, stations:].max(axis=1) - heights[:, :stations].min(axis=1)
    allowed = np.ones((len(pieces), len(options)), dtype=bool)
    for k, o in enumerate(options):
        if o.stock.sheet:
            long, short = max(o.stock.sheet), min(o.stock.sheet)
            allowed[:, k] = ((np.maximum(tall, width) <= long + TOL)
                             & (np.minimum(tall, width) <= short + TOL))
    if not allowed.any():
        raise SetupError(["stock: no part fits on the available sheets"])
    return Catalogue(heights, pieces, options, area, shapely.length(pieces), outer, allowed)


def quantities(cat: Catalogue, layers: int) -> dict[str, tuple[int, FloatArray]]:
    """Pieces and quantity of each work step for every outline, in the order of the work."""
    seams = layers - 1
    return {"cut": (layers, layers * cat.edge / 1000), "deburr": (layers, layers * cat.edge / 1000),
            "tack": (seams, np.full(cat.edge.size, float(seams))),
            "weld": (seams, seams * STITCHED * cat.outer / 1000)}


def minutes(process: dict[str, Any], pieces: int, quantity: FloatArray) -> FloatArray:
    if pieces == 0:
        return np.zeros(quantity.size)
    out: FloatArray = (process["per_job_min"] + process["per_piece_min"] * pieces
                       + process["per_unit_min"] * quantity)
    return out


def labour_and_mass(setup: FabricationSetup, cat: Catalogue) -> tuple[FloatArray, FloatArray]:
    """Minutes and kg (with offcut allowance) of every outline and option."""
    time = np.zeros((cat.area.size, len(cat.options)))
    mass = np.zeros_like(time)
    for k, o in enumerate(cat.options):
        for key, (pieces, quantity) in quantities(cat, o.layers).items():
            if key in setup.processes:
                time[:, k] += minutes(setup.processes[key], pieces, quantity)
        mass[:, k] = (cat.area * o.layers * o.stock.thickness * 1e-9
                      * o.stock.material.density_kg_m3 * (1 + setup.weighting["offcut_fraction"]))
    return time, mass


def work_steps(setup: FabricationSetup, cat: Catalogue, outline: int,
               option: int) -> list[dict[str, Any]]:
    out = []
    for key, (pieces, quantity) in quantities(cat, cat.options[option].layers).items():
        if pieces and key in setup.processes:
            p = setup.processes[key]
            out.append({"process": key, "name": p["name"], "pieces": pieces,
                        "quantity": float(quantity[outline]), "unit": p["unit"],
                        "minutes": float(minutes(p, pieces, quantity)[outline]),
                        "origin": p["origin"]})
    return out
