"""Entry points of the fabrication mode: search, certificate and output files."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .. import materials
from .. import setup as topology_setup
from .._version import __version__
from . import catalogue, report, search
from .setup import FabricationSetup, parse, plate_setup

TARGET_GAP = 0.05
STRETCH_GAP = 0.02

Progress = Callable[[int, float], None]  # parts tested, cost reached

ASSUMPTIONS = [
    "Flat part loaded in its plane; linear elastic, small deformations.",
    "All layers share every load and support equally. How loads enter the part is not checked.",
    "Layers are stitched together, not counted as one thick plate against buckling.",
    "Stress is read at element centres; at point loads, corners and support ends it depends on "
    "the mesh. Partly filled elements count with their share of material, and stress is read "
    "where at least half of the element is filled.",
    "Buckling is linear, of the perfectly flat plate, without welding distortion.",
    "Not checked: fatigue, weld strength, distortion, bolts and other connections.",
]


@dataclass
class Result:
    certificate: dict[str, Any]
    setup: FabricationSetup


def optimize(source: dict[str, Any] | str | Path, *,
             material_library: str | Path | None = None,
             progress: Progress | None = None) -> Result:
    """Find the cheapest part of the catalogue that meets the requirements.

    Raises SetupError (with every issue found) if the setup is invalid."""
    raw = topology_setup.load(source)
    library = materials.load_library(Path(material_library) if material_library else None)
    setup = parse(raw, library)
    cat = catalogue.build(setup)
    time, mass = catalogue.labour_and_mass(setup, cat)
    price = np.array([o.stock.price for o in cat.options])
    rate = float(setup.weighting["labour_EUR_per_h"]) / 60
    cost = rate * time + price * mass
    finder = search.Search(setup, cat)
    limit = int(setup.catalogue["max_analyses"])
    outcome = finder.run(cost, limit, progress)

    def part(found: tuple[int, int]) -> dict[str, Any]:
        i, k = found
        return {"stock": cat.options[k].stock.id, "layers": cat.options[k].layers,
                "heights_mm": cat.heights[i].tolist(), "minutes": float(time[i, k]),
                "material_kg": float(mass[i, k]), "cost_EUR": float(cost[i, k])}

    cert: dict[str, Any] = {
        "schema": "gdt-certificate", "schema_version": 1, "kind": "fabrication",
        "tool": {"name": "Generative Design Tool", "version": __version__},
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "setup": raw,
        "stock": [{"id": s.id, "name": s.name, "thickness_mm": s.thickness,
                   "price_EUR_per_kg": s.price, "max_layers": s.max_layers,
                   "sheet_mm": list(s.sheet) if s.sheet else None,
                   "material": {
                       "id": s.material.id, "name": s.material.name,
                       "youngs_modulus_MPa": s.material.youngs_modulus_MPa,
                       "poissons_ratio": s.material.poissons_ratio,
                       "density_kg_m3": s.material.density_kg_m3,
                       "allowables": s.material.allowables.to_dict()
                       if s.material.allowables else None,
                       "sources": s.material.sources, "warnings": list(s.material.warnings)}}
                  for s in setup.stock],
        "processes": setup.processes, "requirements": setup.requirements,
        "weighting": setup.weighting,
        "catalogue": {**setup.catalogue, "kind": "one piece", "parts": cat.size,
                      "outlines": len(cat.pieces), "circle_segments": catalogue.CIRCLE_SEGMENTS,
                      "stitched_fraction": catalogue.STITCHED},
        "model": {"assumptions": ASSUMPTIONS, "element_size_mm": raw["element_size_mm"],
                  "smallest_fraction": search.SMALLEST_FRACTION,
                  "stress_fraction": search.STRESS_FRACTION},
    }
    proof: dict[str, Any] = {"cheaper_parts_rejected": outcome.rejected,
                             "analysed_outlines": len(finder.done)}
    cert["proof"] = proof
    if outcome.best is None:
        proof["status"] = "no part found"
        proof["reason"] = ("No part in the catalogue meets the requirements." if outcome.complete
                           else "The analysis limit was reached before a part was found.")
        return Result(cert, setup)

    i, k = outcome.best
    option = cat.options[k]
    allowed = search.strength(setup, option.stock.material)
    checks = finder.values(i, k)
    fine = _finer(setup, option.stock.material.id, cat.pieces[i], option)
    cert["part"] = {**part(outcome.best), "depth_mm": option.layers * option.stock.thickness,
                    "outer_mm": [list(p) for p in cat.pieces[i].exterior.coords[:-1]],
                    "cut_outs_mm": [[list(p) for p in ring.coords[:-1]]
                                    for ring in cat.pieces[i].interiors]}
    cert["work_steps"] = catalogue.work_steps(setup, cat, i, k)
    cert["checks"] = {
        "allowed_stress_MPa": allowed, "required_buckling_factor":
            setup.requirements["factor_of_safety"],
        "max_deflection_mm": setup.requirements["max_deflection_mm"],
        **checks, "stress_at_mm": list(finder.done[i, option.stock.material.id].stress_at),
        "finer_mesh": fine}
    gap = (outcome.value - outcome.lower_bound) / outcome.lower_bound
    proof.update(
        status="certified", cost_EUR=outcome.value, lower_bound_EUR=outcome.lower_bound, gap=gap,
        gap_percent=100 * gap, target={
            "gap_max": TARGET_GAP, "stretch_gap_max": STRETCH_GAP, "met": gap <= TARGET_GAP,
            "stretch_met": gap <= STRETCH_GAP},
        statement=(f"Under the stated rates, this part costs at most {100 * gap:.2f} % more than "
                   f"the cheapest part in the catalogue ({cat.size} parts) that meets the stated "
                   f"requirements on this mesh. Parts outside the catalogue are not covered."))
    cert["alternatives"] = []
    for label, value in (("least labour", time), ("least material", mass)):
        other = finder.run(value, max(1, limit // 3))
        if other.best is not None:
            cert["alternatives"].append({
                "label": label, **part(other.best), "checks": finder.values(*other.best),
                "proven_best": other.complete})
    return Result(cert, setup)


def _finer(setup: FabricationSetup, material: str, piece: Any,
           option: catalogue.Option) -> dict[str, Any]:
    """The chosen part again with half the element size, to show how much the mesh matters."""
    raw = {**setup.raw, "element_size_mm": setup.raw["element_size_mm"] / 2}
    problem = topology_setup.parse(plate_setup(raw), {}, setup.problems[material].material)
    analyser = search.Analyser(setup, problem)
    a = analyser.membrane(piece)
    if a.problem:
        return {"holds": False, "problem": a.problem}
    depth = option.layers * option.stock.thickness
    out = {"stress_MPa": a.stress / depth, "deflection_mm": a.deflection / depth,
           "buckling_factor": analyser.add_buckling(a) * option.layers
           * option.stock.thickness ** 3}
    r = setup.requirements
    holds = (out["stress_MPa"] <= search.strength(setup, option.stock.material)
             and out["buckling_factor"] >= r["factor_of_safety"]
             and (r["max_deflection_mm"] is None or out["deflection_mm"] <= r["max_deflection_mm"]))
    return {"holds": bool(holds), **out}


def run(source: dict[str, Any] | str | Path, out_dir: str | Path, *,
        material_library: str | Path | None = None, progress: Progress | None = None) -> Result:
    """optimize() and write certificate.json, report.md and, if a part was found, part.svg."""
    result = optimize(source, material_library=material_library, progress=progress)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "certificate.json").write_text(
        json.dumps(result.certificate, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(report.markdown(result.certificate), encoding="utf-8")
    if "part" in result.certificate:
        (out / "part.svg").write_text(report.svg(result.certificate), encoding="utf-8")
    return result
