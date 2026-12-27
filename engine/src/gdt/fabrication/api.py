"""Entry points of the fabrication mode: search, certificate and output files."""

from __future__ import annotations

import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from .. import events, materials
from .. import setup as topology_setup
from .._version import __version__
from . import catalogue, report, search, strips
from ..api import Issue, Validation
from .setup import FabricationSetup, Stock, format_issues, parse, plate_setup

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
    "Welded strips: the strips alone carry the loads as tension and compression between joints, "
    "with end welds on both sides sized for them; the whole welded part is then analysed like a "
    "one-piece part, as if the strips were one body.",
    "Not checked: fatigue, weld distortion, heat-affected zones, stitches between layers, bolts "
    "and the connection to other parts.",
]


@dataclass
class Result:
    certificate: dict[str, Any]
    setup: FabricationSetup


def validate(source: dict[str, Any] | str | Path, *,
             material_library: str | Path | None = None) -> Validation:
    """Check a setup without running it. The proof against every shape never applies here."""
    raw = topology_setup.load(source)
    why = "a fabrication result is compared with a catalogue of parts, not with every shape"
    issues, readable = format_issues(raw), False
    if not issues:
        readable = True
        library = materials.load_library(Path(material_library) if material_library else None)
        try:
            parse(raw, library)
        except topology_setup.SetupError as err:
            issues = err.issues
    return Validation([Issue(topology_setup.item_of(m), m) for m in issues], readable, why)


def optimize(source: dict[str, Any] | str | Path, *,
             material_library: str | Path | None = None,
             progress: Progress | None = None,
             listener: events.Listener | None = None) -> Result:
    """Find the cheapest part of the catalogue that meets the requirements.

    Raises SetupError (with every issue found) if the setup is invalid. ``progress`` is called
    with the number of parts (or, for strips, search nodes) done and the cost below which no
    part is left. Raising KeyboardInterrupt from it ends the search early; the result is then
    the best part so far with the gap proven by then. ``listener`` is told about phases."""
    with events.listening(listener):
        return _optimize(source, material_library, progress)


def _optimize(source: dict[str, Any] | str | Path, material_library: str | Path | None,
              progress: Progress | None) -> Result:
    raw = topology_setup.load(source)
    library = materials.load_library(Path(material_library) if material_library else None)
    setup = parse(raw, library)
    kinds = setup.catalogue["kinds"]
    rate = float(setup.weighting["labour_EUR_per_h"]) / 60
    found: list[_Found] = []
    alternatives: list[_Found] = []
    proof: dict[str, Any] = {"cheaper_parts_rejected": {}, "notes": []}
    bounds: list[float] = []
    cat = None
    if "one piece" in kinds:
        try:
            cat = catalogue.build(setup)
        except topology_setup.SetupError as err:
            if "strips" not in kinds:
                raise
            proof["notes"].append("One piece: " + "; ".join(err.issues) + ".")
    if cat is not None:
        events.emit(events.Phase("one-piece parts"))
        bounds.append(_one_piece(setup, cat, rate, progress, proof, found, alternatives))
    if "strips" in kinds:
        events.emit(events.Phase("welded strips"))
        bounds += _strips(setup, rate, progress, proof, found)
    if not bounds:
        raise topology_setup.SetupError(proof["notes"])

    cert = _header(setup, raw, cat)
    cert["proof"] = proof
    if not found:
        proof["status"] = "no part found"
        proof["reason"] = ("No part in the catalogue meets the requirements."
                           if all(math.isinf(b) for b in bounds)
                           else "No part was found. If the catalogue holds one, it costs at least "
                                f"{min(bounds):.4g} EUR.")
        return Result(cert, setup)
    events.emit(events.Phase("finer mesh"))
    best = min(found, key=lambda f: f.part["cost_EUR"])
    cost = best.part["cost_EUR"]
    lower = min(cost, *bounds)
    cert["part"], cert["work_steps"] = best.part, best.steps
    cert["checks"] = {
        "allowed_stress_MPa": search.strength(setup, best.stock.material),
        "required_buckling_factor": setup.requirements["factor_of_safety"],
        "max_deflection_mm": setup.requirements["max_deflection_mm"],
        **best.checks, "finer_mesh": _finer(setup, best)}
    gap = (cost - lower) / lower
    proof.update(
        status="certified", cost_EUR=cost, lower_bound_EUR=lower, gap=gap,
        gap_percent=100 * gap, target={
            "gap_max": TARGET_GAP, "stretch_gap_max": STRETCH_GAP, "met": gap <= TARGET_GAP,
            "stretch_met": gap <= STRETCH_GAP},
        statement=(f"Under the stated rates, this part costs at most {100 * gap:.2f} % more than "
                   f"the cheapest part in the catalogue ({_size(cert['catalogue'])}) that meets "
                   f"the stated requirements on this mesh. Parts outside the catalogue are not "
                   f"covered."))
    for f in found:
        if f is not best:
            f.label = f"best {'welded strips' if f.part['kind'] == 'strips' else 'one piece'}"
            alternatives.insert(0, f)
    cert["alternatives"] = [{"label": f.label, **f.part, "checks": f.checks,
                             "proven_best": f.proven} for f in alternatives]
    return Result(cert, setup)


@dataclass
class _Found:
    label: str
    part: dict[str, Any]
    steps: list[dict[str, Any]]
    checks: dict[str, Any]
    stock: Stock
    proven: bool
    analyse: Callable[[search.Analyser], search.Analysis]


def _one_piece(setup: FabricationSetup, cat: catalogue.Catalogue, rate: float,
               progress: Progress | None, proof: dict[str, Any], found: list[_Found],
               alternatives: list[_Found]) -> float:
    """Search the one-piece parts; returns the lower bound on their cost."""
    time, mass = catalogue.labour_and_mass(setup, cat)
    cost = rate * time + np.array([o.stock.price for o in cat.options]) * mass
    finder = search.Search(setup, cat)
    limit = int(setup.catalogue["max_analyses"])

    def result(label: str, outcome: search.Outcome) -> _Found:
        assert outcome.best is not None
        i, k = outcome.best
        o, piece = cat.options[k], cat.pieces[i]

        def analyse(analyser: search.Analyser) -> search.Analysis:
            fraction = analyser.fill(piece)
            depth = o.layers * o.stock.thickness
            return analyser.analyse(fraction, fraction * depth,
                                    fraction * depth * o.stock.thickness ** 2)

        part = {"kind": "one piece", "stock": o.stock.id, "layers": o.layers,
                "depth_mm": o.layers * o.stock.thickness, "heights_mm": cat.heights[i].tolist(),
                "minutes": float(time[i, k]), "material_kg": float(mass[i, k]),
                "cost_EUR": float(cost[i, k]),
                "outer_mm": [list(p) for p in piece.exterior.coords[:-1]],
                "cut_outs_mm": [[list(p) for p in r.coords[:-1]] for r in piece.interiors]}
        a = finder.done[i, o.stock.material.id]
        return _Found(label, part, catalogue.work_steps(setup, cat, i, k),
                      {**finder.values(i, k), "stress_at_mm": list(a.stress_at)}, o.stock,
                      outcome.complete, analyse)

    outcome = finder.run(cost, limit, progress)
    proof["stopped_early"] = outcome.stopped
    proof["cheaper_parts_rejected"] = outcome.rejected
    proof["analysed_outlines"] = len(finder.done)
    if outcome.best is not None:
        found.append(result("best one piece", outcome))
        others = () if outcome.stopped else (("least labour", time), ("least material", mass))
        for label, value in others:
            other = finder.run(value, max(1, limit // 3))
            if other.best is not None:
                alternatives.append(result(f"{label}, one piece", other))
    return outcome.lower_bound


def _strips(setup: FabricationSetup, rate: float, progress: Progress | None,
            proof: dict[str, Any], found: list[_Found]) -> list[float]:
    """Search the welded parts of every plate; returns the lower bounds on their cost."""
    _, models, notes = strips.candidates(setup)
    proof["notes"] += notes
    proof["strips"] = []
    cutoff = min([f.part["cost_EUR"] for f in found], default=math.inf)
    opt, best, bounds = setup.catalogue["strips"], None, []
    for model in models:
        if not model.strips:
            proof["notes"].append(f"{model.stock.name}: no strip fits between the points.")
            continue
        out = strips.solve(model, strips.analyser(setup, model.stock), rate, cutoff,
                           opt["gap"], opt["max_nodes"], progress)
        proof["stopped_early"] = proof.get("stopped_early", False) or out.stopped
        proof["strips"].append(out.proof)
        bounds.append(out.lower_bound)
        if out.best is None or out.analysis is None:
            continue
        cutoff = min(cutoff, out.cost)
        if best is not None and out.cost >= best.part["cost_EUR"]:
            continue
        steps, a, chosen = model.work_steps(out.best), out.analysis, out.best

        def analyse(finer: search.Analyser, model: strips.Model = model,
                    chosen: list[int] = chosen) -> search.Analysis:
            return finer.analyse(*model.depths(chosen, finer))

        best = _Found("best welded strips", {
            "kind": "strips", "stock": model.stock.id,
            "layers": max(model.strips[k].layers for k in chosen),
            "depth_mm": max(model.strips[k].layers for k in chosen) * model.stock.thickness,
            "minutes": sum(s["minutes"] for s in steps),
            "material_kg": float(model.kg[chosen].sum()), "cost_EUR": out.cost,
            "weld_mm": strips.weld_size(model.stock.thickness),
            "strips": model.describe(chosen)}, steps,
            {"stress_MPa": a.stress, "deflection_mm": a.deflection,
             "buckling_factor": a.buckling, "stress_at_mm": list(a.stress_at)},
            model.stock, out.lower_bound >= out.cost * (1 - 1e-9), analyse)
    if best is not None:
        found.append(best)
    return bounds


def _size(cat: dict[str, Any]) -> str:
    parts = [f"{cat['parts']} parts in one piece"] if cat["parts"] else []
    if "strips" in cat["kinds"]:
        parts.append("all parts welded from its strips")
    return " and ".join(parts)


def _header(setup: FabricationSetup, raw: dict[str, Any],
            cat: catalogue.Catalogue | None) -> dict[str, Any]:
    return {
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
                       "weld_beta": s.material.weld_beta,
                       "allowables": s.material.allowables.to_dict()
                       if s.material.allowables else None,
                       "sources": s.material.sources, "warnings": list(s.material.warnings)}}
                  for s in setup.stock],
        "processes": setup.processes, "requirements": setup.requirements,
        "weighting": setup.weighting,
        "catalogue": {**setup.catalogue, "parts": cat.size if cat else 0,
                      "circle_segments": catalogue.CIRCLE_SEGMENTS,
                      "stitched_fraction": catalogue.STITCHED,
                      "strip_rules": {"min_angle_deg": strips.MIN_ANGLE,
                                      "nominal_side_force": strips.NOMINAL,
                                      "gamma_M2": strips.GAMMA_M2}},
        "model": {"assumptions": ASSUMPTIONS, "element_size_mm": raw["element_size_mm"],
                  "smallest_fraction": search.SMALLEST_FRACTION,
                  "stress_fraction": search.STRESS_FRACTION},
    }


def _finer(setup: FabricationSetup, found: _Found) -> dict[str, Any]:
    """The chosen part again with half the element size, to show how much the mesh matters."""
    if found.part["kind"] == "strips":
        analyser = strips.analyser(setup, found.stock, 2)
    else:
        raw = {**setup.raw, "element_size_mm": setup.raw["element_size_mm"] / 2}
        analyser = search.Analyser(setup, topology_setup.parse(plate_setup(raw), {},
                                                               found.stock.material))
    a = found.analyse(analyser)
    if a.problem:
        return {"holds": False, "problem": a.problem}
    out = {"stress_MPa": a.stress, "deflection_mm": a.deflection,
           "buckling_factor": analyser.add_buckling(a)}
    r = setup.requirements
    holds = (out["stress_MPa"] <= search.strength(setup, found.stock.material)
             and out["buckling_factor"] >= r["factor_of_safety"]
             and (r["max_deflection_mm"] is None or out["deflection_mm"] <= r["max_deflection_mm"]))
    return {"holds": bool(holds), **out}


def run(source: dict[str, Any] | str | Path, out_dir: str | Path, *,
        material_library: str | Path | None = None, progress: Progress | None = None,
        listener: events.Listener | None = None) -> Result:
    """optimize() and write certificate.json, report.md and, if a part was found, part.svg."""
    result = optimize(source, material_library=material_library, progress=progress,
                      listener=listener)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "certificate.json").write_text(
        json.dumps(result.certificate, indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "report.md").write_text(report.markdown(result.certificate), encoding="utf-8")
    if "part" in result.certificate:
        (out / "part.svg").write_text(report.svg(result.certificate), encoding="utf-8")
    return result
