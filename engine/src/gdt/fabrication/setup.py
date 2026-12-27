"""Fabrication setup files (schema version 2, "mode": "fabrication").

Envelope, regions, supports, loads and materials mean the same as in the topology mode and are
validated by the same code."""

from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import materials as mat
from .. import setup as topology_setup
from ..setup import Problem, SetupError

SCHEMA_VERSION = 2
DATA = Path(__file__).resolve().parent / "data"

_KEYS = {"schema_version": True, "mode": True, "envelope": True, "element_size_mm": True,
         "stock": True, "keep_out_regions": False, "preserved_regions": False, "supports": True,
         "lateral_supports": False, "load_cases": True, "requirements": False,
         "processes": False, "weighting": False, "catalogue": False}
_ENVELOPE = {"width_mm": True, "height_mm": True, "max_depth_mm": True}
_STOCK = {"id": True, "name": False, "material": True, "form": True, "thickness_mm": True,
          "price_EUR_per_kg": True, "max_layers": False, "sheet_mm": False}
_STRIPS: dict[str, Any] = {"columns": 5, "rows": 3, "widths_mm": None, "max_nodes": 200,
                           "gap": 0.02}
_RATES = ("per_job_min", "per_piece_min", "per_unit_min")
_DEFAULTS: dict[str, dict[str, Any]] = {
    "requirements": {"factor_of_safety": 1.5, "fitting_factor": 1.15, "max_deflection_mm": None},
    "weighting": {"labour_EUR_per_h": 60.0, "offcut_fraction": 0.15, "count_cut_outs": False},
    "catalogue": {"outline_step_mm": None, "stations": 2, "max_layers": 3, "min_web_mm": None,
                  "max_analyses": 3000, "kinds": ["one piece", "strips"], "strips": {}},
}


@dataclass(frozen=True)
class Stock:
    id: str
    name: str
    thickness: float
    price: float  # EUR/kg
    max_layers: int
    sheet: tuple[float, float] | None
    material: mat.Material


@dataclass(frozen=True)
class Lateral:
    """Rectangle in which the plate cannot move sideways; ``clamped`` also stops it tilting."""

    x: float
    y: float
    width: float
    height: float
    clamped: bool


@dataclass
class FabricationSetup:
    problems: dict[str, Problem]  # per material id: the plate problem for 1 mm thickness
    stock: list[Stock]
    max_depth: float
    lateral: list[Lateral]
    processes: dict[str, dict[str, Any]]  # only the available ones
    requirements: dict[str, Any]
    weighting: dict[str, Any]
    catalogue: dict[str, Any]
    raw: dict[str, Any]

    @property
    def geometry(self) -> Problem:
        """Any of the plate problems; mesh, regions, supports and loads are the same in all."""
        return next(iter(self.problems.values()))


def defaults() -> dict[str, dict[str, Any]]:
    """What parse() fills in for the optional sections."""
    out = copy.deepcopy(_DEFAULTS)
    out["catalogue"]["strips"] = dict(_STRIPS)
    return out


def default_processes() -> dict[str, dict[str, Any]]:
    with open(DATA / "processes.json", encoding="utf-8") as fh:
        table: dict[str, dict[str, Any]] = json.load(fh)["processes"]
    return table


def stock_library() -> dict[str, dict[str, Any]]:
    """The plates a setup can name by their id."""
    with open(DATA / "stock.json", encoding="utf-8") as fh:
        return {s["id"]: s for s in json.load(fh)["stock"]}


def is_fabrication(raw: Any) -> bool:
    return isinstance(raw, dict) and raw.get("mode") == "fabrication"


def _number(section: dict[str, Any], key: str, name: str, issues: list[str], *,
            zero: bool = False, optional: bool = False) -> None:
    v = section.get(key)
    if v is None and optional:
        return
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0 or (v == 0 and not zero):
        issues.append(f"{name}.{key}: must be a number {'>= 0' if zero else '> 0'}")


def _section(raw: dict[str, Any], name: str, issues: list[str]) -> dict[str, Any]:
    given = raw.get(name, {})
    if not isinstance(given, dict):
        issues.append(f"{name}: must be an object")
        return dict(_DEFAULTS[name])
    issues += [f"{name}.{k}: unknown field" for k in given if k not in _DEFAULTS[name]]
    return {**_DEFAULTS[name], **{k: v for k, v in given.items() if k in _DEFAULTS[name]}}


def format_issues(raw: Any) -> list[str]:
    """Missing or unknown fields and values of the wrong kind, as in the topology mode."""
    issues: list[str] = []
    if not topology_setup._check_keys(raw, _KEYS, "setup", issues):
        return issues
    if raw["schema_version"] != SCHEMA_VERSION:
        return [f"schema_version: a fabrication setup needs {SCHEMA_VERSION}, got "
                f"{raw['schema_version']}"]

    if raw["mode"] != "fabrication":
        return ["mode: must be 'fabrication'"]

    def number(value: Any, name: str) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)) \
                or not math.isfinite(value):
            issues.append(f"{name}: must be a number")

    def numbers(value: Any, name: str) -> None:
        if not isinstance(value, list):
            issues.append(f"{name}: must be a list")
            return
        for i, v in enumerate(value):
            number(v, f"{name}[{i}]")

    if topology_setup._check_keys(raw["envelope"], _ENVELOPE, "envelope", issues):
        for key, v in raw["envelope"].items():
            number(v, f"envelope.{key}")
    number(raw["element_size_mm"], "element_size_mm")
    if not issues and min(raw["element_size_mm"], *raw["envelope"].values()) <= 0:
        issues.append("envelope: lengths and element_size_mm must be > 0")
    if issues:
        return issues
    for section, known in defaults().items():
        given = raw.get(section, {})
        if not topology_setup._check_keys(given, dict.fromkeys(known, False), section, issues):
            continue
        for key, v in given.items():
            name = f"{section}.{key}"
            if key == "count_cut_outs":
                if not isinstance(v, bool):
                    issues.append(f"{name}: must be true or false")
            elif key == "kinds":
                if not isinstance(v, list) or not all(isinstance(k, str) for k in v):
                    issues.append(f"{name}: must be a list of names")
            elif key == "strips":
                if topology_setup._check_keys(v, dict.fromkeys(_STRIPS, False), name, issues):
                    for k, x in v.items():
                        if k == "widths_mm" and x is not None:
                            numbers(x, f"{name}.{k}")
                        elif x is not None:
                            number(x, f"{name}.{k}")
            elif v is not None or known[key] is not None:
                number(v, name)
    if topology_setup._check_keys(raw.get("processes", {}),
                                  dict.fromkeys(default_processes(), False), "processes", issues):
        for key, change in raw.get("processes", {}).items():
            name = f"processes.{key}"
            if topology_setup._check_keys(change, dict.fromkeys(("available", *_RATES), False),
                                          name, issues):
                for k, v in change.items():
                    if k != "available":
                        number(v, f"{name}.{k}")
                    elif not isinstance(v, bool):
                        issues.append(f"{name}.{k}: must be true or false")
    if not isinstance(raw["stock"], list):
        issues.append("stock: must be a list")
    else:
        for i, entry in enumerate(raw["stock"]):
            name = f"stock[{i}]"
            if isinstance(entry, str) or not topology_setup._check_keys(
                    entry, _STOCK, name, issues):
                continue
            for key in ("thickness_mm", "price_EUR_per_kg", "max_layers"):
                if key in entry:
                    number(entry[key], f"{name}.{key}")
            for key in ("id", "name", "form"):
                if not isinstance(entry.get(key, ""), str):
                    issues.append(f"{name}.{key}: must be text")
            if not isinstance(entry["material"], dict):
                issues.append(f"{name}.material: must be an object")
            if entry.get("sheet_mm") is not None:
                numbers(entry["sheet_mm"], f"{name}.sheet_mm")
                if isinstance(entry["sheet_mm"], list) and len(entry["sheet_mm"]) != 2:
                    issues.append(f"{name}.sheet_mm: must be two lengths in mm")
    if not isinstance(raw["load_cases"], list):
        return [*issues, "load_cases: must be a list"]
    return issues + topology_setup.format_issues(plate_setup(raw))


def parse(raw: dict[str, Any], library: dict[str, Any]) -> FabricationSetup:
    """Validate a fabrication setup. Raises SetupError listing all issues."""
    issues: list[str] = []
    topology_setup._check_keys(raw, _KEYS, "setup", issues)
    if issues:
        raise SetupError(issues)
    if raw["schema_version"] != SCHEMA_VERSION:
        raise SetupError([f"schema_version: a fabrication setup needs {SCHEMA_VERSION}, got "
                          f"{raw['schema_version']}"])
    env = raw["envelope"]
    topology_setup._check_keys(env, _ENVELOPE, "envelope", issues)
    if issues:
        raise SetupError(issues)
    for key in ("width_mm", "height_mm", "max_depth_mm"):
        _number(env, key, "envelope", issues)
    _number(raw, "element_size_mm", "setup", issues)
    if issues:
        raise SetupError(issues)
    h = float(raw["element_size_mm"])
    nx, ny = round(env["width_mm"] / h), round(env["height_mm"] / h)
    if (nx < 1 or ny < 1 or abs(nx * h - env["width_mm"]) > 1e-6 * h
            or abs(ny * h - env["height_mm"]) > 1e-6 * h):
        raise SetupError([f"element_size_mm: width and height must be multiples of {h:g} mm"])

    requirements = _section(raw, "requirements", issues)
    for key in ("factor_of_safety", "fitting_factor"):
        _number(requirements, key, "requirements", issues)
        if isinstance(requirements[key], (int, float)) and 0 < requirements[key] < 1:
            issues.append(f"requirements.{key}: must be at least 1")
    _number(requirements, "max_deflection_mm", "requirements", issues, optional=True)
    weighting = _section(raw, "weighting", issues)
    for key in ("labour_EUR_per_h", "offcut_fraction"):
        _number(weighting, key, "weighting", issues, zero=True)
    if not isinstance(weighting["count_cut_outs"], bool):
        issues.append("weighting.count_cut_outs: must be true or false")
    catalogue = _section(raw, "catalogue", issues)
    for key in ("outline_step_mm", "min_web_mm"):
        _number(catalogue, key, "catalogue", issues, optional=True)
    for key in ("max_layers", "max_analyses", "stations"):
        if not isinstance(catalogue[key], int) or catalogue[key] < 1:
            issues.append(f"catalogue.{key}: must be a whole number >= 1")
    if catalogue["stations"] not in (2, 3):
        issues.append("catalogue.stations: must be 2 (straight edges) or 3 (one bend per edge)")
    if catalogue["outline_step_mm"] is None:
        catalogue["outline_step_mm"] = env["height_mm"] / 10
    elif not issues:
        n = round(env["height_mm"] / catalogue["outline_step_mm"])
        if n < 1 or abs(n * catalogue["outline_step_mm"] - env["height_mm"]) > 1e-6:
            issues.append("catalogue.outline_step_mm: the height must be a multiple of it")

    catalogue["strips"] = _strips(catalogue, h, issues)

    processes = _processes(raw.get("processes", {}), issues)
    stock = _stock(raw["stock"], library, catalogue["max_layers"] if not issues else 1, issues)
    lateral = _lateral(raw, issues)
    if issues or not stock:
        raise SetupError(issues or ["stock: at least one entry is required"])
    if catalogue["min_web_mm"] is None:
        catalogue["min_web_mm"] = 2 * max(s.thickness for s in stock)
    if all(s.thickness > env["max_depth_mm"] for s in stock):
        issues.append("envelope.max_depth_mm: every plate is thicker than this")

    problems: dict[str, Problem] = {}
    for s in stock:
        if s.material.id not in problems:
            problems[s.material.id] = topology_setup.parse(plate_setup(raw), {}, s.material)
    if issues:
        raise SetupError(issues)
    return FabricationSetup(problems, stock, float(env["max_depth_mm"]), lateral, processes,
                            requirements, weighting, catalogue, raw)


def _strips(catalogue: dict[str, Any], h: float, issues: list[str]) -> dict[str, Any]:
    kinds = catalogue["kinds"]
    if not isinstance(kinds, list) or not kinds or not set(kinds) <= {"one piece", "strips"}:
        issues.append("catalogue.kinds: must list 'one piece', 'strips' or both")
    given = catalogue["strips"]
    if not isinstance(given, dict):
        issues.append("catalogue.strips: must be an object")
        return dict(_STRIPS)
    issues += [f"catalogue.strips.{k}: unknown field" for k in given if k not in _STRIPS]
    out = {**_STRIPS, **{k: v for k, v in given.items() if k in _STRIPS}}
    for key, least in (("columns", 2), ("rows", 1), ("max_nodes", 1)):
        if not isinstance(out[key], int) or out[key] < least:
            issues.append(f"catalogue.strips.{key}: must be a whole number >= {least}")
    _number(out, "gap", "catalogue.strips", issues, zero=True)
    if out["widths_mm"] is None:
        out["widths_mm"] = [k * h for k in (2, 3, 4, 6)]
    widths = out["widths_mm"]
    if not isinstance(widths, list) or not widths or not all(
            isinstance(w, (int, float)) and w >= 2 * h - 1e-9 for w in widths):
        issues.append(f"catalogue.strips.widths_mm: must be widths of at least two elements "
                      f"({2 * h:g} mm)")
        out["widths_mm"] = [2 * h]
    return out


def plate_setup(raw: dict[str, Any]) -> dict[str, Any]:
    """The geometry, supports and loads as a topology setup for a plate of 1 mm thickness."""
    env, h, requirements = raw["envelope"], raw["element_size_mm"], raw.get("requirements")
    if not isinstance(requirements, dict):  # reported on its own
        requirements = {}
    cases = [{"weight": 1.0, **lc} if isinstance(lc, dict) else lc for lc in raw["load_cases"]]
    return {
        "schema_version": 1,
        "envelope": {"width_mm": env["width_mm"], "height_mm": env["height_mm"],
                     "thickness_mm": 1.0},
        "mesh": {"nx": round(env["width_mm"] / h), "ny": round(env["height_mm"] / h)},
        "material": {"id": "resolved"}, "material_budget": 1.0, "min_member_size_mm": 0.0,
        "preserved_regions": raw.get("preserved_regions", []),
        "keep_out_regions": raw.get("keep_out_regions", []),
        "supports": raw["supports"], "load_cases": cases,
        "settings": {k: requirements.get(k, _DEFAULTS["requirements"][k])
                     for k in ("factor_of_safety", "fitting_factor")},
    }


def _processes(given: Any, issues: list[str]) -> dict[str, dict[str, Any]]:
    table = default_processes()
    if not isinstance(given, dict):
        issues.append("processes: must be an object")
        return table
    for key, change in given.items():
        if key not in table:
            issues.append(f"processes.{key}: unknown process. Known: {', '.join(table)}")
            continue
        if not isinstance(change, dict):
            issues.append(f"processes.{key}: must be an object")
            continue
        for k, v in change.items():
            if k == "available" and isinstance(v, bool):
                table[key]["available"] = v
            elif k in _RATES:
                _number(change, k, f"processes.{key}", issues, zero=True)
                table[key][k] = v
                table[key]["origin"] = "user"
            else:
                issues.append(f"processes.{key}.{k}: unknown field or wrong type")
    available = {k: v for k, v in table.items() if v.pop("available", True)}
    if "cut" not in available:
        issues.append("processes.cut: no part can be made from plate without cutting")
    return available


def _stock(entries: Any, library: dict[str, Any], max_layers: int,
           issues: list[str]) -> list[Stock]:
    known = stock_library()
    if not isinstance(entries, list):
        issues.append("stock: must be a list")
        return []
    out: list[Stock] = []
    for i, entry in enumerate(entries):
        name = f"stock[{i}]"
        if isinstance(entry, str):
            if entry not in known:
                issues.append(f"{name}: unknown stock '{entry}'. Known: {', '.join(known)}")
                continue
            entry = known[entry]
        if not topology_setup._check_keys(
                entry, _STOCK, name, issues):
            continue
        before = len(issues)
        if entry["form"] != "plate":
            issues.append(f"{name}.form: only 'plate' is supported")
        _number(entry, "thickness_mm", name, issues)
        _number(entry, "price_EUR_per_kg", name, issues, zero=True)
        layers = entry.get("max_layers", max_layers)
        if not isinstance(layers, int) or layers < 1:
            issues.append(f"{name}.max_layers: must be a whole number >= 1")
        sheet = entry.get("sheet_mm")
        if sheet is not None and not (isinstance(sheet, list) and len(sheet) == 2 and all(
                isinstance(v, (int, float)) and v > 0 for v in sheet)):
            issues.append(f"{name}.sheet_mm: must be two lengths in mm")
        if any(s.id == entry["id"] for s in out):
            issues.append(f"{name}.id: '{entry['id']}' is listed twice")
        try:
            material = mat.resolve(entry["material"], library)
        except (mat.MaterialError, AttributeError) as exc:
            issues.append(f"{name}.{exc}")
            continue
        if material.allowables is None:
            issues.append(f"{name}.material: '{material.name}' has no strengths, so no part can "
                          f"be shown to hold")
        else:
            limits = _thickness_range(entry["material"], library)
            if len(issues) == before and limits and not (
                    limits[0] <= entry["thickness_mm"] <= limits[1]):
                issues.append(f"{name}.thickness_mm: the strengths of {material.name} hold for "
                              f"{limits[0]:g} to {limits[1]:g} mm")
        if len(issues) > before:
            continue
        if material.id == "custom":  # several custom materials must stay apart
            material = mat.Material(**{**material.__dict__, "id": f"custom:{entry['id']}"})
        out.append(Stock(str(entry["id"]), str(entry.get("name", entry["id"])),
                         float(entry["thickness_mm"]), float(entry["price_EUR_per_kg"]),
                         min(layers, max_layers),
                         (float(sheet[0]), float(sheet[1])) if sheet else None, material))
    return out


def _thickness_range(spec: dict[str, Any], library: dict[str, Any]) -> list[float] | None:
    for m in library["materials"]:
        if m["id"] == spec.get("id") and m.get("strength_minimum"):
            limits: list[float] = m["strength_minimum"]["thickness_mm"]
            return limits
    return None


def _lateral(raw: dict[str, Any], issues: list[str]) -> list[Lateral]:
    """Sideways supports: the in-plane supports, plus ``lateral_supports``. A support fixed in x
    and y counts as clamped sideways, a roller as held, unless ``lateral_supports`` is given."""
    out: list[Lateral] = []
    if "lateral_supports" in raw:
        for i, s in enumerate(raw["lateral_supports"]):
            name = f"lateral_supports[{i}]"
            if not topology_setup._check_keys(s, {"x_mm": True, "y_mm": True, "width_mm": True,
                                                  "height_mm": True, "hold": True}, name, issues):
                continue
            if s["hold"] not in ("held", "clamped"):
                issues.append(f"{name}.hold: must be 'held' or 'clamped'")
                continue
            out.append(Lateral(s["x_mm"], s["y_mm"], s["width_mm"], s["height_mm"],
                               s["hold"] == "clamped"))
        return out
    for s in raw["supports"] if isinstance(raw["supports"], list) else []:
        if isinstance(s, dict) and {"x_mm", "y_mm", "width_mm", "height_mm", "fix"} <= set(s):
            out.append(Lateral(s["x_mm"], s["y_mm"], s["width_mm"], s["height_mm"],
                               s["fix"] == "xy"))
    return out
