"""Builds the certificate: everything needed to re-check the claims from one file."""

from __future__ import annotations

import base64
import datetime as dt
import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ._version import __version__ as _version
from . import (bounds, events, faded_bound, fem, linsolve, members, section_force, setup,
               shape_bounds, topology)
from .binarize import Binary
from .optimizer import OptimizerResult
from .setup import Problem

SCHEMA_VERSION = 1
TARGET_GAP = 0.05
STRETCH_GAP = 0.02
HALVED_ELEMENTS = 5_200_000        # largest mesh for the proof fields
TWICE_HALVED_ELEMENTS = 400_000
ENCODING = "float64 little-endian, bytes grouped by significance, zlib, base64"
SHAPE_MARGIN = 1e-7  # relative floating-point margin of the shape-independent bounds
# Relative floating-point margin of the bounds on the mesh. Two solvers differ by up to 1e-8 in
# compliance on meshes with 300 000 elements, although their residuals are far smaller.
MIN_MARGIN = 1e-7
RESIDUAL_FACTOR = 10.0

ASSUMPTIONS = [
    "2D plane stress, linear elastic, isotropic material, small deformations",
    "structured mesh of square bilinear (Q4) elements, 2x2 Gauss integration",
    "empty elements have zero stiffness; the bound holds for every binary design on this mesh "
    "with the stated supports, load cases and material budget",
    "loads are limit loads; the stress check (not certified) scales them to ultimate loads",
]


def encode_design(design: NDArray[np.bool_]) -> str:
    return base64.b64encode(np.packbits(design.astype(np.uint8)).tobytes()).decode("ascii")


def encode_floats(x: NDArray[np.float64]) -> str:
    return base64.b64encode(x.astype("<f8").tobytes()).decode("ascii")


def build(problem: Problem, model: fem.Model, binary: Binary,
          opt: OptimizerResult | None) -> dict[str, Any]:
    from . import stress  # local import keeps module dependencies one-directional

    design = binary.design
    n_solid = int(design.sum())
    h = problem.h
    mass = n_solid * h * h * problem.thickness * 1e-9 * problem.material.density_kg_m3
    cert: dict[str, Any] = {
        "schema": "gdt-certificate",
        "schema_version": SCHEMA_VERSION,
        "tool": {"name": "gdt-engine", "version": _version},
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "setup": problem.raw,
        "material": _material(problem),
        "model": {
            "assumptions": ASSUMPTIONS,
            "nx": problem.nx, "ny": problem.ny, "element_size_mm": h,
            "element_order": "index = ey * nx + ex, ey = 0 is the bottom row",
            "node_order": "index = j * (nx + 1) + i; dofs 2k (x), 2k + 1 (y)",
        },
        "design": {
            "encoding": "numpy.packbits of the element array (big-endian bit order), base64",
            "data": encode_design(design),
            "solid_elements": n_solid,
            "max_solid_elements": problem.max_solid,
            "volume_fraction": n_solid / problem.n_elements,
            "mass_kg": mass,
            "removed_islands": binary.removed_islands,
            "min_member_size_mm": problem.min_member_size,
            "share_below_min_member_size": float(
                members.too_thin(problem, design).sum() / max(n_solid, 1)),
        },
        "optimizer": None if opt is None else {
            "method": "SIMP (penalty raised from 1 to 3), density filter, Heaviside "
                      "projection, Optimality Criteria",
            "iterations": opt.iterations, "converged": opt.converged,
            "interrupted": opt.interrupted, "kkt_residual": opt.kkt_residual,
            "final_continuous_compliance_Nmm": opt.compliance,
        },
        "numerics": {
            "precision": "IEEE 754 binary64 (double precision)",
            "linear_solver": linsolve.NAME,
        },
    }
    if not binary.feasible:
        cert["bounds"] = {"status": "infeasible", "issues": binary.issues}
        cert["shape_bounds"] = {"status": "infeasible", "issues": binary.issues}
        cert["stress_check"] = None
        return cert

    events.emit(events.Phase("proof on the mesh"))
    sol = model.solve(design.astype(float) * problem.material.youngs_modulus_MPa)
    ub = model.compliance(sol)
    lb = bounds.lower_bound(problem, model)
    worst_residual = max(sol.max_relative_residual, lb.max_relative_residual)
    margin = max(MIN_MARGIN, RESIDUAL_FACTOR * worst_residual)
    cert["numerics"].update({
        "upper_bound_relative_residual": sol.max_relative_residual,
        "lower_bound_relative_residual": lb.max_relative_residual,
        "relative_margin": margin,
        "margin_rule": f"max({MIN_MARGIN:g}, {RESIDUAL_FACTOR:g} x worst relative residual), "
                       "added to the upper bound and subtracted from the lower bound",
    })
    cert["relaxed_design"] = {
        **({"encoding": ENCODING,
            "displacements": [encode_compressed(_rounded(u)) for u in lb.displacements]} if lb.taken_over
           else {"encoding": "float64 little-endian, base64",
                 "data": encode_floats(lb.relaxed_design)}),
        "relaxed_compliance_Nmm": lb.relaxed_compliance,
        "iterations": lb.iterations,
    }
    if worst_residual > fem.MAX_RELATIVE_RESIDUAL:
        cert["bounds"] = {"status": "no bound established", "upper_bound_Nmm": ub,
                          "reason": f"a linear solve reached only a relative residual of "
                                    f"{worst_residual:.1e}; at most "
                                    f"{fem.MAX_RELATIVE_RESIDUAL:.0e} is required"}
    elif not np.isfinite(lb.value) or lb.value <= 0:
        cert["bounds"] = {"status": "no bound established", "upper_bound_Nmm": ub,
                          "reason": "the relaxed problem gave no positive lower bound"}
    else:
        ub_adj = ub * (1 + margin)
        lb_adj = lb.value * (1 - margin)
        gap = (ub_adj - lb_adj) / lb_adj
        cert["bounds"] = {
            "status": "certified",
            "upper_bound_Nmm": ub, "lower_bound_Nmm": lb.value,
            "upper_bound_adjusted_Nmm": ub_adj, "lower_bound_adjusted_Nmm": lb_adj,
            "gap": gap, "gap_percent": 100 * gap,
            "target": {"gap_max": TARGET_GAP, "met": bool(gap <= TARGET_GAP),
                       "stretch_gap_max": STRETCH_GAP, "stretch_met": bool(gap <= STRETCH_GAP)},
            "statement": (f"No binary design on this {problem.nx} x {problem.ny} mesh with these "
                          f"supports, load cases and material budget has a compliance below "
                          f"{lb_adj:.6g} N mm; this design's compliance is {ub:.6g} N mm, "
                          f"at most {100 * gap:.2f} % above the best possible."),
        }
    events.emit(events.Phase("stress check"))
    cert["stress_check"] = stress.check(problem, model, design, sol)
    model.release()
    events.emit(events.Phase("proof against every shape"))
    cert["shape_bounds"] = _shape_bounds(problem, design)
    return cert


def encode_compressed(x: NDArray[np.float64]) -> str:
    """Bytes of equal significance are stored together, which compresses far better."""
    planes = np.frombuffer(x.astype("<f8").tobytes(), dtype=np.uint8).reshape(-1, 8).T
    return base64.b64encode(zlib.compress(planes.tobytes(), 6)).decode("ascii")


def _rounded(x: NDArray[np.float64]) -> NDArray[np.float64]:
    """To 9 digits, for fields that may be chosen freely: short numbers compress well."""
    mantissa, exponent = np.frexp(x)
    out: NDArray[np.float64] = np.ldexp(np.round(mantissa * 2.0 ** 30) / 2.0 ** 30, exponent)
    return out


def _halvings(n_elements: int) -> int:
    """How often the elements are halved for the proof fields."""
    if n_elements * 16 <= TWICE_HALVED_ELEMENTS:
        return 2
    return 1 if n_elements * 4 <= HALVED_ELEMENTS else 0


def _faded_fields(bound: faded_bound.FadedBound, names: list[str]) -> dict[str, Any]:
    return {"method": "translation", "level": bound.level, "left_side": bound.stretch.side,
            "frame": "mirrored or transposed so that the side named above is on the left",
            "first_column": bound.stretch.first, "last_column": bound.stretch.last,
            "free_end": bound.stretch.free_end, "rollers": bound.stretch.rollers,
            "translation": encode_compressed(bound.fade.entries),
            "scales": bound.fade.scales.tolist(),
            "reference": encode_compressed(_rounded(bound.reference)),
            "load_cases": [{"name": name, "displacement": encode_compressed(u)}
                           for name, u in zip(names, bound.displacements)]}


def _force_fields(bound: section_force.ForceBound, names: list[str], columns: int
                  ) -> dict[str, Any]:
    """The proof for every section force: one block of fields per point and per limit."""
    def block(f: section_force.Fields) -> dict[str, Any]:
        return {"coarsening": columns // f.columns, "jump": f.condition.jump.tolist(),
                "level": f.level, "reference": encode_compressed(f.reference),
                "load_cases": [{"name": name, "displacement": encode_compressed(u)}
                               for name, u in zip(names, f.displacements)]}
    return {"method": "translation for every section force", "left_side": bound.stretch.side,
            "frame": "mirrored or transposed so that the side named above is on the left",
            "first_column": bound.stretch.first, "last_column": bound.stretch.last,
            "translation": encode_compressed(bound.fade.entries),
            "scales": bound.fade.scales.tolist(),
            "points": [{"force": f.condition.values.tolist(), **block(f)} for f in bound.points],
            "cells": bound.cells,
            "outside": [{"component": k, "side": side,
                         "limit": side * float(f.condition.values[0]), **block(f)}
                        for k, side, f in bound.outside]}


def _shape_bounds(problem: Problem, design: NDArray[np.bool_]) -> dict[str, Any]:
    """The mesh-independent proof (see shape_bounds.py) with the fields that establish it."""
    if topology.corner_contacts(design, problem.nx, problem.ny).any():
        return {"status": "not applicable",
                "reason": "parts of the design touch only at a point; refine the mesh"}
    nu = problem.material.poissons_ratio
    scale = problem.material.youngs_modulus_MPa * problem.thickness
    halvings = _halvings(problem.n_elements)
    fine, fine_design = problem, design
    try:
        cases = shape_bounds.boundary(problem)
        airy = [shape_bounds.equilibrated_airy(problem, design, edges, nu) for edges in cases]
        for _ in range(halvings):
            fine_design = np.repeat(np.repeat(fine_design.reshape(fine.ny, fine.nx), 2, axis=0),
                                    2, axis=1).ravel()
            fine = setup.finer(fine)
            airy = [shape_bounds.refined_airy(fine, fine_design, edges, nu, phi)
                    for edges, phi in zip(shape_bounds.boundary(fine), airy)]
    except shape_bounds.NotApplicable as exc:
        return {"status": "not applicable", "reason": str(exc)}
    except RuntimeError as exc:
        return {"status": "no bound established", "reason": str(exc)}
    ub = sum(lc.weight * shape_bounds.airy_energy(fine, fine_design, phi, nu)
             for lc, phi in zip(problem.load_cases, airy)) / scale
    encoded = [encode_compressed(phi) for phi in airy]
    del airy
    nus, plain = shape_bounds.constant_translations(problem)
    low = shape_bounds.best_bound(problem, cases, nus, halvings)
    if low is None:
        return {"status": "no bound established", "reason": "no lower bound found"}
    names = [lc.name for lc in problem.load_cases]
    if isinstance(low, section_force.ForceBound):
        for f in [*low.points, *(f for _, _, f in low.outside)]:
            f.displacements = [_rounded(u) for u in f.displacements]
        fields = _force_fields(low, names, fine.nx if low.stretch.side in ("left", "right")
                               else fine.ny)
    else:
        low.displacements = [_rounded(u) for u in low.displacements]
        fields = _faded_fields(low, names)
    lb = low.value / scale
    if not (np.isfinite(lb) and np.isfinite(ub) and lb > 0):
        return {"status": "no bound established", "reason": "no positive lower bound found"}
    ub_adj, lb_adj = ub * (1 + SHAPE_MARGIN), lb * (1 - SHAPE_MARGIN)
    gap = (ub_adj - lb_adj) / lb_adj
    return {
        "status": "certified",
        "upper_bound_Nmm": ub, "lower_bound_Nmm": lb,
        "untranslated_bound_on_a_coarse_mesh_Nmm": plain / scale,
        "upper_bound_adjusted_Nmm": ub_adj, "lower_bound_adjusted_Nmm": lb_adj,
        "relative_margin": SHAPE_MARGIN, "gap": gap, "gap_percent": 100 * gap,
        "target": {"gap_max": TARGET_GAP, "met": bool(gap <= TARGET_GAP),
                   "stretch_gap_max": STRETCH_GAP, "stretch_met": bool(gap <= STRETCH_GAP)},
        "encoding": ENCODING,
        "refinement": 2 ** halvings,
        **fields,
        "airy": encoded,
        "statement": (f"No shape of any kind inside the envelope that respects the preserved and "
                      f"keep-out regions and uses at most {100 * problem.budget:g} % of the "
                      f"envelope has a compliance below {lb_adj:.6g} N mm. This design's exact "
                      f"compliance is at most {ub_adj:.6g} N mm, so it is at most "
                      f"{100 * gap:.2f} % above the best possible."),
    }


def _material(problem: Problem) -> dict[str, Any]:
    m = problem.material
    a = m.allowables
    return {
        "id": m.id, "name": m.name,
        "youngs_modulus_MPa": m.youngs_modulus_MPa, "poissons_ratio": m.poissons_ratio,
        "density_kg_m3": m.density_kg_m3,
        "allowables": None if a is None else a.to_dict(),
        "sources": m.sources, "warnings": list(m.warnings),
    }
