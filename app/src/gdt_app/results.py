"""What the app says about a certificate. Pure functions, so that the wording can be tested.

The proof against every shape and the proof on the mesh are different claims. The gap of one is
never shown under the name of the other.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from numpy.typing import NDArray

from gdt import setup as engine_setup

if TYPE_CHECKING:
    from .fabrication_results import PlateCertificate

Tone = Literal["good", "warn", "bad"]


class UnreadableCertificate(ValueError):
    pass


@dataclass(frozen=True)
class Headline:
    title: str
    verdict: str
    tone: Tone
    detail: str


@dataclass(frozen=True)
class Certificate:
    data: dict[str, Any]
    design: NDArray[np.bool_]  # shape (ny, nx), bottom row first

    @property
    def setup(self) -> dict[str, Any]:
        setup: dict[str, Any] = self.data["setup"]
        return setup


def read(data: Any) -> Certificate | PlateCertificate:
    """Checks that everything the app shows is there. Whether it is true is the checker's job."""
    try:
        if data["schema"] != "gdt-certificate":
            raise UnreadableCertificate("This file is not a certificate of this tool.")
        if data.get("kind") == "fabrication":
            from . import fabrication_results  # it needs the classes above
            return fabrication_results.read(data)
        if "kind" in data:  # its gap would mean something else than the wording below
            raise UnreadableCertificate(f"This version cannot show certificates of the kind "
                                        f"'{data['kind']}'.")
        issues = engine_setup.format_issues(data["setup"])
        if issues:
            raise UnreadableCertificate("The setup in the certificate is not readable: "
                                        + "; ".join(issues))
        nx, ny = int(data["model"]["nx"]), int(data["model"]["ny"])
        packed = np.frombuffer(base64.b64decode(data["design"]["data"]), dtype=np.uint8)
        if min(nx, ny) < 1 or packed.size != (nx * ny + 7) // 8:
            raise UnreadableCertificate("The design does not fit its mesh.")
        design = np.unpackbits(packed, count=nx * ny).astype(bool).reshape(ny, nx)
        cert = Certificate(data, design)
        headline(cert)
        mesh_claim(cert)
        facts(cert)
        stress_rows(cert)
    except UnreadableCertificate:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, StopIteration,
            ArithmeticError) as err:
        raise UnreadableCertificate(f"The certificate is incomplete or damaged ({err!r}).") from err
    return cert


def _verdict(proof: dict[str, Any]) -> tuple[str, Tone]:
    limit = f"{100 * proof['target']['gap_max']:.0f} %"
    return (f"Target of {limit} met", "good") if proof["target"]["met"] else (
        f"Target of {limit} not met", "warn")


def headline(cert: Certificate) -> Headline:
    """The main claim: how far the part is from the best possible shape."""
    bounds = cert.data["bounds"]
    if bounds["status"] == "infeasible":
        return Headline("No usable part", "The design breaks a constraint", "bad",
                        "; ".join(bounds["issues"]))
    shape = cert.data.get("shape_bounds") or {"status": "not in this certificate"}
    if shape["status"] == "certified":
        verdict, tone = _verdict(shape)
        return Headline(f"At most {shape['gap_percent']:.2f} % from the best possible shape",
                        verdict, tone, "Proven against every shape that fits the envelope, the "
                        "regions and the material budget.")
    reason = shape.get("reason") or "; ".join(shape.get("issues", [])) or shape["status"]
    return Headline("No proof against every shape", "Target cannot be judged", "warn",
                    f"Why: {reason}.")


def mesh_claim(cert: Certificate) -> str:
    """The weaker claim, worded so that it cannot be taken for the main one."""
    bounds = cert.data["bounds"]
    if bounds["status"] == "certified":
        return (f"Weaker claim, only against designs on this mesh: at most "
                f"{bounds['gap_percent']:.2f} % from the best.")
    if bounds["status"] == "infeasible":
        return ""
    return f"No bound on this mesh either: {bounds.get('reason', bounds['status'])}."


def facts(cert: Certificate) -> list[tuple[str, str]]:
    data = cert.data
    design, shape, bounds = data["design"], data.get("shape_bounds") or {}, data["bounds"]
    rows = [("Material", str(data["material"]["name"])),
            ("Mass", f"{1000 * design['mass_kg']:,.4g} g"),
            ("Material used", f"{100 * design['volume_fraction']:.1f} % of the envelope, "
                              f"{100 * data['setup']['material_budget']:g} % allowed")]
    if shape.get("status") == "certified":
        rows += [("Compliance, at most", f"{shape['upper_bound_adjusted_Nmm']:.6g} N mm"),
                 ("Best possible, at least", f"{shape['lower_bound_adjusted_Nmm']:.6g} N mm")]
    elif "upper_bound_Nmm" in bounds:
        rows.append(("Compliance on the mesh", f"{bounds['upper_bound_Nmm']:.6g} N mm"))
        if "lower_bound_adjusted_Nmm" in bounds:
            rows.append(("Best on the mesh, at least",
                         f"{bounds['lower_bound_adjusted_Nmm']:.6g} N mm"))
    rows.append(("Mesh", f"{data['model']['nx']} × {data['model']['ny']} elements"))
    if data.get("optimizer"):
        stopped = ", stopped early" if data["optimizer"]["interrupted"] else ""
        rows.append(("Iterations", f"{data['optimizer']['iterations']}{stopped}"))
    return rows


@dataclass(frozen=True)
class StressRow:
    load_case: str
    stress: str
    yield_margin: str
    ultimate_margin: str
    fails: bool


def _margin(value: float | None) -> str:
    if value is None:
        return "–"
    return f"{value:+.2f}" + (" too weak" if value < 0 else "")


def stress_rows(cert: Certificate) -> list[StressRow]:
    check = cert.data.get("stress_check")
    if not check:
        return []
    return [StressRow(str(c["name"]), f"{c['max_von_mises_at_limit_load_MPa']:.0f} MPa",
                      _margin(c.get("ms_yield")), _margin(c.get("ms_ultimate")),
                      min(c.get("ms_yield", 0.0), c.get("ms_ultimate", 0.0)) < 0)
            for c in check["load_cases"]]


def stress_notes(cert: Certificate) -> list[str]:
    check = cert.data.get("stress_check")
    return [str(w) for w in check["warnings"]] if check else []
