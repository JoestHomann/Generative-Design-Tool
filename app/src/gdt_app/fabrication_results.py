"""What the app says about a part made from plate. Pure functions, like results.py.

The gap here compares the part with a stated catalogue of parts, not with every shape. The words
"in the catalogue" are therefore part of every sentence that holds the number.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from gdt import fabrication
from gdt.fabrication.report import Shape
from gdt.fabrication.report import shapes as part_shapes

from .results import Headline, UnreadableCertificate

Table = list[tuple[str, ...]]

STEPS = {"cut": ("Cut", "m of cut edge"), "deburr": ("Deburr", "m of cut edge"),
         "tack": ("Position, tack", "tacks"), "weld": ("Weld", "m of 3 mm weld")}


@dataclass(frozen=True)
class PlateCertificate:
    data: dict[str, Any]
    shapes: list[Shape]  # empty if no part was found

    @property
    def setup(self) -> dict[str, Any]:
        setup: dict[str, Any] = self.data["setup"]
        return setup

    @property
    def found(self) -> bool:
        return bool(self.data["proof"]["status"] == "certified")


def read(data: dict[str, Any]) -> PlateCertificate:
    """Checks that everything the app shows is there. Whether it is true is the checker's job."""
    issues = fabrication.format_issues(data["setup"])
    if issues:
        raise UnreadableCertificate("The setup in the certificate is not readable: "
                                    + "; ".join(issues))
    cert = PlateCertificate(data, part_shapes(data) if "part" in data else [])
    if cert.found and not cert.shapes:
        raise UnreadableCertificate("The certificate names no part.")
    if any(not math.isfinite(v) for s in cert.shapes for ring in s.rings for p in ring
           for v in p):
        raise UnreadableCertificate("The part has no usable outline.")
    headline(cert)
    for table in (facts, work_steps, cutting_list, alternatives, strength, warnings, sentences):
        table(cert)
    return cert


def headline(cert: PlateCertificate) -> Headline:
    proof = cert.data["proof"]
    if not cert.found:
        return Headline("No part found", "Nothing in the catalogue is known to hold", "bad",
                        str(proof["reason"]))
    gap, limit = float(proof["gap_percent"]), f"{100 * proof['target']['gap_max']:.0f} %"
    title = ("No cheaper part in the catalogue" if gap <= 0.005 else
             f"At most {gap:.2f} % dearer than the cheapest part in the catalogue")
    met = bool(proof["target"]["met"])
    verdict = f"Target of {limit} within the catalogue {'met' if met else 'not met'}"
    return Headline(title, verdict, "good" if met else "warn", _catalogue(cert.data))


def _catalogue(data: dict[str, Any]) -> str:
    cat = data["catalogue"]
    kinds = [f"{int(cat['parts']):,} parts cut in one piece"] if cat["parts"] else []
    if "strips" in cat["kinds"]:
        strips = cat["strips"]
        kinds.append(f"all frames welded from strips on a grid of {strips['columns']} × "
                     f"{strips['rows']} joints")
    return (f"Compared at the stated rates and prices with {' and '.join(kinds)}. Other shapes "
            f"may be cheaper.")


def facts(cert: PlateCertificate) -> list[tuple[str, str]]:
    if not cert.found:
        return []
    part = cert.data["part"]
    stock = next(s for s in cert.data["stock"] if s["id"] == part["stock"])
    pieces = (sum(int(s["layers"]) for s in part["strips"]) if part["kind"] == "strips"
              else int(part["layers"]))
    how = ("welded strips" if part["kind"] == "strips"
           else "piece" if pieces == 1 else "identical layers, stitched together")
    return [("Plate", str(stock["name"])), ("Made of", f"{pieces} {how}"),
            ("Labour", f"{part['minutes']:.1f} min"),
            ("Material", f"{part['material_kg']:.2f} kg with offcut"),
            ("Cost", f"{part['cost_EUR']:.2f} €")]


def work_steps(cert: PlateCertificate) -> Table:
    """Step, quantity, minutes. Steps with rates nobody has confirmed are marked."""
    if not cert.found:
        return []
    out: Table = []
    for s in cert.data["work_steps"]:
        name, unit = STEPS.get(s["process"], (str(s["name"]), str(s["unit"])))
        out.append((name + (" *" if s["origin"] == "assumption" else ""),
                    f"{s['quantity']:.4g} {unit}", f"{s['minutes']:.1f}"))
    return out


def cutting_list(cert: PlateCertificate) -> Table:
    if not cert.found or cert.data["part"]["kind"] != "strips":
        return []
    return [(str(n), str(int(s["layers"])), f"{s['length_mm']:.0f} × {s['width_mm']:g} mm")
            for n, s in enumerate(cert.data["part"]["strips"], 1)]


def alternatives(cert: PlateCertificate) -> Table:
    """Way to build it, minutes, kg and cost, the chosen part first."""
    if not cert.found or not cert.data["alternatives"]:
        return []
    rows = [("This part", cert.data["part"])]
    rows += [(str(a["label"]).capitalize(), a) for a in cert.data["alternatives"]]
    return [(name, f"{p['minutes']:.1f}", f"{p['material_kg']:.2f}", f"{p['cost_EUR']:.2f}")
            for name, p in rows]


def strength(cert: PlateCertificate) -> Table:
    """What, value, value on a mesh twice as fine, limit."""
    if not cert.found:
        return []
    checks = cert.data["checks"]
    finer, limit = checks["finer_mesh"], checks["max_deflection_mm"]

    def row(name: str, key: str, form: str, limit_text: str) -> tuple[str, ...]:
        fine = finer.get(key)
        return (name, format(float(checks[key]), form),
                "–" if fine is None else format(float(fine), form), limit_text)
    return [row("Stress, MPa", "stress_MPa", ".0f", f"≤ {checks['allowed_stress_MPa']:.0f}"),
            row("Buckling factor", "buckling_factor", ".2f",
                f"≥ {checks['required_buckling_factor']:g}"),
            row("Deflection, mm", "deflection_mm", ".2f",
                "no limit" if limit is None else f"≤ {limit:g}")]


def warnings(cert: PlateCertificate) -> list[str]:
    out = []
    if cert.found and not cert.data["checks"]["finer_mesh"]["holds"]:
        out.append("On a mesh twice as fine this part does not meet the requirements. Use "
                   "smaller elements before you rely on it.")
    if cert.data["proof"].get("stopped_early"):
        out.append("The search was stopped early.")
    return out


def sentences(cert: PlateCertificate) -> dict[str, str]:
    """Notes under the tables."""
    if not cert.found:
        return {}
    guessed = any(s["origin"] == "assumption" for s in cert.data["work_steps"])
    out = {"steps": "* Minutes from rough guesses. Enter your own times in the setup."
           if guessed else "",
           "strength": "Not checked: fatigue, distortion from welding, the heat-affected zone "
                       "and the connection to other parts."}
    if cert.data["part"]["kind"] == "strips":
        out["cutting"] = (f"Weld every strip end on both sides with "
                          f"{cert.data['part']['weld_mm']:g} mm fillets. Lengths reach half a "
                          f"width past the joints. Trim them where strips meet.")
    return out
