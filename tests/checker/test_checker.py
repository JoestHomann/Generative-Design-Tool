"""The standalone checker re-verifies a certificate from the file alone."""

from __future__ import annotations

import ast
import base64
import copy
import json
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pytest

import gdt
import gdt_check
from gdt import section_force

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from setups import (bracket, bridge, cantilever, clamped_panel_on, clamped_shear_panel,  # noqa: E402
                    rolling_beam, tension_bar)

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def certificates() -> dict[str, dict[str, Any]]:
    out = {}
    for name, setup in {"cantilever": cantilever(nx=24, ny=12),
                        "bracket": bracket(nx=36, ny=18),
                        "full budget": tension_bar()}.items():
        # round-trip through JSON: the checker sees exactly what is written to disk
        out[name] = json.loads(json.dumps(gdt.optimize(setup).certificate))
    return out


@pytest.mark.parametrize("name", ["cantilever", "bracket", "full budget"])
def test_engine_certificates_pass(certificates: dict[str, dict[str, Any]], name: str) -> None:
    report = gdt_check.check(certificates[name])
    assert report.passed, report.summary()
    assert {c.name for c in report.checks} >= {
        "material budget", "preserved regions", "keep-out regions", "load path",
        "upper bound", "lower bound", "gap"}


def flip_first_solid_element(c: dict[str, Any]) -> None:
    bits = np.unpackbits(np.frombuffer(base64.b64decode(c["design"]["data"]), dtype=np.uint8))
    bits[int(np.flatnonzero(bits)[0])] ^= 1
    c["design"]["data"] = base64.b64encode(np.packbits(bits).tobytes()).decode()


def perturb_relaxed_design(c: dict[str, Any]) -> None:
    x = np.frombuffer(base64.b64decode(c["relaxed_design"]["data"]), dtype="<f8").copy()
    x[np.argmax(x)] *= 0.5
    c["relaxed_design"]["data"] = base64.b64encode(x.astype("<f8").tobytes()).decode()


def scale(path: list[str], factor: float) -> Callable[[dict[str, Any]], None]:
    def apply(c: dict[str, Any]) -> None:
        obj = c
        for key in path[:-1]:
            obj = obj[key]
        obj[path[-1]] *= factor
    return apply


def change_load(c: dict[str, Any]) -> None:
    c["setup"]["load_cases"][0]["loads"][0]["fy_N"] *= 1.5


def shrink_budget(c: dict[str, Any]) -> None:
    c["setup"]["material_budget"] *= 0.9


def swap_material_id(c: dict[str, Any]) -> None:
    c["setup"]["material"]["id"] = "al-7075-t6"


def halve_mass(c: dict[str, Any]) -> None:
    c["design"]["mass_kg"] *= 0.5


def drop_lower_bound(c: dict[str, Any]) -> None:
    del c["bounds"]["lower_bound_Nmm"]


TAMPERING = {
    "claim off by more than the margin": (scale(["bounds", "upper_bound_Nmm"], 1 - 5e-7),
                                         {"gap"}),
    "flipped design element": (flip_first_solid_element, {"upper bound", "material budget",
                                                           "preserved regions", "load path"}),
    "upper bound lowered": (scale(["bounds", "upper_bound_Nmm"], 0.99), {"upper bound"}),
    "lower bound raised": (scale(["bounds", "lower_bound_Nmm"], 1.01), {"lower bound"}),
    "gap shrunk": (scale(["bounds", "gap"], 0.5), {"gap"}),
    "relaxed design perturbed": (perturb_relaxed_design, {"lower bound"}),
    "load changed": (change_load, {"upper bound"}),
    "budget shrunk": (shrink_budget, {"material budget", "lower bound"}),
    "field removed": (drop_lower_bound, {"schema"}),
    "material id swapped": (swap_material_id, {"material"}),
    "mass halved": (halve_mass, {"design summary"}),
}


@pytest.mark.parametrize("tamper", sorted(TAMPERING))
def test_tampered_certificate_fails_with_the_matching_check(
        certificates: dict[str, dict[str, Any]], tamper: str) -> None:
    apply, expected = TAMPERING[tamper]
    cert = copy.deepcopy(certificates["bracket"])
    apply(cert)
    report = gdt_check.check(cert)
    assert not report.passed
    failed = {c.name for c in report.checks if not c.passed}
    assert failed & expected, f"{tamper}: failed checks {failed}, expected one of {expected}"


def test_checker_never_imports_the_engine() -> None:
    for source in (REPO / "checker" / "src").rglob("*.py"):
        tree = ast.parse(source.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                names = [node.module]
            assert not any(n == "gdt" or n.startswith("gdt.") for n in names), source


def run_checker_cli(path: Path) -> subprocess.CompletedProcess[str]:
    # only the checker on the path: proves it runs without the engine installed
    env = {"PYTHONPATH": str(REPO / "checker" / "src")}
    return subprocess.run([sys.executable, "-m", "gdt_check", str(path)], capture_output=True,
                          text=True, env=env)


def test_command_line_verdict_and_exit_code(certificates: dict[str, dict[str, Any]],
                                            tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps(certificates["cantilever"]))
    done = run_checker_cli(good)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "PASS" in done.stdout

    bad_cert = copy.deepcopy(certificates["cantilever"])
    bad_cert["bounds"]["upper_bound_Nmm"] *= 0.9
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(bad_cert))
    done = run_checker_cli(bad)
    assert done.returncode == 1
    assert "FAIL" in done.stdout and "upper bound" in done.stdout


def test_material_values_are_checked_against_a_library(
        certificates: dict[str, dict[str, Any]]) -> None:
    """A forger who doubles E and halves every bound keeps the certificate self-consistent;
    only the material library can expose it."""
    cert = copy.deepcopy(certificates["bracket"])
    cert["material"]["youngs_modulus_MPa"] *= 2
    for key in ("upper_bound_Nmm", "lower_bound_Nmm", "upper_bound_adjusted_Nmm",
                "lower_bound_adjusted_Nmm"):
        cert["bounds"][key] /= 2
    cert["relaxed_design"]["relaxed_compliance_Nmm"] /= 2
    library = REPO / "data" / "materials.json"
    report = gdt_check.check(cert, material_library=library)
    assert not report.passed
    assert "material" in {c.name for c in report.checks if not c.passed}
    assert gdt_check.check(certificates["bracket"], material_library=library).passed


def test_report_says_when_material_values_were_not_verified(
        certificates: dict[str, dict[str, Any]]) -> None:
    report = gdt_check.check(certificates["bracket"])
    material = next(c for c in report.checks if c.name == "material")
    assert "not verified" in material.detail


@pytest.fixture(scope="module")
def shape_certificates() -> dict[str, dict[str, Any]]:
    return {name: json.loads(json.dumps(gdt.optimize(setup).certificate)) for name, setup in {
        "rollers": rolling_beam(nx=36, ny=12), "clamped": clamped_shear_panel(nx=40, ny=20),
        "oblique load": oblique_beam(36, 12), "clamped top": clamped_panel_on("top"),
        "clamped right": clamped_panel_on("right")}.items()}


def oblique_beam(nx: int, ny: int) -> dict[str, Any]:
    """Vertical and horizontal load together, so the determinant integral is not zero."""
    s = rolling_beam(nx=nx, ny=ny)
    s["load_cases"][0]["loads"].append(
        {"type": "edge", "edge": "right", "from_mm": 12.0, "to_mm": 20.0,
         "fx_N": 1500.0, "fy_N": 700.0})
    return s


@pytest.mark.parametrize("name", ["rollers", "clamped", "oblique load", "clamped top",
                                  "clamped right"])
def test_shape_proofs_pass(shape_certificates: dict[str, dict[str, Any]], name: str) -> None:
    cert = shape_certificates[name]
    assert cert["shape_bounds"]["status"] == "certified", cert["shape_bounds"]
    report = gdt_check.check(cert)
    assert report.passed, report.summary()
    assert "shape proof: lower bound" in {c.name for c in report.checks}


def test_supports_all_around_leave_the_plain_relaxation() -> None:
    """Without a stretch free of supports the translation is zero; the proof still holds."""
    setup = clamped_panel_on("left", 0.5)
    w, h = 80.0, 40.0
    setup["supports"] += [
        {"x_mm": x, "y_mm": y, "width_mm": 4.0, "height_mm": 0.0, "fix": "xy"}
        for y in (0.0, h) for x in np.arange(4.0, w, 4.0).tolist()]
    cert = json.loads(json.dumps(gdt.optimize(setup).certificate))
    assert cert["shape_bounds"]["status"] == "certified"
    assert gdt_check.check(cert).passed


def edit_field(field: str, change: Callable[[np.ndarray], None]
               ) -> Callable[[dict[str, Any]], None]:
    def apply(c: dict[str, Any]) -> None:
        proof = c["shape_bounds"]
        holder, key = ((proof["airy"], 0) if field == "airy" else (proof, field)
                       if field in proof else (proof["load_cases"][0], field))
        planes = np.frombuffer(zlib.decompress(base64.b64decode(holder[key])), dtype=np.uint8)
        x = np.frombuffer(planes.reshape(8, -1).T.tobytes(), dtype="<f8").copy()
        change(x)
        holder[key] = gdt.certificate.encode_compressed(x)
    return apply


def bump(x: np.ndarray) -> None:
    x[int(np.argmax(np.abs(x)))] *= 1.01


def move_supports(x: np.ndarray) -> None:
    x += 1e-3 * np.abs(x).max()


SHAPE_TAMPERING = {
    "upper bound lowered": scale(["shape_bounds", "upper_bound_Nmm"], 0.99),
    "lower bound raised": scale(["shape_bounds", "lower_bound_Nmm"], 1.01),
    "gap shrunk": scale(["shape_bounds", "gap"], 0.9),
    "stress field out of equilibrium": edit_field("airy", bump),
    "stress field scaled": edit_field("airy", lambda x: x.__imul__(0.9)),
    "supports moved": edit_field("displacement", move_supports),
    "load changed": lambda c: c["setup"]["load_cases"][0]["loads"][0].__setitem__("fy_N", -2100.0),
    "budget enlarged": scale(["setup", "material_budget"], 1.1),
}


@pytest.mark.parametrize("tamper", sorted(SHAPE_TAMPERING))
def test_tampered_shape_proof_fails(shape_certificates: dict[str, dict[str, Any]],
                                    tamper: str) -> None:
    cert = copy.deepcopy(shape_certificates["rollers"])
    SHAPE_TAMPERING[tamper](cert)
    report = gdt_check.check(cert)
    assert any(not c.passed and c.name.startswith("shape proof") for c in report.checks), \
        report.summary()


def wiggle(x: np.ndarray) -> None:
    x[1] += 0.01  # beside the load at the left end of the upper side


PROFILE_TAMPERING = {
    "lower bound raised": scale(["shape_bounds", "lower_bound_Nmm"], 1.005),
    "varies beside the load": edit_field("translation", wiggle),
    "translation too strong": edit_field("translation", lambda x: x.__imul__(1.8)),
    "reference moved": edit_field("reference", move_supports),
    "stress field scaled": edit_field("airy", lambda x: x.__imul__(0.9)),
}


@pytest.mark.parametrize("tamper", sorted(PROFILE_TAMPERING))
def test_tampered_profile_on_rollers_fails(shape_certificates: dict[str, dict[str, Any]],
                                           tamper: str) -> None:
    cert = copy.deepcopy(shape_certificates["rollers"])
    assert cert["shape_bounds"]["rollers"]
    PROFILE_TAMPERING[tamper](cert)
    report = gdt_check.check(cert)
    assert any(not c.passed and c.name.startswith("shape proof") for c in report.checks), \
        report.summary()


FADED_TAMPERING = {
    "lower bound raised": scale(["shape_bounds", "lower_bound_Nmm"], 1.01),
    "translation too strong": edit_field("translation", lambda x: x.__imul__(1.2)),
    "translation at the support": edit_field("translation", lambda x: x.__iadd__(0.1)),
    "claimed to be rollers": lambda c: c["shape_bounds"].__setitem__("rollers", True),
    "wrong side": lambda c: c["shape_bounds"].__setitem__("left_side", "bottom"),
    "reference moved": edit_field("reference", move_supports),
    "supports moved": edit_field("displacement", move_supports),
}


@pytest.mark.parametrize("tamper", sorted(FADED_TAMPERING))
def test_tampered_faded_proof_fails(shape_certificates: dict[str, dict[str, Any]],
                                    tamper: str) -> None:
    cert = copy.deepcopy(shape_certificates["clamped right"])
    assert not cert["shape_bounds"]["rollers"]
    FADED_TAMPERING[tamper](cert)
    report = gdt_check.check(cert)
    assert any(not c.passed and c.name.startswith("shape proof") for c in report.checks), \
        report.summary()


def point(field: str, change: Callable[[np.ndarray], None], k: int = 1
          ) -> Callable[[dict[str, Any]], None]:
    """Changes a field of one of the proofs for a given section force."""
    def apply(c: dict[str, Any]) -> None:
        block = c["shape_bounds"]["points"][k]
        edit_field(field, change)({"shape_bounds": block})
    return apply


def drop_cell(c: dict[str, Any]) -> None:
    c["shape_bounds"]["cells"].pop()


def repeat_cell(c: dict[str, Any]) -> None:
    c["shape_bounds"]["cells"].append(c["shape_bounds"]["cells"][0])


def shrink_box(c: dict[str, Any]) -> None:
    """The points still cover the box that is left, but the proof beyond the limit is weaker."""
    c["shape_bounds"]["outside"][0]["limit"] *= 0.9


BRIDGE_TAMPERING = {
    "stretch covers a support": lambda c: c["shape_bounds"].__setitem__("last_column", 57),
    "second ramp dropped": edit_field("translation",
                                      lambda x: x.__setitem__(slice(40, None), x[30])),
    "lower bound raised": scale(["shape_bounds", "lower_bound_Nmm"], 1.005),
    "sideways load changed": lambda c: c["setup"]["load_cases"][0]["loads"][0].__setitem__(
        "fx_N", 100.0),
    "reference moved": point("reference", move_supports),
    "supports moved": point("displacement", move_supports),
    "force of a point changed": lambda c: c["shape_bounds"]["points"][0]["force"].__setitem__(
        0, c["shape_bounds"]["points"][0]["force"][0] + 1.0),
    "multiplier of a point changed": lambda c: c["shape_bounds"]["points"][0]["jump"].__setitem__(
        0, c["shape_bounds"]["points"][0]["jump"][0] + 1e4),
    "cell missing": drop_cell,
    "cell twice": repeat_cell,
    "limit missing": lambda c: c["shape_bounds"]["outside"].pop(),
    "limit moved": shrink_box,
    "limit for the wrong side": lambda c: c["shape_bounds"]["outside"][0]["jump"].__setitem__(
        0, 5.0),
}


@pytest.fixture(scope="module")
def bridge_certificates() -> dict[str, dict[str, Any]]:
    with pytest.MonkeyPatch.context() as patch:    # fewer points: a weaker proof, but faster
        patch.setattr(section_force, "SHORTFALL", 0.02)
        return {kind: json.loads(json.dumps(gdt.optimize(bridge(kind, 0.4)).certificate))
                for kind in ("pads", "ends", "end and pad")}


@pytest.mark.parametrize("kind", ["pads", "ends", "end and pad"])
def test_bridge_certificates_pass(bridge_certificates: dict[str, dict[str, Any]],
                                  kind: str) -> None:
    report = gdt_check.check(bridge_certificates[kind])
    assert report.passed, report.summary()


@pytest.mark.parametrize("tamper", sorted(BRIDGE_TAMPERING))
def test_tampered_bridge_proof_fails(bridge_certificates: dict[str, dict[str, Any]],
                                     tamper: str) -> None:
    cert = copy.deepcopy(bridge_certificates["end and pad"])
    assert cert["shape_bounds"]["method"] == "translation for every section force"
    BRIDGE_TAMPERING[tamper](cert)
    report = gdt_check.check(cert)
    assert any(not c.passed and c.name.startswith("shape proof") for c in report.checks), \
        report.summary()


def two_loads(raw: dict[str, Any], fx: float, fy: float) -> dict[str, Any]:
    raw = copy.deepcopy(raw)
    first = raw["load_cases"][0]
    raw["load_cases"] = [first, {**first, "name": "second", "loads": [
        {**first["loads"][0], "fx_N": fx, "fy_N": fy}]}]
    return raw


# free entries of W for two load cases: 01, 02, 03, 12, 13, 23
def turn_coupling(x: np.ndarray) -> None:
    x.reshape(-1, 6)[:, 1:5] *= -1.0


COUPLED_TAMPERING = {
    "lower bound raised": scale(["shape_bounds", "lower_bound_Nmm"], 1.005),
    "coupling turned round": edit_field("translation", turn_coupling),
    "translation too strong": edit_field("translation", lambda x: x.__imul__(1.5)),
    "scales changed": lambda c: c["shape_bounds"]["scales"].__setitem__(0, 1e3),
    "negative scale": lambda c: c["shape_bounds"]["scales"].__setitem__(1, -1.0),
    "scale missing": lambda c: c["shape_bounds"]["scales"].pop(),
    "reference moved": edit_field("reference", move_supports),
    "second load changed": lambda c: c["setup"]["load_cases"][1]["loads"][0].__setitem__(
        "fx_N", 2100.0),
    "weight changed": lambda c: c["setup"]["load_cases"][1].__setitem__("weight", 0.9),
}


@pytest.fixture(scope="module")
def coupled_certificate() -> dict[str, Any]:
    out: dict[str, Any] = json.loads(json.dumps(gdt.optimize(
        two_loads(clamped_panel_on("left", 0.5), 2000.0, 0.0)).certificate))
    return out


def test_certificate_with_coupled_load_cases_passes(coupled_certificate: dict[str, Any]) -> None:
    report = gdt_check.check(coupled_certificate)
    assert report.passed, report.summary()


@pytest.mark.parametrize("tamper", sorted(COUPLED_TAMPERING))
def test_tampered_coupled_proof_fails(coupled_certificate: dict[str, Any], tamper: str) -> None:
    cert = copy.deepcopy(coupled_certificate)
    COUPLED_TAMPERING[tamper](cert)
    report = gdt_check.check(cert)
    assert any(not c.passed and c.name.startswith("shape proof") for c in report.checks), \
        report.summary()


def test_coupling_on_rollers_is_rejected() -> None:
    """There the reactions of both load cases are unknown along the same line."""
    cert = json.loads(json.dumps(gdt.optimize(
        two_loads(rolling_beam(60, 20, 0.5), 0.0, -500.0)).certificate))
    assert gdt_check.check(cert).passed

    def couple(x: np.ndarray) -> None:
        x.reshape(-1, 6)[:, 1] = 1e-3

    edit_field("translation", couple)(cert)
    details = [c.detail for c in gdt_check.check(cert).checks if not c.passed]
    assert any("coupled load cases on rollers" in d for d in details), details


@pytest.mark.parametrize("name", ["rollers", "clamped", "between supports", "two load cases"])
def test_bounds_taken_over_from_a_coarser_mesh_pass(monkeypatch: pytest.MonkeyPatch,
                                                    name: str) -> None:
    """Very fine meshes reuse the displacements of the next coarser one."""
    monkeypatch.setattr(gdt.bounds, "SOLVE_ELEMENTS", 1000)
    monkeypatch.setattr(gdt.shape_bounds, "DIRECT_ELEMENTS", 1000)
    monkeypatch.setattr(gdt.shape_bounds, "FADED_SEARCH_ELEMENTS", 400)
    setup = {"rollers": lambda: rolling_beam(nx=60, ny=20, budget=0.5),
             "clamped": lambda: {**clamped_panel_on("left", 0.5), "mesh": {"nx": 80, "ny": 40}},
             "between supports": lambda: bridge("ends", 0.5),
             "two load cases": lambda: {**two_loads(clamped_panel_on("left", 0.5), 2000.0, 0.0),
                                        "mesh": {"nx": 80, "ny": 40}}}[name]()
    cert = json.loads(json.dumps(gdt.optimize(setup).certificate))
    assert "displacements" in cert["relaxed_design"]
    report = gdt_check.check(cert)
    assert report.passed, report.summary()
    cert["relaxed_design"]["displacements"][0] = gdt.certificate.encode_compressed(
        np.ones(2 * (setup["mesh"]["nx"] + 1) * (setup["mesh"]["ny"] + 1)))
    assert not gdt_check.check(cert).passed
