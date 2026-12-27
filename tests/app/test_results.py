"""What the app says about certificates: never more than they prove."""

from __future__ import annotations

import copy
from typing import Any

import pytest
from gdt_app import results
from setups import cantilever, tension_bar

from gdt import api


@pytest.fixture(scope="module")
def without_shape_proof() -> dict[str, Any]:
    return api.optimize(cantilever()).certificate


@pytest.fixture(scope="module")
def with_shape_proof() -> dict[str, Any]:
    raw = cantilever()
    raw["load_cases"][0]["loads"] = [{"type": "edge", "edge": "right", "from_mm": 16.0,
                                      "to_mm": 24.0, "fx_N": 0.0, "fy_N": -1000.0}]
    cert = api.optimize(raw).certificate
    assert cert["shape_bounds"]["status"] == "certified"
    return cert


def test_headline_is_the_gap_against_every_shape(with_shape_proof: dict[str, Any]) -> None:
    cert = results.read(with_shape_proof)
    head = results.headline(cert)
    assert f"{with_shape_proof['shape_bounds']['gap_percent']:.2f} %" in head.title
    assert (head.tone == "good") == with_shape_proof["shape_bounds"]["target"]["met"]
    assert "Weaker claim" in results.mesh_claim(cert)


def test_without_that_proof_the_headline_has_no_number(
        without_shape_proof: dict[str, Any]) -> None:
    cert = results.read(without_shape_proof)
    head = results.headline(cert)
    assert "%" not in head.title + head.verdict + head.detail
    assert head.tone == "warn" and "point load" in head.detail
    assert f"{without_shape_proof['bounds']['gap_percent']:.2f} %" in results.mesh_claim(cert)


def test_negative_margin_is_named_in_words() -> None:
    cert = results.read(api.optimize(tension_bar(force=1e6)).certificate)
    row = results.stress_rows(cert)[0]
    assert row.fails and row.yield_margin.startswith("-") and "too weak" in row.yield_margin


@pytest.mark.parametrize("path", [("schema",), ("design", "data"), ("bounds", "status"),
                                  ("setup", "envelope"), ("model", "nx"), ("material",)])
def test_damaged_certificate_is_refused(without_shape_proof: dict[str, Any],
                                        path: tuple[str, ...]) -> None:
    data = copy.deepcopy(without_shape_proof)
    target = data
    for key in path[:-1]:
        target = target[key]
    del target[path[-1]]
    with pytest.raises(results.UnreadableCertificate):
        results.read(data)


def test_other_kind_of_certificate_is_refused(without_shape_proof: dict[str, Any]) -> None:
    with pytest.raises(results.UnreadableCertificate, match="fabrication"):
        results.read({**without_shape_proof, "kind": "fabrication"})


@pytest.mark.parametrize("data", [None, [], 3, {}, {"schema": "gdt-certificate"}])
def test_other_files_are_refused(data: Any) -> None:
    with pytest.raises(results.UnreadableCertificate):
        results.read(data)
