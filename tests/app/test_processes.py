"""Runs and checks in their own processes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import gdt_check
import pytest
from gdt_app.processes import CheckRun, EngineRun, remove_folder
from pytestqt.qtbot import QtBot
from setups import cantilever

from gdt import api

LONG = 120_000  # ms


def _certificate(folder: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((folder / "certificate.json").read_text("utf-8"))
    return data


def _finish(qtbot: QtBot, run: EngineRun) -> Path:
    run.failed.connect(lambda m: pytest.fail(m))
    with qtbot.waitSignal(run.done, timeout=LONG) as done:
        run.start()
    folder: Path = done.args[0]
    return folder


def test_run_reports_and_gives_the_same_as_the_command_line(qtbot: QtBot,
                                                            tmp_path: Path) -> None:
    run = EngineRun(cantilever())
    phases: list[str] = []
    iterations: list[int] = []
    designs: list[Any] = []
    run.phase.connect(phases.append)
    run.progress.connect(lambda i, c: iterations.append(i))
    run.design.connect(lambda nx, ny, grey: designs.append((nx, ny, grey.shape)))
    folder = _finish(qtbot, run)
    assert phases[0] == "optimizing" and phases[-1] == "proof against every shape"
    assert iterations == sorted(iterations) and designs[0] == (40, 20, (20, 40))

    api.run(cantilever(), tmp_path)
    assert {f.name for f in folder.iterdir()} == {f.name for f in tmp_path.iterdir()}
    ours, theirs = _certificate(folder), _certificate(tmp_path)
    for cert in (ours, theirs):
        del cert["created_utc"]
    assert ours == theirs
    remove_folder(folder)


def test_stopped_run_still_gives_a_valid_certificate(qtbot: QtBot) -> None:
    run = EngineRun(cantilever(nx=80, ny=40))
    run.progress.connect(lambda i, c: run.stop() if i == 5 else None)
    folder = _finish(qtbot, run)
    cert = _certificate(folder)
    assert cert["optimizer"]["interrupted"]
    assert gdt_check.check(cert).passed
    remove_folder(folder)


def test_cancelled_run_leaves_nothing(qtbot: QtBot) -> None:
    run = EngineRun(cantilever(nx=80, ny=40))
    folder, process = run.folder, run.process
    with qtbot.waitSignal(run.progress, timeout=LONG):
        run.start()
    ended: list[Any] = []
    run.done.connect(ended.append)
    run.failed.connect(ended.append)
    with qtbot.waitSignal(process.finished, timeout=5000):
        run.cancel()
    assert not folder.exists() and not ended


def test_crash_is_reported(qtbot: QtBot) -> None:
    run = EngineRun(cantilever(nx=80, ny=40))
    with qtbot.waitSignal(run.progress, timeout=LONG):
        run.start()
    with qtbot.waitSignal(run.failed, timeout=5000) as failed:
        run.process.kill()  # what the system does when memory runs out
    assert "unexpectedly" in failed.args[0]


def test_checker_confirms_and_refutes(qtbot: QtBot, tmp_path: Path) -> None:
    api.run(cantilever(), tmp_path)
    file = tmp_path / "certificate.json"
    for tampered in (False, True):
        if tampered:
            cert = _certificate(tmp_path)
            cert["bounds"]["lower_bound_Nmm"] *= 1.05
            file.write_text(json.dumps(cert), encoding="utf-8")
        check = CheckRun(file)
        with qtbot.waitSignal(check.checked, timeout=LONG) as checked:
            check.start()
        passed, checks = checked.args
        assert passed is not tampered
        assert all(c["passed"] for c in checks) is not tampered
