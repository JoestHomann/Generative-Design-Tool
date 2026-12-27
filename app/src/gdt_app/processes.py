"""Starts the engine and the checker in their own processes and turns their output into signals.

A separate process keeps the window responsive, can be ended at any moment, and gives its memory
back. Results live in a temporary folder until the user saves them.
"""

from __future__ import annotations

import base64
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import QObject, QProcess, Signal

from gdt.materials import DEFAULT_LIBRARY


def _python() -> str:
    """The console interpreter: pythonw.exe has no standard streams of its own."""
    exe = Path(sys.executable)
    console = exe.with_name("python.exe")
    return str(console if exe.name.lower() == "pythonw.exe" and console.exists() else exe)


def temporary_folder() -> Path:
    return Path(tempfile.mkdtemp(prefix="gdt-"))


def remove_folder(folder: Path | None) -> None:
    if folder is not None:
        shutil.rmtree(folder, ignore_errors=True)


class _Task(QObject):
    """One child process that reports with JSON lines. Deletes itself when the process is gone."""

    failed = Signal(str)

    def __init__(self, arguments: list[str], parent: QObject | None = None):
        super().__init__(parent)
        self._finished = False
        self._errors = b""
        self._rest = b""
        self.process = QProcess(self)
        self.process.setProgram(_python())
        self.process.setArguments(["-m", "gdt_app.worker", *arguments])
        self.process.readyReadStandardOutput.connect(self._read)
        self.process.readyReadStandardError.connect(self._read_errors)
        self.process.finished.connect(self._ended)
        self.process.finished.connect(self.deleteLater)
        self.process.errorOccurred.connect(self._error)

    def start(self) -> None:
        self.process.start()

    @property
    def running(self) -> bool:
        return not self._finished

    def kill(self) -> None:
        """End the process now. No signal follows."""
        self._finished = True
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.process.kill()
            self.process.waitForFinished(5000)

    def _read(self) -> None:
        *lines, self._rest = (self._rest + self.process.readAllStandardOutput().data()
                              ).split(b"\n")
        for line in lines:
            try:
                message = json.loads(line)
                event = message["event"]
            except (ValueError, TypeError, KeyError):
                continue  # output of a numerical library, not ours
            if self._finished:
                return
            if event == "failed":
                self._finished = True
                self.failed.emit(message["message"])
            else:
                self._handle(event, message)

    def _handle(self, event: str, message: dict[str, Any]) -> None:
        raise NotImplementedError

    def _read_errors(self) -> None:
        self._errors = (self._errors + self.process.readAllStandardError().data())[-4000:]

    def _ended(self, code: int) -> None:
        self._read()
        if not self._finished:
            self._finished = True
            last = self._errors.decode("utf-8", "replace").strip().splitlines()[-1:]
            self.failed.emit("The calculation ended unexpectedly"
                             + (f": {last[0]}" if last else f" (code {code}). A frequent reason "
                                "is too little memory; larger elements need less."))

    def _error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart and not self._finished:
            self._finished = True
            self.failed.emit(f"Python could not be started: {self.process.errorString()}")


class EngineRun(_Task):
    phase = Signal(str)
    # iteration and compliance, or parts tested and the cost no part is below
    progress = Signal(int, float)
    design = Signal(int, int, np.ndarray)  # nx, ny, grey values with the bottom row first
    done = Signal(Path)                    # folder with the results; the receiver owns it

    def __init__(self, setup: dict[str, Any], parent: QObject | None = None):
        self.folder = temporary_folder()
        setup_file = self.folder / "setup.json"
        setup_file.write_text(json.dumps(setup), encoding="utf-8")
        super().__init__(["run", str(setup_file), str(self.folder)], parent)
        self.failed.connect(lambda _: remove_folder(self.folder))

    def stop(self) -> None:
        """Finish the current iteration, then certify the best design so far."""
        self.process.write(b"stop\n")

    def cancel(self) -> None:
        self.kill()
        remove_folder(self.folder)

    def _handle(self, event: str, message: dict[str, Any]) -> None:
        if event == "phase":
            self.phase.emit(message["name"])
        elif event == "progress":
            self.progress.emit(message["iteration"], message["compliance"])
        elif event == "design":
            grey = np.frombuffer(base64.b64decode(message["data"]), dtype=np.uint8)
            self.design.emit(message["nx"], message["ny"],
                             grey.reshape(message["rows"], message["columns"]))
        elif event == "done":
            self._finished = True
            (self.folder / "setup.json").unlink(missing_ok=True)
            self.done.emit(self.folder)


class CheckRun(_Task):
    checked = Signal(bool, list)  # passed, and one dict (name, passed, detail) per check

    def __init__(self, certificate: Path, parent: QObject | None = None):
        super().__init__(["check", str(certificate), str(DEFAULT_LIBRARY)], parent)

    def _handle(self, event: str, message: dict[str, Any]) -> None:
        if event == "checked":
            self._finished = True
            self.checked.emit(message["passed"], message["checks"])
