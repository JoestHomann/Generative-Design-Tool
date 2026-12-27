"""The main window: Setup, Run and Result around one drawing of the part."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PySide6.QtCore import (QEvent, QObject, QRunnable, QSignalBlocker, Qt, QThreadPool, QTimer,
                            Signal)
from PySide6.QtGui import QAction, QActionGroup, QCloseEvent, QKeySequence
from PySide6.QtWidgets import (QFileDialog, QFrame, QHBoxLayout, QLabel, QListWidget,
                               QListWidgetItem, QMainWindow, QMessageBox, QPushButton,
                               QScrollArea, QSizePolicy, QStackedWidget, QToolBar, QVBoxLayout,
                               QWidget)

from gdt import api, fabrication

from . import results
from .canvas import SELECT, Canvas
from .document import Document, Setup, UnreadableSetup, read_setup
from .fabrication_results import PlateCertificate
from .processes import CheckRun, EngineRun, remove_folder, temporary_folder
from .result_panel import ResultPanel
from .run_panel import RunPanel
from .setup_panel import SetupPanel

SETUP, RUN, RESULT = range(3)
VALIDATE_AFTER = 200   # ms without another edit
AUTOSAVE_AFTER = 1000  # ms


class _Validation(QRunnable):
    """Validates in a thread, because a fine mesh takes a second or two."""

    class Signals(QObject):
        done = Signal(int, object)

    def __init__(self, number: int, setup: Setup):
        super().__init__()
        self.number, self.setup = number, copy.deepcopy(setup)
        self.signals = self.Signals()

    def run(self) -> None:
        try:
            check = (fabrication.validate if fabrication.is_fabrication(self.setup)
                     else api.validate)
            result = check(self.setup)
        except Exception as err:  # must reach the user, not end a thread silently
            result = api.Validation([api.Issue("", f"{type(err).__name__}: {err}")], False, None)
        try:
            self.signals.done.emit(self.number, result)
        except RuntimeError:
            pass  # the window is gone


class _PanelScroll(QScrollArea):
    """Scrolls a panel vertically. Texts that wrap need more height in a narrow panel, which a
    plain scroll area ignores, squeezing the fields instead."""

    def __init__(self, panel: QWidget):
        super().__init__()
        self.setWidget(panel)
        self.setWidgetResizable(True)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        panel = self.widget()
        if watched is panel and event.type() in (QEvent.Type.LayoutRequest, QEvent.Type.Resize):
            layout = panel.layout()
            if layout is not None:
                needed = layout.totalHeightForWidth(panel.width())
                if needed > 0 and needed != panel.minimumHeight():
                    panel.setMinimumHeight(needed)
        return super().eventFilter(watched, event)


class MainWindow(QMainWindow):
    def __init__(self, recovery: Path | None = None):
        super().__init__()
        self.recovery = recovery  # where the setup is kept in case the app crashes
        self.document = Document()
        self.run: EngineRun | None = None
        self.checker: CheckRun | None = None
        self.certificate: results.Certificate | PlateCertificate | None = None
        self.folder: Path | None = None     # files of the shown result
        self.unsaved_result = False
        self.own_result = False             # from a run, not an opened certificate
        self.validation: api.Validation | None = None
        self._validation_number = 0
        self._running_setup: Setup = {}

        self.canvas = Canvas(self.document)
        self.setup_panel = SetupPanel(self.document)
        self.run_panel = RunPanel()
        self.result_panel = ResultPanel()
        self._build()
        self._connect()
        self.show_mode(SETUP)
        self._document_changed()

    # ------------------------------------------------------------ building

    def _build(self) -> None:
        self.resize(1320, 840)
        self._build_menu()
        bar = QToolBar()
        bar.setMovable(False)
        bar.setContextMenuPolicy(Qt.ContextMenuPolicy.PreventContextMenu)
        self.addToolBar(bar)
        self.modes = QActionGroup(self)
        for k, name in enumerate((self.tr("Setup"), self.tr("Run"), self.tr("Result"))):
            action = QAction(name, self.modes)
            action.setCheckable(True)
            action.setData(k)
            action.setShortcut(QKeySequence(f"Ctrl+{k + 1}"))
            action.triggered.connect(lambda _, k=k: self.show_mode(k))
            bar.addAction(action)
        space = QWidget()
        space.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        bar.addWidget(space)
        self.run_button = QPushButton(self.tr("Run optimization"))
        self.run_button.setObjectName("primary")
        bar.addWidget(self.run_button)

        self.tools = QActionGroup(self)
        self.tool_bar = QFrame()
        tool_layout = QVBoxLayout(self.tool_bar)
        self.tool_buttons: dict[str, QPushButton] = {}
        for tool, name, tip in (
                (SELECT, self.tr("Select"), self.tr("Move and resize. Delete removes, arrow keys "
                                                    "shift by one element.")),
                ("preserved", self.tr("Preserved"), self.tr("Rectangle that stays solid")),
                ("keep_out", self.tr("Keep-out box"), self.tr("Rectangle that stays empty")),
                ("keep_out_circle", self.tr("Keep-out circle"),
                 self.tr("Circle that stays empty. Drag from the centre.")),
                ("support", self.tr("Support"),
                 self.tr("Drag along an edge of the part, or draw a box inside it")),
                ("edge_load", self.tr("Edge load"),
                 self.tr("Drag along an edge. With an area to act on, stresses are realistic, and "
                         "the proof against every shape is possible.")),
                ("point_load", self.tr("Point load"),
                 self.tr("Click. Stresses at a point are unreliable, and the proof against every "
                         "shape is ruled out."))):
            button = QPushButton(name)
            button.setCheckable(True)
            button.setAutoExclusive(True)
            button.setToolTip(tip)
            button.clicked.connect(lambda _, t=tool: self._choose_tool(t))
            tool_layout.addWidget(button)
            self.tool_buttons[tool] = button
        self.tool_buttons[SELECT].setChecked(True)
        tool_layout.addStretch(1)

        self.problems = QListWidget()
        self.problems.setWordWrap(True)
        self.problems.setMaximumHeight(120)
        self.state = QLabel()
        self.state.setWordWrap(True)
        self.state.setContentsMargins(8, 6, 8, 6)
        centre = QWidget()
        centre_layout = QVBoxLayout(centre)
        centre_layout.setContentsMargins(0, 0, 0, 0)
        centre_layout.setSpacing(0)
        centre_layout.addWidget(self.canvas, 1)
        centre_layout.addWidget(self.state)
        centre_layout.addWidget(self.problems)

        self.pages = QStackedWidget()
        self.pages.setFixedWidth(360)
        for panel in (self.setup_panel, self.run_panel, self.result_panel):
            self.pages.addWidget(_PanelScroll(panel))
        root = QWidget()
        layout = QHBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.tool_bar)
        layout.addWidget(centre, 1)
        layout.addWidget(self.pages)
        self.setCentralWidget(root)

    def _build_menu(self) -> None:
        def add(menu: Any, name: str, slot: Any, keys: Any = None) -> QAction:
            action = QAction(name, self)
            action.triggered.connect(lambda _=False: slot())
            if keys is not None:
                action.setShortcut(QKeySequence(keys))
            menu.addAction(action)
            return action
        file = self.menuBar().addMenu(self.tr("&File"))
        std = QKeySequence.StandardKey
        self.new_action = add(file, self.tr("New setup"), self.new, std.New)
        self.open_action = add(file, self.tr("Open setup …"), self.choose_setup, std.Open)
        add(file, self.tr("Save setup"), self.save_setup, std.Save)
        add(file, self.tr("Save setup as …"), self.save_setup_as, "Ctrl+Shift+S")
        file.addSeparator()
        self.open_certificate_action = add(file, self.tr("Open certificate …"),
                                           self.choose_certificate, "Ctrl+Shift+O")
        file.addSeparator()
        add(file, self.tr("Quit"), self.close, std.Quit)
        edit = self.menuBar().addMenu(self.tr("&Edit"))
        self.undo_action = add(edit, self.tr("Undo"), lambda: self._step_back(True), std.Undo)
        self.redo_action = add(edit, self.tr("Redo"), lambda: self._step_back(False), "Ctrl+Y")
        view = self.menuBar().addMenu(self.tr("&View"))
        add(view, self.tr("Fit to window"), self.canvas.fit, "Ctrl+0")
        add(view, self.tr("Zoom in"), lambda: self.canvas.zoom(1.25), std.ZoomIn)
        add(view, self.tr("Zoom out"), lambda: self.canvas.zoom(0.8), std.ZoomOut)

    def _connect(self) -> None:
        self.document.changed.append(self._document_changed)
        self.canvas.selected.connect(self._selected)
        self.canvas.tool_used.connect(lambda: self._choose_tool(SELECT))
        self.setup_panel.case_chosen.connect(self._choose_case)
        self.setup_panel.delete.connect(self.canvas.delete_selection)
        self.problems.itemClicked.connect(self._show_problem)
        self.run_button.clicked.connect(self.start_run)
        self.run_panel.stop.connect(self._stop_run)
        self.run_panel.cancel.connect(self.cancel_run)
        self.result_panel.check.connect(self.start_check)
        self.result_panel.save.connect(self.choose_result_folder)
        self._validate_timer = QTimer(self, singleShot=True, interval=VALIDATE_AFTER)
        self._validate_timer.timeout.connect(self._validate)
        self._autosave_timer = QTimer(self, singleShot=True, interval=AUTOSAVE_AFTER)
        self._autosave_timer.timeout.connect(self._autosave)

    # ------------------------------------------------------------ modes

    @property
    def mode(self) -> int:
        return self.pages.currentIndex()

    def show_mode(self, mode: int) -> None:
        self.pages.setCurrentIndex(mode)
        self.modes.actions()[mode].setChecked(True)
        self.tool_bar.setVisible(mode == SETUP)
        self.state.setVisible(mode == SETUP)
        self._show_problems()
        self.canvas.editable = mode == SETUP and self.run is None
        self._choose_tool(SELECT)
        if mode == SETUP:
            self.canvas.show_setup()
        elif mode == RUN:
            self.canvas.show_design(self._running_setup or self.document.setup, None)
        elif isinstance(self.certificate, PlateCertificate):
            self.canvas.show_pieces(self.certificate.setup, self.certificate.shapes)
        elif self.certificate is not None:
            self.canvas.show_design(self.certificate.setup,
                                    self.certificate.design.astype(np.uint8) * 255)
        else:
            self.canvas.show_design(self.document.setup, None)

    def _lock(self, locked: bool) -> None:
        """During a run the setup can be looked at but not changed."""
        self.setup_panel.setEnabled(not locked)
        self.tool_bar.setEnabled(not locked)
        for action in (self.new_action, self.open_action, self.open_certificate_action):
            action.setEnabled(not locked)
        self.canvas.editable = self.mode == SETUP and not locked
        self._refresh_actions()

    def _refresh_actions(self) -> None:
        free = self.run is None
        self.undo_action.setEnabled(free and self.document.can_undo)
        self.redo_action.setEnabled(free and self.document.can_redo)
        self.run_button.setEnabled(free and self.validation is not None
                                   and self.validation.solvable)

    # ------------------------------------------------------------ editing

    def _choose_tool(self, tool: str) -> None:
        self.tool_buttons[tool].setChecked(True)
        self.canvas.set_tool(tool)
        self.canvas.setFocus()

    def _choose_case(self, case: int) -> None:
        self.canvas.set_case(case)
        self.setup_panel.set_case(case)

    def _selected(self, item: Any) -> None:
        if item is not None and item.kind == "load" and item.case != self.setup_panel.case:
            self.setup_panel.set_case(item.case)
        self.setup_panel.show_item(item)

    def _step_back(self, undo: bool) -> None:
        self.canvas.select(None)
        if undo:
            self.document.undo()
        else:
            self.document.redo()
        if self.mode != SETUP:
            self.show_mode(SETUP)

    def _document_changed(self) -> None:
        name = self.document.path.name if self.document.path else self.tr("New setup")
        self.setWindowTitle(f"{name}[*] - Generative Design Tool")
        self.setWindowModified(self.document.modified)
        if self.mode == SETUP:
            self.canvas.refresh()
        self.setup_panel.refresh()
        self._choose_case_silently()
        if self.certificate is not None and self.own_result:
            self.result_panel.outdated.setVisible(self.certificate.setup != self.document.setup)
        self.validation = None
        self._validation_number += 1
        self._refresh_actions()
        self._validate_timer.start()
        self._autosave_timer.start()

    def _choose_case_silently(self) -> None:
        if self.canvas.case != self.setup_panel.case:
            self.canvas.case = self.setup_panel.case

    def _validate(self) -> None:
        job = _Validation(self._validation_number, self.document.setup)
        job.signals.done.connect(self._validated)
        self._job = job  # keeps the signals alive
        QThreadPool.globalInstance().start(job)

    def _validated(self, number: int, validation: api.Validation) -> None:
        if number != self._validation_number:
            return  # the setup has changed since
        self.validation = validation
        self.problems.clear()
        for issue in validation.issues:
            entry = QListWidgetItem(issue.message)
            entry.setData(Qt.ItemDataRole.UserRole, issue.item)
            self.problems.addItem(entry)
        if not validation.solvable:
            text = self.tr("Fix these problems before running. Click one to find it.")
        elif self.document.fabrication:
            text = self.tr("Ready to run. The result is compared with a catalogue of parts, not "
                           "with every shape.")
        elif validation.no_shape_proof:
            text = self.tr("Ready to run, but without the proof against every shape: {why}."
                           ).format(why=validation.no_shape_proof)
        else:
            text = self.tr("Ready to run, with the proof against every shape.")
        self.state.setText(text)
        self._show_problems()
        self._refresh_actions()

    def _show_problems(self) -> None:
        self.problems.setVisible(self.mode == SETUP and self.problems.count() > 0)

    def _show_problem(self, entry: QListWidgetItem) -> None:
        item = self.document.item_at_path(entry.data(Qt.ItemDataRole.UserRole))
        if item is not None:
            self.canvas.select(item)

    # ------------------------------------------------------------ setup files

    def _replace_document(self, document: Document) -> None:
        document.changed = self.document.changed
        self.document = document
        for part in (self.canvas, self.setup_panel):
            with QSignalBlocker(part):
                part.document = document
        self.canvas.select(None)
        self.setup_panel.show_item(None)
        self._choose_case(0)
        self.show_mode(SETUP)
        self.canvas.fit()
        self._document_changed()

    def new(self) -> None:
        if self._may_drop_setup():
            self._replace_document(Document())

    def choose_setup(self) -> None:
        if not self._may_drop_setup():
            return
        name, _ = QFileDialog.getOpenFileName(self, self.tr("Open setup"), self._start_folder(),
                                              self.tr("Setups (*.json)"))
        if name:
            self.open_setup(Path(name))

    def open_setup(self, path: Path) -> None:
        try:
            setup = read_setup(path)
        except UnreadableSetup as err:
            self._warn(self.tr("This setup cannot be opened"), "\n".join(err.issues))
            return
        self._replace_document(Document(setup, path))

    def save_setup(self) -> bool:
        return (self._write_setup(self.document.path) if self.document.path
                else self.save_setup_as())

    def save_setup_as(self) -> bool:
        name, _ = QFileDialog.getSaveFileName(self, self.tr("Save setup"), str(
            self.document.path or Path(self._start_folder()) / "setup.json"),
            self.tr("Setups (*.json)"))
        return bool(name) and self._write_setup(Path(name))

    def _write_setup(self, path: Path) -> bool:
        try:
            self.document.save(path)
        except OSError as err:
            self._warn(self.tr("The setup could not be saved"), str(err))
            return False
        return True

    def _start_folder(self) -> str:
        return str(self.document.path.parent if self.document.path else Path.home())

    def _autosave(self) -> None:
        if self.recovery is None:
            return
        try:
            if self.document.modified:
                self.recovery.parent.mkdir(parents=True, exist_ok=True)
                self.recovery.write_text(json.dumps(self.document.setup), encoding="utf-8")
            else:
                self.recovery.unlink(missing_ok=True)
        except OSError:
            pass  # only a safety net; saving itself reports errors

    def offer_recovery(self) -> None:
        """After a crash: ask whether to continue with the setup that was open."""
        if self.recovery is None or not self.recovery.exists():
            return
        try:
            setup = read_setup(self.recovery)
        except UnreadableSetup:
            return
        if self._ask(self.tr("Restore your last setup?"),
                     self.tr("The app was closed before this setup was saved."),
                     self.tr("Restore"), self.tr("Discard")):
            document = Document(setup)
            document.mark_unsaved()
            self._replace_document(document)
        else:
            self.recovery.unlink(missing_ok=True)

    # ------------------------------------------------------------ running

    def start_run(self) -> None:
        if self.run is not None or not (self.validation and self.validation.solvable) \
                or not self._may_drop_result():
            return
        self._drop_result()
        self._running_setup = copy.deepcopy(self.document.setup)
        self.run = run = EngineRun(self._running_setup, self)
        run.phase.connect(self.run_panel.show_phase)
        run.progress.connect(self.run_panel.show_progress)
        run.design.connect(self._show_progress_design)
        run.done.connect(self._run_done)
        run.failed.connect(self._run_failed)
        self.run_panel.begin(self.document.fabrication)
        self._lock(True)
        self.show_mode(RUN)
        run.start()

    def _show_progress_design(self, nx: int, ny: int, grey: np.ndarray) -> None:
        self.run_panel.show_mesh(nx, ny)
        if self.mode == RUN:
            self.canvas.show_design(self._running_setup, grey)

    def _end_run(self) -> None:
        self.run = None
        self._lock(False)

    def _run_done(self, folder: Path) -> None:
        self.run_panel.idle(self.tr("Finished"))
        self._end_run()
        self.folder = folder
        self._show_certificate(folder / "certificate.json", own=True)

    def _run_failed(self, message: str) -> None:
        self.run_panel.idle(self.tr("The run failed"), message)
        self._end_run()
        self.show_mode(RUN)

    def _stop_run(self) -> None:
        if self.run is not None:
            self.run.stop()

    def cancel_run(self) -> None:
        if self.run is None:
            return
        if self.run_panel.seconds > 30 and not self._ask(
                self.tr("Cancel this run?"), self.tr("Nothing of it is kept. To keep the best "
                                                     "part so far, use Stop and certify."),
                self.tr("Cancel the run"), self.tr("Keep running")):
            return
        if self.run is not None:  # it may have finished while the question was open
            self.run.cancel()
            self.run_panel.idle(self.tr("Cancelled"), self.tr("Nothing was kept."))
            self._end_run()
            self.show_mode(SETUP)

    # ------------------------------------------------------------ results

    def choose_certificate(self) -> None:
        if not self._may_drop_result():
            return
        name, _ = QFileDialog.getOpenFileName(self, self.tr("Open certificate"),
                                              self._start_folder(),
                                              self.tr("Certificates (*.json)"))
        if name:
            self.open_certificate(Path(name))

    def open_certificate(self, path: Path) -> None:
        """Works on a copy, so that what is checked is what is shown."""
        folder = temporary_folder()
        copied = folder / "certificate.json"
        try:
            shutil.copyfile(path, copied)
            results.read(json.loads(copied.read_text(encoding="utf-8")))
        except (OSError, ValueError) as err:
            remove_folder(folder)
            self._warn(self.tr("This certificate cannot be opened"), str(err))
            return
        self._drop_result()
        self.folder = folder
        self._show_certificate(copied, own=False, source=path.name)

    def _show_certificate(self, path: Path, own: bool, source: str = "") -> None:
        try:
            cert = results.read(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError) as err:
            self._run_failed(str(err))
            return
        self.certificate, self.own_result, self.unsaved_result = cert, own, own
        self.result_panel.show_certificate(
            cert, self.tr("Opened certificate: {name}").format(name=source) if source else "")
        self.result_panel.save_button.setVisible(own)
        self.show_mode(RESULT)

    def _drop_result(self) -> None:
        if self.checker is not None:
            self.checker.kill()
            self.checker = None
        remove_folder(self.folder)
        self.folder, self.certificate, self.unsaved_result = None, None, False
        self.result_panel.show_certificate(None)

    def start_check(self) -> None:
        if self.folder is None or self.checker is not None:
            return
        self.checker = checker = CheckRun(self.folder / "certificate.json", self)
        checker.checked.connect(self._checked)
        checker.failed.connect(self._check_failed)
        self.result_panel.show_checking()
        checker.start()

    def _checked(self, passed: bool, checks: list[dict[str, Any]]) -> None:
        self.checker = None
        self.result_panel.show_checks(passed, checks)

    def _check_failed(self, message: str) -> None:
        self.checker = None
        self.result_panel.show_check_failed(message)

    def choose_result_folder(self) -> None:
        name = QFileDialog.getExistingDirectory(self, self.tr("Save results in this folder"),
                                                self._start_folder())
        if name:
            self.save_result(Path(name))

    def save_result(self, target: Path) -> bool:
        if self.folder is None:
            return False
        files = sorted(self.folder.iterdir())
        there = [f.name for f in files if (target / f.name).exists()]
        if there and not self._ask(self.tr("Replace the results in this folder?"),
                                   self.tr("Already there: {names}").format(names=", ".join(there)),
                                   self.tr("Replace"), self.tr("Keep them")):
            return False
        try:
            target.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copyfile(f, target / f.name)
        except OSError as err:
            self._warn(self.tr("The results could not be saved"), str(err))
            return False
        self.unsaved_result = False
        self.statusBar().showMessage(self.tr("Saved in {folder}").format(folder=target), 8000)
        return True

    # ------------------------------------------------------------ questions and closing

    def _warn(self, title: str, text: str) -> None:
        box = QMessageBox(QMessageBox.Icon.Warning, title, title, parent=self)
        box.setTextFormat(Qt.TextFormat.PlainText)
        box.setInformativeText(text)
        box.exec()

    def _ask(self, title: str, text: str, yes: str, no: str) -> bool:
        box = QMessageBox(QMessageBox.Icon.Question, title, title, parent=self)
        box.setInformativeText(text)
        accept = box.addButton(yes, QMessageBox.ButtonRole.AcceptRole)
        box.setDefaultButton(box.addButton(no, QMessageBox.ButtonRole.RejectRole))
        box.exec()
        return box.clickedButton() is accept

    def _may_drop_setup(self) -> bool:
        return not self.document.modified or self._ask(
            self.tr("Discard the changes to this setup?"),
            self.tr("They have not been saved."), self.tr("Discard"), self.tr("Keep editing"))

    def _may_drop_result(self) -> bool:
        return not self.unsaved_result or self._ask(
            self.tr("Discard the current result?"),
            self.tr("It has not been saved."), self.tr("Discard"), self.tr("Keep it"))

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.run is not None and not self._ask(
                self.tr("Quit during the run?"), self.tr("The run is cancelled."),
                self.tr("Quit"), self.tr("Keep running")):
            event.ignore()
            return
        if not (self._may_drop_setup() and self._may_drop_result()):
            event.ignore()
            return
        if self.run is not None:
            self.run.cancel()
            self.run = None
        for task in (*self.findChildren(EngineRun), *self.findChildren(CheckRun)):
            task.kill()
        self._drop_result()
        for timer in (self._validate_timer, self._autosave_timer):
            timer.stop()
        if self.recovery is not None:
            self.recovery.unlink(missing_ok=True)
        event.accept()
