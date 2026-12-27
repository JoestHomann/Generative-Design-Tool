"""The result of a run or an opened certificate."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QFormLayout, QGridLayout, QGroupBox, QLabel, QPushButton,
                               QVBoxLayout, QWidget)

from . import fabrication_results, results
from .fabrication_results import PlateCertificate, Table
from .results import Certificate


def _text(text: str = "", name: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setTextFormat(Qt.TextFormat.PlainText)  # certificates may come from anyone
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    label.setObjectName(name)
    return label


def _clear(layout: QGridLayout | QVBoxLayout) -> None:
    while (entry := layout.takeAt(0)) is not None:
        if (widget := entry.widget()) is not None:
            widget.hide()
            widget.deleteLater()


class ResultPanel(QWidget):
    check = Signal()
    save = Signal()

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        self.outdated = _text(self.tr("Outdated: the setup has changed since this run."), "bad")
        self.source = _text()
        self.title = _text(name="title")
        self.verdict = _text()
        self.detail = _text()
        self.mesh_claim = _text(name="muted")
        self.facts_group = QGroupBox(self.tr("Part"))
        self.facts = QFormLayout(self.facts_group)
        self.check_group = QGroupBox(self.tr("Independent check"))
        check_layout = QVBoxLayout(self.check_group)
        self.check_state = _text()
        self.check_button = QPushButton(self.tr("Check independently"))
        self.check_button.setToolTip(self.tr("A separate program recalculates every claim from "
                                             "the certificate alone"))
        self.check_button.clicked.connect(self.check)
        self.checks = QVBoxLayout()
        check_layout.addWidget(self.check_state)
        check_layout.addWidget(self.check_button)
        check_layout.addLayout(self.checks)
        self.stress_group = QGroupBox(self.tr("Stress check (not part of the certificate)"))
        self.stress = QGridLayout(self.stress_group)
        self.save_button = QPushButton(self.tr("Save results …"))
        self.save_button.clicked.connect(self.save)
        self.warning = _text(name="bad")
        self.tables: dict[str, tuple[QGroupBox, QGridLayout]] = {}
        for key, title in (("steps", self.tr("Work steps")),
                           ("cutting", self.tr("Cutting list")),
                           ("alternatives", self.tr("Labour against material")),
                           ("strength", self.tr("Strength and buckling"))):
            group = QGroupBox(title)
            self.tables[key] = group, QGridLayout(group)
        for w in (self.outdated, self.source, self.title, self.verdict, self.detail,
                  self.warning, self.mesh_claim, self.save_button, self.facts_group,
                  *(group for group, _ in self.tables.values()), self.check_group,
                  self.stress_group):
            layout.addWidget(w)
        layout.addStretch(1)
        self.show_certificate(None)

    def show_certificate(self, cert: Certificate | PlateCertificate | None,
                         source: str = "") -> None:
        parts = (self.verdict, self.detail, self.mesh_claim, self.facts_group, self.check_group,
                 self.stress_group, self.save_button)
        for w in parts:
            w.setVisible(cert is not None)
        self.warning.hide()
        for group, _ in self.tables.values():
            group.hide()
        self.outdated.hide()
        self.source.setText(source)
        self.source.setVisible(bool(source))
        if cert is None:
            self.title.setText(self.tr("No result yet"))
            return
        head = (fabrication_results.headline(cert) if isinstance(cert, PlateCertificate)
                else results.headline(cert))
        self.title.setText(head.title)
        self.verdict.setText(head.verdict)
        self._tone(self.verdict, head.tone)
        self.detail.setText(head.detail)
        claim = "" if isinstance(cert, PlateCertificate) else results.mesh_claim(cert)
        self.mesh_claim.setText(claim)
        self.mesh_claim.setVisible(bool(claim))
        while self.facts.rowCount():
            self.facts.removeRow(0)
        rows = (fabrication_results.facts(cert) if isinstance(cert, PlateCertificate)
                else results.facts(cert))
        for name, value in rows:
            self.facts.addRow(name, _text(value))
        self.show_unchecked()
        if isinstance(cert, PlateCertificate):
            self._show_plate(cert)
        else:
            self._show_stress(cert)

    def _show_plate(self, cert: PlateCertificate) -> None:
        self.stress_group.hide()
        self.facts_group.setVisible(cert.found)
        self.check_group.setVisible(cert.found)  # without a part there is no claim to check
        warnings = fabrication_results.warnings(cert)
        self.warning.setText("\n".join(warnings))
        self.warning.setVisible(bool(warnings))
        notes = fabrication_results.sentences(cert)
        self._table("steps", (self.tr("Step"), self.tr("Quantity"), self.tr("Minutes")),
                    fabrication_results.work_steps(cert), notes)
        self._table("cutting", (self.tr("Strip"), self.tr("Pieces"), self.tr("Size")),
                    fabrication_results.cutting_list(cert), notes)
        self._table("alternatives", ("", self.tr("Minutes"), "kg", "€"),
                    fabrication_results.alternatives(cert), notes)
        self._table("strength", ("", self.tr("Part"), self.tr("Finer mesh"), self.tr("Limit")),
                    fabrication_results.strength(cert), notes)

    def _table(self, key: str, header: tuple[str, ...], rows: Table,
               notes: dict[str, str]) -> None:
        group, grid = self.tables[key]
        _clear(grid)
        group.setVisible(bool(rows))
        for r, row in enumerate([header, *rows]):
            for column, text in enumerate(row):
                grid.addWidget(_text(text, "" if r else "muted"), r, column)
        if notes.get(key):
            grid.addWidget(_text(notes[key], "muted"), len(rows) + 1, 0, 1, len(header))

    @staticmethod
    def _tone(label: QLabel, tone: str) -> None:
        label.setObjectName(tone)
        label.style().unpolish(label)
        label.style().polish(label)

    def _show_stress(self, cert: Certificate) -> None:
        _clear(self.stress)
        rows = results.stress_rows(cert)
        self.stress_group.setVisible(bool(rows))
        for column, text in enumerate((self.tr("Load case"), self.tr("Highest stress"),
                                       self.tr("Yield margin"), self.tr("Ultimate margin"))):
            self.stress.addWidget(_text(text, "muted"), 0, column)
        for r, row in enumerate(rows, start=1):
            for column, text in enumerate((row.load_case, row.stress, row.yield_margin,
                                           row.ultimate_margin)):
                bad = column > 1 and text.startswith("-")
                self.stress.addWidget(_text(text, "bad" if bad else ""), r, column)
        notes = [self.tr("A margin below 0 means the part is too weak for that load.")]
        self.stress.addWidget(_text("\n".join(notes + results.stress_notes(cert)), "muted"),
                              len(rows) + 1, 0, 1, 4)

    # ------------------------------------------------------------ the independent check

    def show_unchecked(self) -> None:
        self._check_state(self.tr("Not yet independently checked"), "warn", True)

    def show_checking(self) -> None:
        self._check_state(self.tr("Checking … on fine meshes this takes a minute or more."),
                          "muted", False)

    def show_check_failed(self, message: str) -> None:
        self._check_state(self.tr("The check could not run: {m}").format(m=message), "bad", True)

    def show_checks(self, passed: bool, checks: list[dict[str, Any]]) -> None:
        self._check_state(self.tr("Confirmed by the independent checker") if passed else
                          self.tr("Check failed. Do not rely on the numbers above."),
                          "good" if passed else "bad", False)
        for c in checks:
            mark = self.tr("Pass") if c["passed"] else self.tr("FAIL")
            self.checks.addWidget(_text(f"{mark}: {c['name']}. {c['detail']}",
                                        "" if c["passed"] else "bad"))

    def _check_state(self, text: str, tone: str, can_check: bool) -> None:
        _clear(self.checks)
        self.check_state.setText(text)
        self._tone(self.check_state, tone)
        self.check_button.setVisible(can_check)
