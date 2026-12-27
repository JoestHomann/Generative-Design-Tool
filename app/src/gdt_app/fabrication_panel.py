"""What only the search for the cheapest part from plate needs: the plates, the strength it has to
have, the work steps with their rates, the prices, and which parts are compared."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (QAbstractSpinBox, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton,
                               QSpinBox, QVBoxLayout, QWidget)

from gdt import fabrication

from .document import Document
from .fields import MaterialDialog, number, show_choice, show_value

MANY_ELEMENTS = 5000
RATES = ("per_job_min", "per_piece_min", "per_unit_min")
KINDS = (("one piece", "strips"), ("one piece",), ("strips",))
ID = Qt.ItemDataRole.UserRole


def _whole(low: int, high: int) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setKeyboardTracking(False)
    return box


def _note(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setObjectName("muted")
    return label


def describe(plate: dict[str, Any]) -> str:
    text = str(plate.get("name", plate["id"]))
    if plate.get("sheet_mm"):
        text += ", {:g} × {:g} mm".format(*plate["sheet_mm"])
    return f"{text}, {plate['price_EUR_per_kg']:g} €/kg"


class FabricationPanel(QWidget):
    def __init__(self, library: dict[str, Any], parent: QWidget | None = None):
        super().__init__(parent)
        self.library = library
        self.document = Document()
        self.defaults = fabrication.defaults()
        self.default_processes = fabrication.default_processes()
        self._plates: dict[str, dict[str, Any]] = {}  # all that can be ticked, by id
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for group in (self._stock_group(), self._requirements_group(), self._process_group(),
                      self._cost_group(), self._search_group()):
            layout.addWidget(group)

    # ------------------------------------------------------------ building

    def _stock_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("My plates"))
        layout = QVBoxLayout(group)
        layout.addWidget(_note(self.tr("Tick what you have. The cheapest suitable plate is "
                                       "used.")))
        self.stock_list = QListWidget()
        self.stock_list.setFixedHeight(170)
        self.stock_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.stock_list.itemChanged.connect(self._stock_ticked)
        self.stock_list.itemDoubleClicked.connect(lambda _: self._edit_plate())
        layout.addWidget(self.stock_list)
        row = QHBoxLayout()
        self.add_plate = QPushButton(self.tr("Add a plate …"))
        self.add_plate.clicked.connect(self._add_plate)
        self.edit_plate = QPushButton(self.tr("Edit …"))
        self.edit_plate.clicked.connect(self._edit_plate)
        row.addWidget(self.add_plate)
        row.addWidget(self.edit_plate)
        layout.addLayout(row)
        return group

    def _requirements_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("What the part has to withstand"))
        form = QFormLayout(group)
        self.safety_box = number("", 1.0, 100.0, 2, 0.1)
        self.safety_box.setToolTip(self.tr("Against breaking and against buckling sideways"))
        self.fitting_box = number("", 1.0, 100.0, 2, 0.05)
        self.fitting_box.setToolTip(self.tr("Extra factor on the stress in preserved regions"))
        self.deflection_box = number(" mm", 0.0, 1e6, 3, 0.1)
        self.deflection_box.setSpecialValueText(self.tr("no limit"))
        self.deflection_box.setToolTip(self.tr("Largest movement where the loads act"))
        for box, key, label in (
                (self.safety_box, "factor_of_safety", self.tr("Factor of safety")),
                (self.fitting_box, "fitting_factor", self.tr("Fitting factor")),
                (self.deflection_box, "max_deflection_mm", self.tr("Largest deflection"))):
            box.valueChanged.connect(
                lambda v, k=key: self.document.set_option("requirements", k, value=v or None))
            form.addRow(label, box)
        return group

    def _process_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Work steps and minutes"))
        layout = QVBoxLayout(group)
        grid = QGridLayout()
        names = {"cut": self.tr("Cut"), "deburr": self.tr("Deburr"), "tack": self.tr("Tack"),
                 "weld": self.tr("Weld")}
        units = {"cut": self.tr("m of cut"), "deburr": self.tr("m of cut"),
                 "tack": self.tr("joint"), "weld": self.tr("m of weld")}
        for column, text in enumerate((self.tr("I can"), self.tr("per job"),
                                       self.tr("per piece"), self.tr("per …"))):
            grid.addWidget(_note(text), 0, column)
        self.available: dict[str, QCheckBox] = {}
        self.rates: dict[tuple[str, str], QDoubleSpinBox] = {}
        for row, key in enumerate(self.default_processes, 1):
            tick = QCheckBox(names.get(key, key))
            tick.setEnabled(key != "cut")  # nothing can be made without it
            tick.toggled.connect(lambda on, k=key: self.document.set_option(
                "processes", k, "available", value=None if on else False))
            self.available[key] = tick
            grid.addWidget(tick, 2 * row - 1, 0)
            grid.addWidget(_note(units.get(key, "")), 2 * row, 3)
            for column, rate in enumerate(RATES, 1):
                box = number("", 0.0, 1e5, 2, 0.1)
                box.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
                box.setMinimumWidth(40)
                box.valueChanged.connect(lambda v, k=key, r=rate: self.document.set_option(
                    "processes", k, r, value=v))
                self.rates[key, rate] = box
                grid.addWidget(box, 2 * row - 1, column)
        layout.addLayout(grid)
        self.rates_note = _note()
        layout.addWidget(self.rates_note)
        return group

    def _cost_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Labour against material"))
        form = QFormLayout(group)
        self.wage_box = number(" €/h", 0.0, 1e5, 2, 5.0)
        self.wage_box.setToolTip(self.tr("0 looks for the least material alone. The price of the "
                                         "material belongs to each plate."))
        self.offcut_box = number(" %", 0.0, 1000.0, 1, 5.0)
        self.scrap_box = QCheckBox(self.tr("Cut-outs are scrap"))
        self.scrap_box.setToolTip(self.tr("Count the material of openings as used"))
        self.wage_box.valueChanged.connect(
            lambda v: self.document.set_option("weighting", "labour_EUR_per_h", value=v))
        self.offcut_box.valueChanged.connect(lambda v: self.document.set_option(
            "weighting", "offcut_fraction", value=round(v / 100, 6)))
        self.scrap_box.toggled.connect(
            lambda on: self.document.set_option("weighting", "count_cut_outs", value=on or None))
        form.addRow(self.tr("Labour"), self.wage_box)
        form.addRow(self.tr("Offcut on top"), self.offcut_box)
        form.addRow(self.scrap_box)
        return group

    def _search_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Parts to compare"))
        form = QFormLayout(group)
        self.kinds_box = QComboBox()
        for k, text in enumerate((self.tr("One piece or welded strips"),
                                  self.tr("One piece only"),
                                  self.tr("Welded strips only"))):
            self.kinds_box.addItem(text, k)
        self.kinds_box.activated.connect(lambda _: self.document.set_option(
            "catalogue", "kinds", value=list(KINDS[self.kinds_box.currentData()])))
        self.bend_box = QComboBox()
        self.bend_box.addItem(self.tr("straight"), 2)
        self.bend_box.addItem(self.tr("one bend each"), 3)
        self.bend_box.activated.connect(lambda _: self.document.set_option(
            "catalogue", "stations", value=self.bend_box.currentData()))
        self.step_box = number(" mm", 0.0, 1e6, 3, 1.0)
        self.step_box.setSpecialValueText(self.tr("a tenth of the height"))
        self.step_box.setToolTip(self.tr("Edge heights are tried in steps of this size"))
        self.step_box.valueChanged.connect(lambda v: self.document.set_option(
            "catalogue", "outline_step_mm", value=v or None))
        self.layers_box = _whole(1, 20)
        self.layers_box.valueChanged.connect(
            lambda v: self.document.set_option("catalogue", "max_layers", value=v))
        self.columns_box, self.rows_box = _whole(2, 12), _whole(1, 12)
        for box, key in ((self.columns_box, "columns"), (self.rows_box, "rows")):
            box.valueChanged.connect(
                lambda v, k=key: self.document.set_option("catalogue", "strips", k, value=v))
        joints = QHBoxLayout()
        joints.addWidget(self.columns_box, 1)
        joints.addWidget(QLabel("×"))
        joints.addWidget(self.rows_box, 1)
        self.widths_edit = QLineEdit()
        self.widths_edit.setPlaceholderText(self.tr("automatic"))
        self.widths_edit.setToolTip(self.tr("In mm, separated by spaces, such as 40 60 80"))
        self.widths_edit.editingFinished.connect(self._widths_edited)
        self.element_box = number(low=0.001, step=0.5)
        self.element_box.setToolTip(self.tr("Mesh of the strength and buckling checks, and the "
                                            "grid the drawing snaps to"))
        self.element_box.valueChanged.connect(
            lambda v: self.document.set_envelope(element_size=v))
        self.mesh_label = _note()
        form.addRow(self.tr("Kinds"), self.kinds_box)
        form.addRow(self.tr("Upper and lower edge"), self.bend_box)
        form.addRow(self.tr("Edge steps"), self.step_box)
        form.addRow(self.tr("Most layers"), self.layers_box)
        form.addRow(self.tr("Grid of joints"), joints)
        form.addRow(self.tr("Strip widths"), self.widths_edit)
        form.addRow(self.tr("Element size"), self.element_box)
        form.addRow(self.mesh_label)
        return group

    # ------------------------------------------------------------ showing the document

    def show_document(self, document: Document) -> None:
        if document is not self.document or not self._plates:
            self.document = document
            self._plates = fabrication.stock_library()
        if document.fabrication:
            self._refresh()

    def _section(self, name: str) -> dict[str, Any]:
        return {**self.defaults[name], **self.document.setup.get(name, {})}

    def _refresh(self) -> None:
        setup = self.document.setup
        self._refresh_stock()
        requirements, weighting = self._section("requirements"), self._section("weighting")
        show_value(self.safety_box, requirements["factor_of_safety"])
        show_value(self.fitting_box, requirements["fitting_factor"])
        show_value(self.deflection_box, requirements["max_deflection_mm"] or 0.0)
        show_value(self.wage_box, weighting["labour_EUR_per_h"])
        show_value(self.offcut_box, 100 * weighting["offcut_fraction"])
        with QSignalBlocker(self.scrap_box):
            self.scrap_box.setChecked(bool(weighting["count_cut_outs"]))
        self._refresh_processes(setup.get("processes", {}))
        catalogue = self._section("catalogue")
        strips = {**self.defaults["catalogue"]["strips"], **catalogue["strips"]}
        show_choice(self.kinds_box, next((k for k, kinds in enumerate(KINDS)
                                          if set(kinds) == set(catalogue["kinds"])), 0))
        show_choice(self.bend_box, catalogue["stations"])
        show_value(self.step_box, catalogue["outline_step_mm"] or 0.0)
        show_value(self.layers_box, catalogue["max_layers"])
        show_value(self.columns_box, strips["columns"])
        show_value(self.rows_box, strips["rows"])
        self.widths_edit.setText(" ".join(f"{w:g}" for w in strips["widths_mm"] or []))
        show_value(self.element_box, self.document.element_size)
        env, h = setup["envelope"], self.document.element_size
        nx, ny = round(env["width_mm"] / h), round(env["height_mm"] / h)
        text = self.tr("{nx} × {ny} elements").format(nx=nx, ny=ny)
        if nx * ny > MANY_ELEMENTS:
            text += self.tr(". This many make every part take long to check. Try larger elements "
                            "first.")
        self.mesh_label.setText(text)

    def _refresh_processes(self, given: dict[str, dict[str, Any]]) -> None:
        guesses = []
        for key, process in self.default_processes.items():
            own = given.get(key, {})
            on = bool(own.get("available", True))
            with QSignalBlocker(self.available[key]):
                self.available[key].setChecked(on)
            for rate in RATES:
                box = self.rates[key, rate]
                show_value(box, own.get(rate, process[rate]))
                box.setEnabled(on)
            if on and process["origin"] == "assumption" and not any(r in own for r in RATES):
                guesses.append(self.available[key].text())
        self.rates_note.setText(self.tr("Still rough guesses, please enter your own times: {names}"
                                        ).format(names=", ".join(guesses)) if guesses else "")
        self.rates_note.setVisible(bool(guesses))

    # ------------------------------------------------------------ plates

    def _refresh_stock(self) -> None:
        entries = self.document.setup["stock"]
        ticked = {e if isinstance(e, str) else e["id"] for e in entries}
        for entry in entries:
            if not isinstance(entry, str):
                self._plates[entry["id"]] = entry
            elif entry not in self._plates:  # the engine reports it as unknown
                self._plates[entry] = {"id": entry, "price_EUR_per_kg": 0.0}
        with QSignalBlocker(self.stock_list):
            chosen = self.stock_list.currentRow()
            self.stock_list.clear()
            for key, plate in self._plates.items():
                item = QListWidgetItem(describe(plate))
                item.setToolTip(describe(plate))
                item.setData(ID, key)
                item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                item.setCheckState(Qt.CheckState.Checked if key in ticked
                                   else Qt.CheckState.Unchecked)
                self.stock_list.addItem(item)
            self.stock_list.setCurrentRow(max(chosen, 0))

    def _entry(self, key: str) -> Any:
        """Plates of the library are listed by name, own ones in full."""
        plate = self._plates[key]
        return key if plate == fabrication.stock_library().get(key) else plate

    def _stock_ticked(self, item: QListWidgetItem) -> None:
        ticked = [self.stock_list.item(i) for i in range(self.stock_list.count())]
        self.document.set("stock", [self._entry(i.data(ID)) for i in ticked
                                    if i.checkState() == Qt.CheckState.Checked])

    def _add_plate(self) -> None:
        plate = {"id": "", "name": "", "material": {"id": "s235jr"}, "form": "plate",
                 "thickness_mm": 5.0, "price_EUR_per_kg": 2.0}
        dialog = PlateDialog(plate, self.library, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.put_plate(dialog.value())

    def _edit_plate(self) -> None:
        item = self.stock_list.currentItem()
        if item is None or "material" not in self._plates[item.data(ID)]:
            return
        dialog = PlateDialog(self._plates[item.data(ID)], self.library, self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.put_plate(dialog.value())

    def put_plate(self, plate: dict[str, Any]) -> None:
        """Add a plate, or replace the one with the same id, and tick it."""
        if not plate["id"]:
            number_ = next(n for n in range(1, len(self._plates) + 2)
                           if f"plate-{n}" not in self._plates)
            plate = {**plate, "id": f"plate-{number_}"}
        self._plates[plate["id"]] = plate
        entries = [e for e in self.document.setup["stock"]
                   if (e if isinstance(e, str) else e["id"]) != plate["id"]]
        self.document.set("stock", [*entries, self._entry(plate["id"])])

    def _widths_edited(self) -> None:
        words = self.widths_edit.text().replace(";", " ").replace(",", " ").split()
        try:
            widths = [float(w) for w in words]
        except ValueError:
            self._refresh()  # back to the last valid text
            return
        self.document.set_option("catalogue", "strips", "widths_mm", value=widths or None)


class PlateDialog(QDialog):
    def __init__(self, plate: dict[str, Any], library: dict[str, Any],
                 parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Plate"))
        self.plate, self.library = plate, library
        self.material = plate["material"]
        form = QFormLayout(self)
        self.name = QLineEdit(plate.get("name", plate["id"]))
        self.name.setPlaceholderText(self.tr("automatic"))
        self.material_box = QComboBox()
        for m in library["materials"]:
            self.material_box.addItem(m["name"], m["id"])
        self.material_box.addItem(self.tr("Custom material …"), "custom")
        show_choice(self.material_box, self.material.get("id", "custom"))
        self.material_box.activated.connect(self._choose_material)
        self.thickness = number(" mm", 0.01, 1e4, 2, 1.0)
        self.thickness.setValue(plate["thickness_mm"])
        self.price = number(" €/kg", 0.0, 1e6, 2, 0.5)
        self.price.setValue(plate["price_EUR_per_kg"])
        self.sheet = [number(" mm", 0.0, 1e6, 1, 100.0) for _ in range(2)]
        for box, value in zip(self.sheet, plate.get("sheet_mm") or (0.0, 0.0)):
            box.setSpecialValueText(self.tr("any"))
            box.setValue(value)
        form.addRow(self.tr("Name"), self.name)
        form.addRow(self.tr("Material"), self.material_box)
        form.addRow(self.tr("Thickness"), self.thickness)
        form.addRow(self.tr("Price"), self.price)
        form.addRow(self.tr("Sheet length"), self.sheet[0])
        form.addRow(self.tr("Sheet width"), self.sheet[1])
        form.addRow(_note(self.tr("No piece will be larger than the sheet. The size only counts "
                                  "if both sides are given.")))
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def _choose_material(self) -> None:
        chosen = self.material_box.currentData()
        if chosen != "custom":
            self.material = {"id": chosen}
            return
        dialog = MaterialDialog(self.material.get("custom"), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.material = {"custom": dialog.value()}
        show_choice(self.material_box, self.material.get("id", "custom"))

    def value(self) -> dict[str, Any]:
        out = {**self.plate, "material": self.material, "thickness_mm": self.thickness.value(),
               "price_EUR_per_kg": self.price.value()}
        material = (self.material["custom"]["name"] if "custom" in self.material
                    else self.material_box.currentText())
        out["name"] = self.name.text().strip() or f"{material}, {self.thickness.value():g} mm"
        out.pop("sheet_mm", None)
        if all(box.value() for box in self.sheet):
            out["sheet_mm"] = [box.value() for box in self.sheet]
        return out
