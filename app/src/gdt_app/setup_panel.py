"""Exact values of the setup: the selected item, the part, its material and its load cases."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QGroupBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox,
                               QVBoxLayout, QWidget)

from gdt import materials
from gdt.setup import Settings

from .document import Document, Item

MANY_ELEMENTS = 300_000
ALLOWABLE_KEYS = ("product_form", "condition", "thickness_in", "basis")


def number(suffix: str = " mm", low: float = 0.0, high: float = 1e6, decimals: int = 3,
           step: float = 1.0) -> QDoubleSpinBox:
    box = QDoubleSpinBox()
    box.setRange(low, high)
    box.setDecimals(decimals)
    box.setSingleStep(step)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)  # tell about the finished number, not about every digit
    return box


def show_value(box: QDoubleSpinBox | QSpinBox, value: float) -> None:
    """Display a value without reporting it as an edit."""
    box.blockSignals(True)
    box.setValue(value)  # type: ignore[arg-type]
    box.blockSignals(False)


def show_choice(box: QComboBox, data: Any) -> None:
    box.blockSignals(True)
    box.setCurrentIndex(max(box.findData(data), 0))
    box.blockSignals(False)


class SetupPanel(QWidget):
    case_chosen = Signal(int)
    delete = Signal()  # the selected item

    def __init__(self, document: Document, parent: QWidget | None = None):
        super().__init__(parent)
        self.document = document
        self.library = materials.load_library()
        self.item: Item | None = None
        self.case = 0
        self._item_boxes: dict[str, QDoubleSpinBox | QComboBox] = {}
        layout = QVBoxLayout(self)
        self.item_group = QGroupBox()
        self.item_form = QFormLayout(self.item_group)
        layout.addWidget(self.item_group)
        layout.addWidget(self._part_group())
        layout.addWidget(self._optimization_group())
        layout.addWidget(self._material_group())
        layout.addWidget(self._loads_group())
        layout.addWidget(self._settings_group())
        layout.addStretch(1)
        self.show_item(None)
        self.refresh()

    # ------------------------------------------------------------ building

    def _part_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Part"))
        form = QFormLayout(group)
        self.width_box, self.height_box = number(low=0.001), number(low=0.001)
        self.thickness_box = number(low=0.001)
        for box, key in ((self.width_box, "width_mm"), (self.height_box, "height_mm"),
                         (self.thickness_box, "thickness_mm")):
            box.valueChanged.connect(lambda v, k=key: self.document.set_envelope(**{k: v}))
        form.addRow(self.tr("Width"), self.width_box)
        form.addRow(self.tr("Height"), self.height_box)
        form.addRow(self.tr("Thickness"), self.thickness_box)
        return group

    def _optimization_group(self) -> QGroupBox:
        """What only the topology optimization needs, apart from the part itself."""
        group = QGroupBox(self.tr("Optimization"))
        form = QFormLayout(group)
        self.element_box = number(low=0.001, step=0.5)
        self.mesh_label = QLabel()
        self.mesh_label.setWordWrap(True)
        self.budget_box = number(" %", 0.1, 100.0, 1, 5.0)
        self.member_box = number(step=0.5)
        self.member_box.setToolTip(self.tr("Thinnest strut the optimizer should make"))
        self.element_box.valueChanged.connect(
            lambda v: self.document.set_envelope(element_size=v))
        self.budget_box.valueChanged.connect(
            lambda v: self.document.set("material_budget", round(v / 100, 6)))
        self.member_box.valueChanged.connect(
            lambda v: self.document.set("min_member_size_mm", v))
        form.addRow(self.tr("Material budget"), self.budget_box)
        form.addRow(self.tr("Minimum member size"), self.member_box)
        form.addRow(self.tr("Element size"), self.element_box)
        form.addRow(self.mesh_label)
        return group

    def _material_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Material"))
        layout = QVBoxLayout(group)
        self.material_box = QComboBox()
        self.allowable_box = QComboBox()
        self.allowable_box.setToolTip(self.tr("Strength values for the stress check"))
        for box in (self.material_box, self.allowable_box):
            box.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            box.setMinimumContentsLength(18)
        for m in self.library["materials"]:
            self.material_box.addItem(m["name"], m["id"])
        self.material_box.addItem(self.tr("Custom material …"), "custom")
        self.material_box.activated.connect(self._choose_material)
        self.allowable_box.activated.connect(self._choose_allowable)
        self.material_label = QLabel()
        self.material_label.setWordWrap(True)
        self.edit_material = QPushButton(self.tr("Edit custom material …"))
        self.edit_material.clicked.connect(self._edit_custom)
        for widget in (self.material_box, self.allowable_box, self.material_label,
                       self.edit_material):
            layout.addWidget(widget)
        return group

    def _loads_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Load cases"))
        layout = QVBoxLayout(group)
        row = QHBoxLayout()
        self.case_box = QComboBox()
        self.case_box.activated.connect(self.case_chosen)
        self.add_case = QPushButton(self.tr("Add"))
        self.add_case.clicked.connect(
            lambda: self.case_chosen.emit(self.document.add_load_case()))
        self.remove_case = QPushButton(self.tr("Remove"))
        self.remove_case.clicked.connect(lambda: self.document.remove_load_case(self.case))
        row.addWidget(self.case_box, 1)
        row.addWidget(self.add_case)
        row.addWidget(self.remove_case)
        layout.addLayout(row)
        form = QFormLayout()
        self.case_name = QLineEdit()
        self.case_name.editingFinished.connect(
            lambda: self.document.update_load_case(self.case, {"name": self.case_name.text()}))
        self.case_weight = number("", 0.0, 1e6, 3, 0.1)
        self.case_weight.setToolTip(self.tr("How much this load case counts compared with others"))
        self.case_weight.valueChanged.connect(
            lambda v: self.document.update_load_case(self.case, {"weight": v}))
        form.addRow(self.tr("Name"), self.case_name)
        form.addRow(self.tr("Weight"), self.case_weight)
        layout.addLayout(form)
        return group

    def _settings_group(self) -> QGroupBox:
        group = QGroupBox(self.tr("Stress check and run"))
        form = QFormLayout(group)
        self.settings_boxes: dict[str, QDoubleSpinBox | QSpinBox] = {
            "factor_of_safety": number("", 1.0, 100.0, 2, 0.1),
            "fitting_factor": number("", 1.0, 100.0, 2, 0.05)}
        iterations = QSpinBox()
        iterations.setRange(1, 100_000)
        iterations.setKeyboardTracking(False)
        self.settings_boxes["max_iterations"] = iterations
        names = {"factor_of_safety": self.tr("Factor of safety"),
                 "fitting_factor": self.tr("Fitting factor"),
                 "max_iterations": self.tr("Most iterations per mesh")}
        for key, box in self.settings_boxes.items():
            box.valueChanged.connect(lambda v, k=key: self.document.set_setting(k, v))
            form.addRow(names[key], box)
        return group

    # ------------------------------------------------------------ showing the document

    def refresh(self) -> None:
        setup = self.document.setup
        env = setup["envelope"]
        show_value(self.width_box, env["width_mm"])
        show_value(self.height_box, env["height_mm"])
        show_value(self.thickness_box, env["thickness_mm"])
        show_value(self.element_box, self.document.element_size)
        show_value(self.budget_box, 100 * setup["material_budget"])
        show_value(self.member_box, setup["min_member_size_mm"])
        nx, ny = setup["mesh"]["nx"], setup["mesh"]["ny"]
        text = self.tr("{nx} × {ny} elements").format(nx=nx, ny=ny)
        if nx * ny > MANY_ELEMENTS:
            text += self.tr(". This many can take half an hour and several GB of memory. If the "
                            "size cannot be made larger, round width and height.")
        self.mesh_label.setText(text)
        settings = {**Settings().__dict__, **setup.get("settings", {})}
        for key, box in self.settings_boxes.items():
            show_value(box, settings[key])
        self._refresh_material()
        self._refresh_cases()
        self.show_item(self.item if self.item and self.document.exists(self.item) else None)

    def _refresh_material(self) -> None:
        spec = self.document.setup["material"]
        custom = "custom" in spec
        show_choice(self.material_box, "custom" if custom else spec["id"])
        self.edit_material.setVisible(custom)
        entry = next((m for m in self.library["materials"] if m["id"] == spec.get("id")), None)
        allowables = (entry or {}).get("design_allowables") or []
        self.allowable_box.clear()
        for a in allowables:
            self.allowable_box.addItem(
                f"{a['product_form']}, {a['condition']}, {a['thickness_in']} in, "
                f"{a['basis']}-basis", {k: a[k] for k in ALLOWABLE_KEYS})
        self.allowable_box.setVisible(bool(allowables))
        if allowables:
            wanted = spec.get("allowable")
            chosen = entry["default_allowable"] if entry and not wanted else next(
                (i for i, a in enumerate(allowables)
                 if all(str(a.get(k)) == str(v) for k, v in (wanted or {}).items())), -1)
            self.allowable_box.setCurrentIndex(chosen)
        try:
            material = materials.resolve(spec, self.library)
        except (materials.MaterialError, KeyError, TypeError) as err:
            self.material_label.setText(str(err))
            return
        lines = [self.tr("E {e:g} GPa, density {rho:g} kg/m³").format(
            e=round(material.youngs_modulus_MPa / 1000, 2), rho=material.density_kg_m3)]
        if material.allowables:
            lines.append(self.tr("Yield {y:.0f} MPa, ultimate {u:.0f} MPa").format(
                y=material.allowables.yield_MPa, u=material.allowables.ultimate_MPa))
        self.material_label.setText("\n".join([*lines, *material.warnings]))

    def _refresh_cases(self) -> None:
        cases = self.document.setup["load_cases"]
        self.case = min(self.case, max(len(cases) - 1, 0))
        self.case_box.clear()
        for case in cases:
            self.case_box.addItem(case["name"])
        self.case_box.setCurrentIndex(self.case)
        self.remove_case.setEnabled(len(cases) > 1)
        if cases:
            self.case_name.setText(cases[self.case]["name"])
            show_value(self.case_weight, cases[self.case]["weight"])

    def set_case(self, case: int) -> None:
        self.case = case
        self._refresh_cases()

    # ------------------------------------------------------------ the selected item

    def show_item(self, item: Item | None) -> None:
        fields = self._fields(item)
        if item is None or item != self.item or set(fields) != set(self._item_boxes):
            self.item = item
            self._build_item(item, fields)
        if item is not None:
            value = self.document.get(item)
            for key, box in self._item_boxes.items():
                if isinstance(box, QComboBox):
                    show_choice(box, value[key])
                else:
                    show_value(box, value[key])

    def _fields(self, item: Item | None) -> dict[str, str]:
        if item is None:
            return {}
        value = self.document.get(item)
        if value.get("shape") == "circle":
            return {"cx_mm": self.tr("Centre x"), "cy_mm": self.tr("Centre y"),
                    "r_mm": self.tr("Radius")}
        if item.kind != "load":
            out = {"x_mm": self.tr("Left"), "y_mm": self.tr("Bottom"),
                   "width_mm": self.tr("Width"), "height_mm": self.tr("Height")}
            return {**out, "fix": self.tr("Holds")} if item.kind == "support" else out
        where = ({"edge": self.tr("Edge"), "from_mm": self.tr("From"), "to_mm": self.tr("To")}
                 if value["type"] == "edge" else {"x_mm": "x", "y_mm": "y"})
        return {**where, "fx_N": self.tr("Force to the right"), "fy_N": self.tr("Force upwards")}

    def _build_item(self, item: Item | None, fields: dict[str, str]) -> None:
        while self.item_form.rowCount():
            self.item_form.removeRow(0)
        self._item_boxes = {}
        self.item_group.setVisible(item is not None)
        if item is None:
            return
        self.item_group.setTitle({
            "preserved": self.tr("Preserved region"), "keep_out": self.tr("Keep-out region"),
            "support": self.tr("Support"), "load": self.tr("Load")}[item.kind])
        choices = {"fix": [("xy", self.tr("x and y")), ("x", self.tr("x only")),
                           ("y", self.tr("y only"))],
                   "edge": [(e, self.tr(e)) for e in ("left", "right", "bottom", "top")]}
        for key, label in fields.items():
            box: QDoubleSpinBox | QComboBox
            if key in choices:
                box = QComboBox()
                for data, text in choices[key]:
                    box.addItem(text, data)
                box.activated.connect(lambda _, k=key, b=box: self._edit(k, b.currentData()))
            else:
                force = key.endswith("_N")
                box = number(" N" if force else " mm", -1e9 if force else -1e6,
                             1e9 if force else 1e6, step=100.0 if force else 1.0)
                box.valueChanged.connect(lambda v, k=key: self._edit(k, v))
            self._item_boxes[key] = box
            self.item_form.addRow(label, box)
        remove = QPushButton(self.tr("Delete"))
        # queued, because deleting the item also deletes this button
        remove.clicked.connect(self.delete, Qt.ConnectionType.QueuedConnection)
        self.item_form.addRow(remove)

    def _edit(self, key: str, value: Any) -> None:
        if self.item is not None:
            self.document.update(self.item, {key: value})

    # ------------------------------------------------------------ material

    def _choose_material(self) -> None:
        chosen = self.material_box.currentData()
        if chosen == "custom":
            self._edit_custom()
        else:
            self.document.set("material", {"id": chosen})

    def _choose_allowable(self) -> None:
        spec = self.document.setup["material"]
        self.document.set("material", {"id": spec["id"],
                                       "allowable": self.allowable_box.currentData()})

    def _edit_custom(self) -> None:
        dialog = MaterialDialog(self.document.setup["material"].get("custom"), self)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.document.set("material", {"custom": dialog.value()})
        self._refresh_material()


class MaterialDialog(QDialog):
    def __init__(self, custom: dict[str, Any] | None, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(self.tr("Custom material"))
        custom = custom or {"name": self.tr("My material"), "youngs_modulus_GPa": 70.0,
                            "poissons_ratio": 0.33, "density_kg_m3": 2700.0}
        form = QFormLayout(self)
        self.name = QLineEdit(custom["name"])
        self.boxes = {
            "youngs_modulus_GPa": number(" GPa", 0.001, 1e4),
            "poissons_ratio": number("", 0.0, 0.49, 3, 0.01),
            "density_kg_m3": number(" kg/m³", 0.001, 1e5, 1, 10),
            "yield_MPa": number(" MPa", 0.0, 1e5, 1, 10),
            "ultimate_MPa": number(" MPa", 0.0, 1e5, 1, 10)}
        labels = (self.tr("Young's modulus"), self.tr("Poisson's ratio"), self.tr("Density"),
                  self.tr("Yield strength"), self.tr("Ultimate strength"))
        form.addRow(self.tr("Name"), self.name)
        for (key, box), label in zip(self.boxes.items(), labels):
            box.setValue(custom.get(key, 0.0))
            form.addRow(label, box)
        for key in ("yield_MPa", "ultimate_MPa"):
            self.boxes[key].setSpecialValueText(self.tr("unknown"))
        note = QLabel(self.tr("The stress check needs both strengths. Without them it reports "
                              "stresses but no margins."))
        note.setWordWrap(True)
        form.addRow(note)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok
                                   | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        form.addRow(buttons)

    def value(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name.text().strip() or self.tr("My material")}
        out.update({k: b.value() for k, b in self.boxes.items()})
        if not (out["yield_MPa"] and out["ultimate_MPa"]):
            del out["yield_MPa"], out["ultimate_MPa"]
        return out


