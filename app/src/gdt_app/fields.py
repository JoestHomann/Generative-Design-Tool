"""Input fields the setup panels share."""

from __future__ import annotations

from typing import Any

from PySide6.QtWidgets import (QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox, QFormLayout,
                               QLabel, QLineEdit, QSpinBox, QWidget)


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


