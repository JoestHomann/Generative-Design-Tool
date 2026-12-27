"""The setup being edited, with undo. Knows nothing about windows.

The setup stays a plain dictionary in the setup file format. Fields the user does not touch keep
exactly the value they had in the file.
"""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Callable
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from gdt import setup as engine_setup

Setup = dict[str, Any]
Kind = Literal["preserved", "keep_out", "support", "load"]

LISTS: dict[Kind, str] = {"preserved": "preserved_regions", "keep_out": "keep_out_regions",
                          "support": "supports"}
MAX_UNDO = 200


class UnreadableSetup(ValueError):
    """The file is not a setup this version can read. ``issues`` says why."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("\n".join(issues))


@dataclass(frozen=True)
class Item:
    """Points at one region, support or load of the setup."""

    kind: Kind
    index: int
    case: int = 0  # load case, for loads only

    @property
    def path(self) -> str:
        """The name the engine's messages use for this item."""
        if self.kind == "load":
            return f"load_cases[{self.case}].loads[{self.index}]"
        return f"{LISTS[self.kind]}[{self.index}]"


def new_setup() -> Setup:
    return {
        "schema_version": engine_setup.SCHEMA_VERSION,
        "envelope": {"width_mm": 120.0, "height_mm": 60.0, "thickness_mm": 5.0},
        "mesh": {"nx": 120, "ny": 60},
        "material": {"id": "al-7075-t6"},
        "material_budget": 0.5,
        "min_member_size_mm": 3.0,
        "preserved_regions": [],
        "keep_out_regions": [],
        "supports": [],
        "load_cases": [{"name": "Load case 1", "weight": 1.0, "loads": []}],
    }


def read_setup(path: Path) -> Setup:
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise UnreadableSetup([f"{path.name}: {err}"]) from err
    issues = engine_setup.format_issues(raw)
    if issues:
        raise UnreadableSetup(issues)
    setup: Setup = raw
    return setup


def square_mesh(width: float, height: float, size: float) -> tuple[int, int]:
    """Number of elements for square elements that fill the envelope exactly, with a size as
    close as possible to ``size``."""
    w, h = Fraction(repr(round(width, 9))), Fraction(repr(round(height, 9)))
    largest = Fraction(math.gcd(w.numerator * h.denominator, h.numerator * w.denominator),
                       w.denominator * h.denominator)
    exact = float(largest) / size
    parts = min((n for n in (math.floor(exact), math.ceil(exact)) if n >= 1),
                key=lambda n: abs(float(largest) / n - size), default=1)
    return int(w / largest) * parts, int(h / largest) * parts


class Document:
    def __init__(self, setup: Setup | None = None, path: Path | None = None):
        self._setup = copy.deepcopy(setup) if setup is not None else new_setup()
        self.path = path
        self._saved = copy.deepcopy(self._setup)
        self._undo: list[Setup] = []
        self._redo: list[Setup] = []
        self.changed: list[Callable[[], None]] = []  # called after every change

    # ------------------------------------------------------------ reading

    @property
    def setup(self) -> Setup:
        """The current setup. Do not modify it; use the methods below."""
        return self._setup

    @property
    def modified(self) -> bool:
        return self._setup != self._saved

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def element_size(self) -> float:
        return float(self._setup["envelope"]["width_mm"]) / int(self._setup["mesh"]["nx"])

    def items(self, case: int | None = None) -> list[Item]:
        """All regions and supports, and the loads of one load case (or of all)."""
        out = [Item(kind, i) for kind, key in LISTS.items()
               for i in range(len(self._setup.get(key, [])))]
        for c, load_case in enumerate(self._setup["load_cases"]):
            if case is None or c == case:
                out += [Item("load", i, c) for i in range(len(load_case["loads"]))]
        return out

    def get(self, item: Item) -> dict[str, Any]:
        value: dict[str, Any] = self._list(self._setup, item)[item.index]
        return value

    def exists(self, item: Item) -> bool:
        return item in self.items()

    def item_at_path(self, path: str) -> Item | None:
        return next((i for i in self.items() if i.path == path), None)

    @staticmethod
    def _list(setup: Setup, item: Item) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = (setup["load_cases"][item.case]["loads"]
                                     if item.kind == "load"
                                     else setup.setdefault(LISTS[item.kind], []))
        return out

    # ------------------------------------------------------------ changing

    def _change(self, edit: Callable[[Setup], None]) -> bool:
        after = copy.deepcopy(self._setup)
        edit(after)
        if after == self._setup:
            return False
        self._undo = [*self._undo[1 - MAX_UNDO:], self._setup]
        self._redo.clear()
        self._setup = after
        self._notify()
        return True

    def _notify(self) -> None:
        for callback in self.changed:
            callback()

    def add(self, kind: Kind, value: dict[str, Any], case: int = 0) -> Item:
        item = Item(kind, 0, case if kind == "load" else 0)
        self._change(lambda s: self._list(s, item).append(copy.deepcopy(value)))
        return Item(kind, len(self._list(self._setup, item)) - 1, item.case)

    def update(self, item: Item, changes: dict[str, Any]) -> None:
        self._change(lambda s: self._list(s, item)[item.index].update(changes))

    def remove(self, item: Item) -> None:
        self._change(lambda s: self._list(s, item).__delitem__(item.index))

    def set(self, key: str, value: Any) -> None:
        """Replace one top-level field, such as the material."""
        self._change(lambda s: s.__setitem__(key, copy.deepcopy(value)))

    def set_setting(self, key: str, value: Any) -> None:
        self._change(lambda s: s.setdefault("settings", {}).__setitem__(key, value))

    def set_envelope(self, *, element_size: float | None = None, **sides: float) -> None:
        """Change width_mm, height_mm, thickness_mm or the element size. The mesh follows with
        square elements."""
        size = element_size or self.element_size

        def edit(s: Setup) -> None:
            s["envelope"].update(sides)
            if element_size or "width_mm" in sides or "height_mm" in sides:
                nx, ny = square_mesh(s["envelope"]["width_mm"], s["envelope"]["height_mm"], size)
                s["mesh"].update(nx=nx, ny=ny)
        self._change(edit)

    def add_load_case(self) -> int:
        names = {c["name"] for c in self._setup["load_cases"]}
        number = next(n for n in range(1, len(names) + 2) if f"Load case {n}" not in names)
        self._change(lambda s: s["load_cases"].append(
            {"name": f"Load case {number}", "weight": 1.0, "loads": []}))
        return len(self._setup["load_cases"]) - 1

    def update_load_case(self, case: int, changes: dict[str, Any]) -> None:
        self._change(lambda s: s["load_cases"][case].update(changes))

    def remove_load_case(self, case: int) -> None:
        if len(self._setup["load_cases"]) > 1:
            self._change(lambda s: s["load_cases"].__delitem__(case))

    def undo(self) -> None:
        if self._undo:
            self._redo.append(self._setup)
            self._setup = self._undo.pop()
            self._notify()

    def redo(self) -> None:
        if self._redo:
            self._undo.append(self._setup)
            self._setup = self._redo.pop()
            self._notify()

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self._setup, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
        self.path = path
        self._saved = copy.deepcopy(self._setup)
        self._notify()

    def mark_unsaved(self) -> None:
        """For a setup that did not come from a file, such as a recovered one."""
        self._saved = {}
