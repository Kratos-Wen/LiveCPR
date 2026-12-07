"""The rubric: 30 items, the corrective actions that group them, and the standards built from them."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

SEVERITY_RANK = {"formal": 0, "important": 1, "critical": 2}
STANDARDS = ("hospital", "cn_public", "aha_provider", "aha_lay", "consensus")
RATE_ITEM = 13
"""The compression rate is scored in its own channel, not by reminders."""


@dataclass(frozen=True)
class Item:
    """One row of the rubric.

    Attributes:
        number: Item number, 1 to 30.
        name: Short English name.
        severity: ``critical``, ``important`` or ``formal``.
        scope: ``deadline`` (a step that must happen before the next one), ``persistent``
            (a property of ongoing compressions) or ``event`` (a discrete action).
        correctable_until: Code of the moment at which a mistake of this item can no longer be
            corrected: ``P`` end of the current step, ``C`` end of the compression cycle,
            ``R`` resumption of compressions, ``S`` onset of the shock.
        standards: Names of the standards that include the item.
    """

    number: int
    name: str
    severity: str
    scope: str
    correctable_until: str
    standards: frozenset

    @property
    def rank(self) -> int:
        """Severity as a number: 2 critical, 1 important, 0 formal."""
        return SEVERITY_RANK[self.severity]


class Rubric:
    """Rubric items and corrective actions read from ``rubric.csv`` and ``actions.csv``.

    Args:
        root: The ``annotations`` directory of the dataset.
    """

    def __init__(self, root: str | Path):
        root = Path(root)
        self.items: dict[int, Item] = {}
        with open(root / "rubric.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                number = int(row["item"])
                self.items[number] = Item(
                    number=number,
                    name=row["name"],
                    severity=row["severity"],
                    scope=row["scope"],
                    correctable_until=row["correctable_until"],
                    standards=frozenset(s for s in STANDARDS if row[s] == "True"),
                )
        self.actions: dict[str, tuple[int, ...]] = {}
        self.grouped_by: dict[str, str] = {}
        with open(root / "actions.csv", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                self.actions[row["action"]] = tuple(int(i) for i in row["items"].split())
                self.grouped_by[row["action"]] = row["grouped_by"]
        self.action_of: dict[int, str] = {i: a for a, items in self.actions.items() for i in items}

    def scored_items(self, standard: str = "consensus") -> set[int]:
        """Items of a standard that are scored: its critical and important items."""
        if standard not in STANDARDS:
            raise ValueError(f"unknown standard {standard!r}; choose one of {STANDARDS}")
        return {n for n, item in self.items.items() if standard in item.standards and item.rank > 0}

    def scored_actions(self, standard: str = "consensus") -> dict[str, set[int]]:
        """Actions that hold at least one scored item, with those items. The rate action is included."""
        scored = self.scored_items(standard)
        out = {a: set(items) & scored for a, items in self.actions.items()}
        return {a: items for a, items in out.items() if items}
