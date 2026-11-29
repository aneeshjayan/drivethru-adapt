"""Deterministic order state machine + validator.

Models propose *actions*; this module decides whether they are legal against the menu,
applies them, and computes totals. Prices are never produced by a model.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

from dta.core.menu import Menu


@dataclass
class LineItem:
    item_id: str
    name: str
    qty: int = 1
    size: str | None = None
    modifiers: list[str] = field(default_factory=list)

    def key(self) -> tuple:
        return (self.item_id, self.size, tuple(sorted(self.modifiers)))


@dataclass
class Action:
    """One structured intent emitted by an extractor (rule-based, fine-tuned SLM, or S2S tool call)."""
    op: str                      # add | remove | set_qty | set_size | add_mod | clear | done
    item: str | None = None      # surface name; resolved against menu
    qty: int | None = None
    size: str | None = None
    modifiers: list[str] = field(default_factory=list)

    @staticmethod
    def from_dict(d: dict) -> "Action":
        return Action(op=d["op"], item=d.get("item"), qty=d.get("qty"),
                      size=d.get("size"), modifiers=list(d.get("modifiers", [])))


@dataclass
class ValidationIssue:
    kind: str     # unknown_item | bad_size | bad_modifier | missing_size | bad_qty | not_in_order
    detail: str


class Order:
    def __init__(self, menu: Menu):
        self.menu = menu
        self.lines: list[LineItem] = []
        self.done = False

    # ---------- validation ----------
    def validate(self, a: Action) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        if a.op in {"clear", "done"}:
            return issues
        item = self.menu.by_name(a.item or "")
        if item is None:
            return [ValidationIssue("unknown_item", f"'{a.item}' is not on the menu")]
        if a.qty is not None and not (1 <= a.qty <= 20):
            issues.append(ValidationIssue("bad_qty", f"qty {a.qty} out of range"))
        if a.size and a.size not in item.sizes:
            issues.append(ValidationIssue("bad_size", f"{item.name} has no size '{a.size}'"))
        for m in a.modifiers:
            if m not in item.modifiers:
                issues.append(ValidationIssue("bad_modifier", f"{item.name} can't be '{m}'"))
        if a.op in {"remove", "set_qty", "set_size", "add_mod"} and self._find(item.id) is None:
            issues.append(ValidationIssue("not_in_order", f"{item.name} isn't in the order"))
        return issues

    def _find(self, item_id: str) -> LineItem | None:
        for ln in reversed(self.lines):
            if ln.item_id == item_id:
                return ln
        return None

    # ---------- application ----------
    def apply(self, a: Action) -> list[ValidationIssue]:
        issues = self.validate(a)
        if issues:
            return issues
        if a.op == "clear":
            self.lines.clear(); return []
        if a.op == "done":
            self.done = True; return []
        item = self.menu.by_name(a.item)
        ln = self._find(item.id)
        if a.op == "add":
            new = LineItem(item.id, item.name, a.qty or 1, a.size, sorted(a.modifiers))
            for existing in self.lines:
                if existing.key() == new.key():
                    existing.qty += new.qty
                    break
            else:
                self.lines.append(new)
        elif a.op == "remove":
            self.lines.remove(ln)
        elif a.op == "set_qty":
            ln.qty = a.qty or 1
        elif a.op == "set_size":
            ln.size = a.size
        elif a.op == "add_mod":
            ln.modifiers = sorted(set(ln.modifiers) | set(a.modifiers))
        return []

    def missing_slots(self) -> list[str]:
        """Questions the agent must still ask (e.g. size for sized items)."""
        out = []
        for ln in self.lines:
            item = self.menu.items[ln.item_id]
            if item.sizes and ln.size is None:
                out.append(f"What size {item.name}?")
        return out

    # ---------- output ----------
    def total(self) -> float:
        return round(sum(self.menu.price_line(l.item_id, l.size, l.modifiers, l.qty) for l in self.lines), 2)

    def canonical(self) -> list[dict]:
        """Order-independent canonical form used for exact-match scoring."""
        rows = [{"item_id": l.item_id, "qty": l.qty, "size": l.size, "modifiers": sorted(l.modifiers)}
                for l in self.lines]
        return sorted(rows, key=lambda r: (r["item_id"], str(r["size"]), r["modifiers"]))

    def readback(self) -> str:
        if not self.lines:
            return "Your order is empty."
        parts = []
        for l in self.lines:
            s = f"{l.qty} {l.size + ' ' if l.size else ''}{l.name}"
            if l.modifiers:
                s += " (" + ", ".join(l.modifiers) + ")"
            parts.append(s)
        return "I have " + "; ".join(parts) + f". Your total is ${self.total():.2f}."

    def to_json(self) -> str:
        return json.dumps({"lines": [asdict(l) for l in self.lines], "total": self.total()})
