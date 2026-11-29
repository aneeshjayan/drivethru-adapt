"""Menu catalog: the single source of truth for item names, prices and allowed modifiers.

Nothing downstream (LLM, S2S model, TTS) is allowed to invent an item or a price;
everything is resolved against this table.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class MenuItem:
    id: str
    name: str
    category: str
    price: float
    aliases: tuple[str, ...] = ()
    sizes: tuple[str, ...] = ()
    modifiers: tuple[str, ...] = ()
    size_prices: tuple[tuple[str, float], ...] = ()   # optional per-item size prices (uploaded menus); else
                                                      # Menu.size_upcharge applies

    @property
    def surface_forms(self) -> tuple[str, ...]:
        return (self.name.lower(),) + tuple(a.lower() for a in self.aliases)


@dataclass
class Menu:
    brand: str
    store_id: str
    items: dict[str, MenuItem]
    size_upcharge: dict[str, float] = field(default_factory=dict)
    modifier_upcharge: dict[str, float] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Menu":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def from_dict(cls, raw: dict) -> "Menu":
        items = {
            it["id"]: MenuItem(
                id=it["id"], name=it["name"], category=it["category"], price=float(it["price"]),
                aliases=tuple(it.get("aliases", [])), sizes=tuple(it.get("sizes", [])),
                modifiers=tuple(it.get("modifiers", [])),
                size_prices=tuple((k, float(v)) for k, v in (it.get("size_prices") or {}).items()),
            )
            for it in raw["items"]
        }
        return cls(raw["brand"], raw["store_id"], items,
                   raw.get("size_upcharge", {}), raw.get("modifier_upcharge", {}))

    def by_name(self, name: str) -> MenuItem | None:
        n = name.lower().strip()
        for it in self.items.values():
            if n in it.surface_forms:
                return it
        return None

    def all_sizes(self) -> set[str]:
        return {s for it in self.items.values() for s in it.sizes}

    def all_modifiers(self) -> set[str]:
        return {m for it in self.items.values() for m in it.modifiers}

    def keyterms(self) -> list[str]:
        """Vocabulary to bias ASR (keyterm prompting / hotwords / Whisper initial prompt)."""
        terms = set()
        for it in self.items.values():
            terms.update(it.surface_forms)
            terms.update(m.lower() for m in it.modifiers)
        return sorted(terms, key=len, reverse=True)

    def price_line(self, item_id: str, size: str | None, modifiers: list[str], qty: int) -> float:
        it = self.items[item_id]
        sp = dict(it.size_prices)
        unit = sp[size] if size in sp else it.price + self.size_upcharge.get(size or "", 0.0)
        unit += sum(self.modifier_upcharge.get(m, 0.0) for m in modifiers)
        return round(unit * qty, 2)
