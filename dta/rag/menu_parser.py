"""Parse a menu document into the structured menu the tool-server serves (configs/menu.json schema).

Handles common layouts, line by line:
    BURGERS                                   category header (no price; ALL CAPS or ends with ':')
    Sunset Stack (aka the stack) ...... $7.49  item, alias, dotted leader, price
      Our classic double smash burger.        description (kept for retrieval)
      Options: no onions, extra cheese (+$0.50), add bacon (+$1.50)
    Waffle Fries  S $2.99 / M $3.49 / L $3.99  per-size prices
    Crispy Tenders  4pc $6.99 | 6pc $8.99      piece counts as sizes
JSON in the configs/menu.json schema and CSV (name, category, price[, sizes, modifiers]) are read directly.
Anything with a price that can't be read as an item becomes a warning instead of a guess.
"""
from __future__ import annotations

import csv
import io
import json
import re

PRICE = r"\$?\s?(\d{1,3}(?:\.\d{2}))"
SIZE_WORDS = {"s": "small", "sm": "small", "small": "small", "m": "medium", "md": "medium", "med": "medium",
              "medium": "medium", "reg": "regular", "regular": "regular", "l": "large", "lg": "large",
              "large": "large", "xl": "extra large", "kids": "kids"}
SIZE_TOKEN = r"(?:(\d+)\s?(?:pc|pcs|piece|pieces|ct|count)\b|\b(xl|kids|small|medium|large|regular|reg|med|sm|md|lg|s|m|l)\b)"
SIZED_PRICE = re.compile(SIZE_TOKEN + r"\s*[:\-]?\s*" + PRICE, re.I)
ANY_PRICE = re.compile(PRICE)
UPCHARGE = re.compile(r"\(\s*\+\s*\$?\s?(\d{1,3}(?:\.\d{2}))\s*\)")
OPTIONS = re.compile(r"^\s*(?:[-•*+]\s*)?(options?|add[- ]?ons?|extras?|modifiers?|choose|make it)\s*:\s*", re.I)
ALIAS = re.compile(r"\((?:aka|a\.k\.a\.|also)\s+([^)]+)\)", re.I)


def _size(m: re.Match) -> str:
    return f"{m.group(1)} piece" if m.group(1) else SIZE_WORDS[m.group(2).lower()]


def _clean_name(s: str) -> str:
    s = ALIAS.sub("", s)
    s = re.sub(r"[.·…_]{2,}", " ", s)                       # dotted leaders
    s = re.split(r"\s+[-–—|:]\s+", s)[0]                    # "Name - description"
    s = re.sub(r"[\s|:\-–—]+$", "", s).strip(" .,-")
    return re.sub(r"\s{2,}", " ", s)


def _slug(cat: str, i: int) -> str:
    return (re.sub(r"[^a-z]", "", cat.lower())[:3] or "itm") + f"{i:02d}"


def parse_menu(text: str, brand: str = "Uploaded Menu", store_id: str = "UP-0001") -> dict:
    """-> {"menu": <menu.json dict>, "warnings": [...], "items_meta": [{name, line, description}]}"""
    s = text.strip()
    if s.startswith("{"):
        try:
            d = json.loads(s)
            if isinstance(d, dict) and "items" in d:
                return {"menu": d, "warnings": [], "items_meta": []}
        except json.JSONDecodeError:
            pass
    first = s.splitlines()[0].lower() if s else ""
    if "," in first and "name" in first and "price" in first:
        return _parse_csv(s, brand, store_id)
    items, warnings, meta, mod_up = [], [], [], {}
    category, cur = "menu", None
    for ln_no, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        opt = OPTIONS.match(line)
        prices = ANY_PRICE.findall(line)
        if opt or (cur and line[0] in "-•*+" and not SIZED_PRICE.search(line)):
            if cur is None:
                warnings.append(f"line {ln_no}: options before any item: '{line}'")
                continue
            body = line[opt.end():] if opt else line.lstrip("-•*+ ")
            for part in re.split(r"[,;/]", body):
                up = UPCHARGE.search(part)
                name = UPCHARGE.sub("", part).strip(" .").lower()
                if name and len(name) <= 40:
                    cur["modifiers"].append(name)
                    if up:
                        mod_up[name] = float(up.group(1))
            continue
        if not prices:
            if len(line.split()) <= 4 and (line.isupper() or line.endswith(":")) and not cur_has_desc(line):
                category = line.rstrip(":").strip().lower()
                cur = None
            elif cur is not None:
                meta[-1]["description"] = (meta[-1].get("description", "") + " " + line).strip()
            continue
        sized = list(SIZED_PRICE.finditer(line))
        first_hit = min([m.start() for m in sized] + [ANY_PRICE.search(line).start()])
        name = _clean_name(line[:first_hit])
        if not name or len(name) > 60:
            warnings.append(f"line {ln_no}: price without a readable item name: '{line}'")
            continue
        alias = ALIAS.search(line[:first_hit])
        item = {"id": _slug(category, len(items) + 1), "name": name, "category": category,
                "aliases": [a.strip().lower() for a in alias.group(1).split(",")] if alias else [],
                "sizes": [], "modifiers": [], "price": None}
        if sized:
            sp = {_size(m): float(m.group(3)) for m in sized}
            item["sizes"] = list(sp)
            item["size_prices"] = sp
            item["price"] = min(sp.values())
        else:
            item["price"] = float(prices[0])
            if len(prices) > 1:
                warnings.append(f"line {ln_no}: '{name}' has {len(prices)} prices but no sizes; used the first")
        tail = line[first_hit:]
        bracket = re.search(r"\[([^\]]+)\]", tail)                 # inline "[no pickles, extra spicy]"
        if bracket:
            item["modifiers"] = [p.strip().lower() for p in bracket.group(1).split(",") if p.strip()]
        items.append(item)
        meta.append({"name": name, "line": ln_no})
        cur = item
    for it in items:
        it["modifiers"] = list(dict.fromkeys(it["modifiers"]))
    if not items:
        warnings.append("no items found: expected lines like 'Item name ... $7.49'")
    menu = {"brand": brand, "store_id": store_id, "items": items, "size_upcharge": {}, "modifier_upcharge": mod_up}
    return {"menu": menu, "warnings": warnings, "items_meta": meta}


def cur_has_desc(line: str) -> bool:
    """A short sentence ending in '.' is a description, not a category header."""
    return line.endswith(".")


def _parse_csv(text: str, brand: str, store_id: str) -> dict:
    items, warnings = [], []
    for i, row in enumerate(csv.DictReader(io.StringIO(text)), 1):
        row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
        try:
            price = float(row["price"].lstrip("$"))
        except (KeyError, ValueError):
            warnings.append(f"row {i}: missing or bad price")
            continue
        cat = row.get("category") or "menu"
        items.append({"id": _slug(cat, i), "name": row.get("name", f"item {i}"), "category": cat.lower(),
                      "price": price, "aliases": [a.strip().lower() for a in row.get("aliases", "").split("|") if a.strip()],
                      "sizes": [s.strip().lower() for s in row.get("sizes", "").split("|") if s.strip()],
                      "modifiers": [m.strip().lower() for m in row.get("modifiers", "").split("|") if m.strip()]})
    return {"menu": {"brand": brand, "store_id": store_id, "items": items, "size_upcharge": {}, "modifier_upcharge": {}},
            "warnings": warnings, "items_meta": []}
