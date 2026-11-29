"""Text extraction and chunking for uploaded menus.

Splitters (all take chunk_size / chunk_overlap in characters):
  item   one chunk per menu item (item line + its description/options), prefixed with its category; items longer
         than chunk_size are split. Best for menus: a query about one item retrieves exactly that item.
  lines  whole lines packed up to chunk_size, with chunk_overlap characters of trailing lines repeated
  fixed  plain character windows of chunk_size, stepping by chunk_size - chunk_overlap (baseline)
"""
from __future__ import annotations

import io
import json
import re

from dta.rag.menu_parser import ANY_PRICE, OPTIONS


def extract_text(filename: str, data: bytes) -> dict:
    """-> {"raw": what the parser reads (original JSON/CSV/text), "text": what retrieval indexes (readable lines)}"""
    name = filename.lower()
    if name.endswith(".pdf"):
        from pypdf import PdfReader
        t = "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
        return {"raw": t, "text": t}
    raw = data.decode("utf-8", errors="replace")
    if name.endswith(".json"):
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            return {"raw": raw, "text": raw}
        if isinstance(d, dict) and "items" in d:                  # menu.json schema -> readable lines for retrieval
            out = []
            for it in d["items"]:
                sz = " / ".join(f"{s} ${p:.2f}" for s, p in (it.get("size_prices") or {}).items())
                if not sz and it.get("sizes"):
                    sz = " / ".join(it["sizes"]) + f" from ${float(it['price']):.2f}"
                out.append(f"{it.get('category', 'menu').upper()}\n{it['name']} " + (sz or f"${float(it['price']):.2f}"))
                if it.get("aliases"):
                    out.append("Also called: " + ", ".join(it["aliases"]))
                if it.get("modifiers"):
                    out.append("Options: " + ", ".join(it["modifiers"]))
            return {"raw": raw, "text": "\n".join(out)}
    return {"raw": raw, "text": raw}


def _is_header(line: str) -> bool:
    s = line.strip()
    return bool(s) and not ANY_PRICE.search(s) and len(s.split()) <= 4 and (s.isupper() or s.endswith(":")) \
        and not s.endswith(".")


def chunk(text: str, splitter: str = "item", chunk_size: int = 400, chunk_overlap: int = 50) -> list[dict]:
    chunk_size = max(50, int(chunk_size))
    chunk_overlap = max(0, min(int(chunk_overlap), chunk_size - 10))
    if splitter == "fixed":
        step, out = chunk_size - chunk_overlap, []
        for i in range(0, max(1, len(text)), step):
            seg = text[i:i + chunk_size].strip()
            if seg:
                out.append({"text": seg, "start": i})
            if i + chunk_size >= len(text):
                break
        return out
    lines = [ln.rstrip() for ln in text.splitlines()]
    if splitter == "lines":
        out, cur, start = [], [], 0
        for ln in lines:
            if not ln.strip():
                continue
            if cur and sum(len(x) + 1 for x in cur) + len(ln) > chunk_size:
                out.append({"text": "\n".join(cur), "start": start})
                keep, n = [], 0
                for x in reversed(cur):                          # overlap: repeat trailing lines
                    if n + len(x) > chunk_overlap:
                        break
                    keep.insert(0, x)
                    n += len(x) + 1
                cur = keep
            cur.append(ln)
        if cur:
            out.append({"text": "\n".join(cur), "start": start})
        return out
    # item-aware
    out, category, cur = [], "", []

    def flush():
        if cur:
            body = "\n".join(cur)
            prefix = f"{category}: " if category else ""
            for i in range(0, len(body), chunk_size):
                out.append({"text": prefix + body[i:i + chunk_size], "start": 0})

    for ln in lines:
        s = ln.strip()
        if not s:
            continue
        if _is_header(s):
            flush()
            cur = []
            category = s.rstrip(":").title()
        elif ANY_PRICE.search(s) and not OPTIONS.match(s) and not s.startswith(("-", "•", "*", "+")):
            flush()
            cur = [s]
        else:
            cur.append(s)
    flush()
    return out


def strip_prices(text: str) -> str:
    """Retrieved chunks go to the LLM without prices (prices come only from the order system)."""
    return re.sub(r"\s*\(?\+?\s?\$\s?\d{1,3}(?:\.\d{2})?\)?", "", text)
