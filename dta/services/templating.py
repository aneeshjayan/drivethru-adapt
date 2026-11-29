"""Jinja2 templating for agent prompts and spoken phrases (shared by prompt-server and agent-server).

Templates are user-editable (console Prompt tab, POST /v1/prompts), so they render in a SandboxedEnvironment:
no attribute access to Python internals (`{{ ''.__class__ }}` raises SecurityError). StrictUndefined turns a typo
in a variable name into an error at save time instead of a silently empty prompt.
"""
from __future__ import annotations

import re

from jinja2 import StrictUndefined, TemplateError
from jinja2.sandbox import SandboxedEnvironment

ENV = SandboxedEnvironment(undefined=StrictUndefined, autoescape=False, keep_trailing_newline=False)
PRICE = re.compile(r"\$\s?\d|\b\d+(\.\d{2})?\s*(dollars|bucks|cents)\b", re.I)

# what a phrase may use at runtime; used to validate new phrase versions before they go live
SAMPLE_PHRASE_CONTEXT = {"brand": "Sunset Grill", "readback": "I have 1 Sunset Stack. Your total is $7.49.",
                         "party_size": 4, "time": "7:30 pm", "name": "Sam", "reservation_id": "R001",
                         "pending": "2 small Waffle Fries and 1 Firebird Sandwich with no pickles",
                         "item": "Waffle Fries"}


def spoken_brand(brand: str) -> str:
    """'Sunset Grill (fictional demo brand)' -> 'Sunset Grill': the agent says the name, not the annotation."""
    return re.sub(r"\s*\([^)]*\)", "", brand).strip()


def render(template: str, **ctx) -> str:
    out = ENV.from_string(template).render(**ctx)
    return re.sub(r"\n{3,}", "\n\n", out).strip()


def try_render(template: str, **ctx) -> str | None:
    """Render, or None if the template needs a variable that isn't in ctx (e.g. {{ readback }} at fetch time)."""
    try:
        return render(template, **ctx)
    except TemplateError:
        return None


def menu_context(menu: dict, tools: list[str]) -> dict:
    """The ONLY data a system prompt sees. No prices, by construction."""
    return {"brand": spoken_brand(menu["brand"]), "store_id": menu["store_id"], "tools": list(tools),
            "menu": [{"name": it["name"], "category": it["category"], "sizes": list(it["sizes"]),
                      "modifiers": list(it["modifiers"])} for it in menu["items"]]}


__all__ = ["ENV", "PRICE", "SAMPLE_PHRASE_CONTEXT", "TemplateError", "menu_context", "render", "spoken_brand",
           "try_render"]
