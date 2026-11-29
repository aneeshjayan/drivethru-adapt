"""tool-server: the only service that changes an order or a reservation, and the only source of prices.

    uvicorn dta.services.tool_server:app --port 8002

Every tool call is validated by the order state machine (dta.core.order) against the menu: unknown items, bad
sizes or modifiers come back as structured `issues`, never as silent changes. Order sessions can be FORKED (the
agent prepares a reply speculatively on a copy) and a fork can be ADOPTED when the customer's turn is final.

GET  /health
GET  /v1/menu                      items, sizes, modifiers (prices included; the prompt-server strips them)
GET  /v1/tools                     tool schemas (OpenAI function format) the LLM may call
POST /v1/sessions                  -> {session_id}
POST /v1/sessions/{sid}/fork       -> {session_id} copy
POST /v1/sessions/{sid}/adopt/{fork_id}
GET  /v1/sessions/{sid}/order      -> lines, total, readback, missing (questions still to ask)
POST /v1/tools/call                {session_id, name, arguments} -> {ok, result, issues}
"""
from __future__ import annotations

import copy
import json
import os
import uuid

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from dta.agent.pos import MockPOS, idempotency_key
from dta.core.menu import Menu
from dta.core.order import Action, Order

MENU = Menu.load(os.environ.get("DTA_MENU", "configs/menu.json"))
POS = MockPOS()
SESSIONS: dict[str, Order] = {}
RESERVATIONS: dict[str, dict] = {}

_item = {"type": "string", "description": "Menu item name exactly as on the menu"}
TOOLS = [
    {"name": "add_item", "description": "Add a menu item to the order.",
     "parameters": {"type": "object", "properties": {
         "item": _item, "quantity": {"type": "integer", "minimum": 1, "maximum": 20},
         "size": {"type": "string", "description": "Only if the item has sizes"},
         "modifiers": {"type": "array", "items": {"type": "string"}}}, "required": ["item"]}},
    {"name": "remove_item", "description": "Remove an item that is already on the order.",
     "parameters": {"type": "object", "properties": {"item": _item}, "required": ["item"]}},
    {"name": "set_size", "description": "Change the size of an item already on the order.",
     "parameters": {"type": "object", "properties": {"item": _item, "size": {"type": "string"}},
                    "required": ["item", "size"]}},
    {"name": "set_quantity", "description": "Change how many of an item already on the order.",
     "parameters": {"type": "object", "properties": {"item": _item, "quantity": {"type": "integer"}},
                    "required": ["item", "quantity"]}},
    {"name": "add_modifiers", "description": "Add modifiers (e.g. 'no onions') to an item already on the order.",
     "parameters": {"type": "object", "properties": {"item": _item, "modifiers": {"type": "array", "items": {"type": "string"}}},
                    "required": ["item", "modifiers"]}},
    {"name": "check_availability", "description": "Check whether a menu item is in stock.",
     "parameters": {"type": "object", "properties": {"item": _item}, "required": ["item"]}},
    {"name": "submit_order", "description": "Send the finished order to the kitchen. Only when the customer is done.",
     "parameters": {"type": "object", "properties": {}}},
    {"name": "make_reservation", "description": "Reserve a table.",
     "parameters": {"type": "object", "properties": {
         "name": {"type": "string"}, "party_size": {"type": "integer", "minimum": 1, "maximum": 20},
         "time": {"type": "string", "description": "e.g. '7:30 pm today'"}}, "required": ["name", "party_size", "time"]}},
    {"name": "cancel_reservation", "description": "Cancel a reservation by id.",
     "parameters": {"type": "object", "properties": {"reservation_id": {"type": "string"}}, "required": ["reservation_id"]}},
    {"name": "list_reservations", "description": "List current reservations.",
     "parameters": {"type": "object", "properties": {}}},
]

app = FastAPI(title="dta tool-server", version="1.0")


class ToolCall(BaseModel):
    session_id: str
    name: str
    arguments: dict = Field(default_factory=dict)


def _order(sid: str) -> Order:
    if sid not in SESSIONS:
        raise HTTPException(404, f"no session {sid}")
    return SESSIONS[sid]


def order_view(o: Order) -> dict:
    return {"lines": json.loads(o.to_json())["lines"], "total": o.total(), "canonical": o.canonical(),
            "readback": o.readback(), "missing": o.missing_slots(), "done": o.done}


@app.get("/health")
def health():
    return {"ok": True, "service": "tool-server", "sessions": len(SESSIONS), "menu_items": len(MENU.items)}


@app.get("/v1/menu")
def menu():
    return {"brand": MENU.brand, "store_id": MENU.store_id,
            "items": [{"id": it.id, "name": it.name, "aliases": list(it.aliases), "category": it.category,
                       "price": it.price, "sizes": list(it.sizes), "modifiers": list(it.modifiers),
                       "size_prices": dict(it.size_prices)} for it in MENU.items.values()],
            "size_upcharge": dict(MENU.size_upcharge), "modifier_upcharge": dict(MENU.modifier_upcharge)}


@app.put("/v1/menu")
def replace_menu(m: dict):
    """Make a new menu live (from the rag-server's parser, or configs/menu.json to restore). Validated first;
    open orders keep the menu they started with; every published menu is kept under data/menus/published/."""
    global MENU
    problems = []
    names = [str(it.get("name", "")).strip().lower() for it in m.get("items", [])]
    if not names:
        problems.append("menu has no items")
    if len(set(names)) != len(names):
        problems.append("duplicate item names")
    for it in m.get("items", []):
        if not it.get("name") or not isinstance(it.get("price"), (int, float)) or it["price"] <= 0:
            problems.append(f"item {it.get('name')!r}: needs a name and a positive price")
    try:
        new = Menu.from_dict(m)
    except (KeyError, TypeError, ValueError) as e:
        problems.append(f"not a valid menu: {type(e).__name__}: {e}")
    if problems:
        raise HTTPException(422, "; ".join(problems))
    from pathlib import Path
    import time as _t
    out = Path("data/menus/published")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{new.store_id}_{_t.strftime('%Y%m%d_%H%M%S')}.json").write_text(json.dumps(m, indent=1), encoding="utf-8")
    MENU = new
    return {"ok": True, "brand": MENU.brand, "store_id": MENU.store_id, "items": len(MENU.items)}


@app.get("/v1/tools")
def tools():
    return {"tools": [{"type": "function", "function": t} for t in TOOLS]}


@app.post("/v1/sessions")
def new_session():
    sid = uuid.uuid4().hex[:12]
    SESSIONS[sid] = Order(MENU)
    return {"session_id": sid}


@app.post("/v1/sessions/{sid}/fork")
def fork(sid: str):
    fid = uuid.uuid4().hex[:12]
    SESSIONS[fid] = copy.deepcopy(_order(sid))
    return {"session_id": fid}


@app.post("/v1/sessions/{sid}/adopt/{fork_id}")
def adopt(sid: str, fork_id: str):
    _order(sid)
    SESSIONS[sid] = SESSIONS.pop(fork_id) if fork_id in SESSIONS else _order(fork_id)
    return order_view(SESSIONS[sid])


@app.delete("/v1/sessions/{sid}")
def drop(sid: str):
    SESSIONS.pop(sid, None)
    return {"ok": True}


@app.get("/v1/sessions/{sid}/order")
def get_order(sid: str):
    return order_view(_order(sid))


def _apply(o: Order, action: Action) -> dict:
    issues = o.apply(action)
    return {"ok": not issues, "issues": [i.__dict__ for i in issues], "result": order_view(o)}


@app.post("/v1/tools/call")
def call(tc: ToolCall):
    a = tc.arguments
    if tc.name in ("make_reservation", "cancel_reservation", "list_reservations"):
        return _reservation(tc.name, a)
    o = _order(tc.session_id)
    if tc.name == "add_item":
        return _apply(o, Action("add", a.get("item"), a.get("quantity") or 1, a.get("size"), list(a.get("modifiers") or [])))
    if tc.name == "remove_item":
        return _apply(o, Action("remove", a.get("item")))
    if tc.name == "set_size":
        return _apply(o, Action("set_size", a.get("item"), size=a.get("size")))
    if tc.name == "set_quantity":
        return _apply(o, Action("set_qty", a.get("item"), qty=a.get("quantity")))
    if tc.name == "add_modifiers":
        return _apply(o, Action("add_mod", a.get("item"), modifiers=list(a.get("modifiers") or [])))
    if tc.name == "check_availability":
        it = MENU.by_name(a.get("item") or "")
        if it is None:
            return {"ok": False, "issues": [{"kind": "unknown_item", "detail": f"'{a.get('item')}' is not on the menu"}]}
        return {"ok": True, "issues": [], "result": {"item": it.name, "available": POS.item_available(MENU.store_id, it.id)}}
    if tc.name == "submit_order":
        if not o.lines:
            return {"ok": False, "issues": [{"kind": "empty_order", "detail": "nothing to submit"}]}
        if o.missing_slots():
            return {"ok": False, "issues": [{"kind": "missing_slots", "detail": "; ".join(o.missing_slots())}]}
        oj = o.to_json()
        ticket = POS.submit(MENU.store_id, 1, oj, idempotency_key(MENU.store_id, 1, tc.session_id, oj))
        o.done = True
        return {"ok": True, "issues": [], "result": {"ticket": ticket["ticket"], **order_view(o)}}
    raise HTTPException(400, f"unknown tool {tc.name}")


def _reservation(name: str, a: dict) -> dict:
    if name == "list_reservations":
        return {"ok": True, "issues": [], "result": {"reservations": list(RESERVATIONS.values())}}
    if name == "cancel_reservation":
        r = RESERVATIONS.pop(a.get("reservation_id", ""), None)
        return {"ok": r is not None, "issues": [] if r else [{"kind": "not_found", "detail": "no such reservation"}],
                "result": r}
    size = a.get("party_size")
    if not a.get("name") or not a.get("time") or not isinstance(size, int) or not 1 <= size <= 20:
        return {"ok": False, "issues": [{"kind": "bad_reservation", "detail": "need name, time and party size 1-20"}]}
    rid = f"R{len(RESERVATIONS) + 1:03d}"
    RESERVATIONS[rid] = {"reservation_id": rid, "name": a["name"], "party_size": size, "time": a["time"]}
    return {"ok": True, "issues": [], "result": RESERVATIONS[rid]}
