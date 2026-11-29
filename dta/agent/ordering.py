"""Domain-aware ordering agent (cascaded path): ASR text -> grounding -> extractor -> order state -> reply.

Design rules:
  * The model proposes, the order state machine disposes. Prices/items come only from the menu.
  * Every turn emits a structured event (dta.analytics consumes these in real time).
  * Escalate to crew instead of looping: two consecutive failed turns -> handoff.
    A clean handoff is a better customer outcome than a third "sorry, can you repeat that?".
"""
from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import dataclass, field

from dta.asr.grounding import MenuGrounder
from dta.core.menu import Menu
from dta.core.order import Order
from dta.agent.pos import POSAdapter, idempotency_key

# "that's it" etc. with no item in the same turn: the customer is closing the order, not failing to be understood
CLOSING = re.compile(r"\b(that'?s (it|all|everything)|that'?ll be all|that will be all|nothing else|no thanks|"
                     r"i'?m good|that'?s good)\b")


@dataclass
class TurnResult:
    reply: str
    handoff: bool
    events: list[dict] = field(default_factory=list)


class OrderingAgent:
    def __init__(self, menu: Menu, extractor, pos: POSAdapter | None = None, lane: int = 1,
                 event_sink=None, grounding: bool = True, max_failures: int = 2):
        self.menu, self.extractor, self.pos, self.lane = menu, extractor, pos, lane
        self.grounder = MenuGrounder(menu) if grounding else None
        self.order = Order(menu)
        self.session = uuid.uuid4().hex[:10]
        self.failures, self.max_failures = 0, max_failures
        self.sink = event_sink or (lambda e: None)
        self.t0 = time.time()

    def _emit(self, kind: str, **data) -> dict:
        ev = {"ts": time.time(), "store": self.menu.store_id, "lane": self.lane,
              "session": self.session, "kind": kind, **data}
        self.sink(ev)
        return ev

    def handle(self, asr_text: str, asr_latency_ms: float | None = None) -> TurnResult:
        t = time.perf_counter()
        events = []
        text, fixes = (self.grounder.correct(asr_text) if self.grounder else (asr_text, []))
        if fixes:
            events.append(self._emit("grounding_fix", fixes=[f.__dict__ for f in fixes]))
        actions = self.extractor.extract(text, on_order={l.item_id for l in self.order.lines})
        rejected = []
        for a in actions:
            for issue in self.order.apply(a):
                rejected.append({"action": a.__dict__, "issue": issue.kind, "detail": issue.detail})
        if self.pos:
            for ln in self.order.lines:
                if not self.pos.item_available(self.menu.store_id, ln.item_id):
                    rejected.append({"action": {"item": ln.name}, "issue": "out_of_stock", "detail": ln.name})
            self.order.lines = [l for l in self.order.lines if self.pos.item_available(self.menu.store_id, l.item_id)]

        closing = not actions and bool(CLOSING.search(text.lower())) and bool(self.order.lines)
        understood = bool(actions) and len(rejected) < len(actions) or not text.strip() or closing
        self.failures = 0 if understood else self.failures + 1
        handoff = self.failures >= self.max_failures

        if closing:
            reply = f"Great. {self.order.readback()} Please pull forward to the window."
        elif handoff:
            reply = "Let me get a team member to help you with that, one moment."
        elif not actions and text.strip():
            # nothing usable was heard: ask again instead of reading back an unchanged (possibly empty) order
            reply = "Sorry, I didn't catch that. What can I get for you?"
        else:
            parts = []
            oos = [r["detail"] for r in rejected if r["issue"] == "out_of_stock"]
            if oos:
                parts.append(f"Sorry, we're out of {', '.join(oos)} right now.")
            if any(r["issue"] == "unknown_item" for r in rejected):
                parts.append("That one isn't on our menu.")
            q = self.order.missing_slots()
            parts.append(q[0] if q else self.order.readback() + " Anything else?")
            reply = " ".join(parts)

        latency = (time.perf_counter() - t) * 1000
        events.append(self._emit("turn", asr_text=asr_text, grounded_text=text,
                                 actions=[a.__dict__ for a in actions], rejected=rejected,
                                 handoff=handoff, nlu_latency_ms=round(latency, 2),
                                 asr_latency_ms=asr_latency_ms, order=json.loads(self.order.to_json())))
        if handoff:
            events.append(self._emit("handoff", reason=rejected[-1]["issue"] if rejected else "no_understanding"))
        return TurnResult(reply, handoff, events)

    def finish(self) -> dict | None:
        self.order.done = True
        dur = time.time() - self.t0
        ticket = None
        if self.pos and self.order.lines:
            oj = self.order.to_json()
            ticket = self.pos.submit(self.menu.store_id, self.lane, oj,
                                     idempotency_key(self.menu.store_id, self.lane, self.session, oj))
        self._emit("order_complete", contained=self.failures < self.max_failures,
                   total=self.order.total(), n_items=sum(l.qty for l in self.order.lines),
                   duration_s=round(dur, 2), ticket=ticket and ticket["ticket"])
        return ticket
