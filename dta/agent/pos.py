"""Point-of-sale adapter boundary.

Every store runs a different POS (and the same POS configured differently per franchise).
The agent only ever talks to this interface; one adapter per POS vendor maps canonical
menu ids to that store's PLUs. Submissions carry an idempotency key so a network retry
never fires the same order to the kitchen twice.
"""
from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod


class POSAdapter(ABC):
    @abstractmethod
    def submit(self, store_id: str, lane: int, order_json: str, idempotency_key: str) -> dict: ...

    @abstractmethod
    def item_available(self, store_id: str, item_id: str) -> bool: ...


class MockPOS(POSAdapter):
    def __init__(self, out_of_stock: set[str] | None = None):
        self.out_of_stock = out_of_stock or set()
        self.tickets: dict[str, dict] = {}

    def submit(self, store_id, lane, order_json, idempotency_key):
        if idempotency_key in self.tickets:          # retry-safe
            return self.tickets[idempotency_key]
        ticket = {"ticket": f"T{len(self.tickets) + 1:04d}", "store": store_id, "lane": lane,
                  "order": json.loads(order_json), "status": "sent_to_kitchen"}
        self.tickets[idempotency_key] = ticket
        return ticket

    def item_available(self, store_id, item_id):
        return item_id not in self.out_of_stock


def idempotency_key(store_id: str, lane: int, session_id: str, order_json: str) -> str:
    return hashlib.sha256(f"{store_id}|{lane}|{session_id}|{order_json}".encode()).hexdigest()[:24]
