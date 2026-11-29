"""Speech-to-speech (S2S) arm: open full-duplex models, made safe for ordering.

The tension: full-duplex S2S models (NVIDIA PersonaPlex-7B, NemotronLabs VoiceChat-11B, Kyutai Moshi)
win on turn-taking, barge-in and back-channels, which is what makes a drive-thru feel human.
But open S2S models still trail on reasoning, and a voice that improvises can say a wrong price
or confirm an item that isn't on the menu. At a drive-thru that's a remake and a refund.

Hybrid design used here ("S2S for the conversation, deterministic for the money"):
  1. The S2S model owns the audio loop: listening, interruptions, small talk, clarifying questions.
  2. A streaming ASR sidecar (Parakeet/Whisper LoRA) transcribes the customer channel in parallel
     -> grounding -> extractor -> Order state machine. Order state is the source of truth.
     (VoiceChat can emit tool calls on its own channel; those are mapped to Actions and
     validated by the same state machine instead of the sidecar.)
  3. The current order state is injected into the S2S model's text/role prompt every turn.
  4. Money moments (readback, total, final confirmation) are spoken by deterministic TTS from
     Order.readback(), never by the S2S model.
  5. `audit_spoken` checks everything the S2S model *did* say against order state and the menu,
     which gives an S2S-specific eval metric: hallucinated items/prices per 100 turns.
"""
from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from dta.core.menu import Menu
from dta.core.order import Action, Order


@dataclass
class S2SOutput:
    audio: np.ndarray
    sr: int
    tool_calls: list[dict] = field(default_factory=list)   # e.g. VoiceChat tool channel
    text: str | None = None                                # model text stream if exposed


class S2SBackend(ABC):
    name = "abstract"

    @abstractmethod
    def respond(self, audio: np.ndarray, sr: int, role_prompt: str) -> S2SOutput: ...


class PersonaPlexBackend(S2SBackend):
    """NVIDIA PersonaPlex-7B (full duplex, voice + role-prompt conditioning; built on Moshi).

    Integration: run the server from github.com/NVIDIA/personaplex and stream 24 kHz frames over its
    websocket. The wire protocol is defined in that repo, so wire it from there rather than guessing.
    Pass `role_prompt` as the text persona prompt each turn.
    """
    name = "personaplex-7b"

    def __init__(self, url: str = "ws://localhost:8998"):
        self.url = url

    def respond(self, audio, sr, role_prompt):
        raise NotImplementedError("Connect to the PersonaPlex server (see class docstring).")


class NemotronVoiceChatBackend(S2SBackend):
    """NVIDIA NemotronLabs VoiceChat (~11B, full duplex, tool calls on a separate channel).
    Research-only license at time of writing: fine for an eval, check terms before any deployment."""
    name = "nemotron-voicechat"

    def respond(self, audio, sr, role_prompt):
        raise NotImplementedError("Serve via the NGC/HF model card instructions; map tool calls to Actions.")


def role_prompt(menu: Menu, order: Order) -> str:
    items = "; ".join(f"{it.name}" + (f" ({'/'.join(it.sizes)})" if it.sizes else "") for it in menu.items.values())
    current = order.readback() if order.lines else "empty"
    return (f"You are the friendly drive-thru order taker for {menu.brand}. Only these items exist: {items}. "
            f"Current order (authoritative, do not change it yourself): {current}. "
            "Never state prices or totals; say 'I'll read that back for you' and stop. "
            "If an item is not on the menu, say so and suggest the closest item. Keep replies under 12 words.")


def tool_calls_to_actions(calls: list[dict]) -> list[Action]:
    """Map S2S tool-channel calls like {"name":"add_item","arguments":{...}} to validated Actions."""
    op_map = {"add_item": "add", "remove_item": "remove", "set_quantity": "set_qty",
              "set_size": "set_size", "add_modifier": "add_mod", "finish_order": "done"}
    out = []
    for c in calls:
        op = op_map.get(c.get("name"))
        if op:
            a = c.get("arguments", {})
            out.append(Action(op, a.get("item"), a.get("qty"), a.get("size"), a.get("modifiers", [])))
    return out


@dataclass
class AuditResult:
    stated_prices: list[str]
    off_menu_mentions: list[str]
    not_in_order_confirmations: list[str]

    @property
    def violations(self) -> int:
        return len(self.stated_prices) + len(self.off_menu_mentions) + len(self.not_in_order_confirmations)


CONFIRM_CUES = ("got you", "i have", "added", "you got", "that's", "one ", "two ", "three ")
FOOD_WORDS = ("burger", "fries", "pizza", "taco", "nuggets", "shake", "sandwich", "wrap", "burrito", "salad", "soda", "coffee")


def audit_spoken(spoken: str, order: Order, menu: Menu) -> AuditResult:
    """Check what the S2S model said (transcribed from its output audio) against the source of truth."""
    s = spoken.lower()
    prices = re.findall(r"\$\s?\d+(?:\.\d{2})?|\b\d+\s+(?:dollars|bucks)\b", s)
    in_order = {l.item_id for l in order.lines}
    off_menu, unconfirmed = [], []
    known = {sf for it in menu.items.values() for sf in it.surface_forms}
    for w in FOOD_WORDS:
        if re.search(rf"\b{w}\b", s) and not any(w in k for k in known):
            off_menu.append(w)
    if any(c in s for c in CONFIRM_CUES):
        for it in menu.items.values():
            if any(re.search(rf"\b{re.escape(sf)}\b", s) for sf in it.surface_forms) and it.id not in in_order:
                unconfirmed.append(it.name)
    return AuditResult(prices, off_menu, unconfirmed)
