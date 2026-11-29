"""Transcript -> order actions.

Two interchangeable implementations behind one interface:
  * RuleExtractor: deterministic baseline, CPU-only, no training. It's the floor the
    fine-tuned model must beat, and the fallback if the model server is down.
  * LLMExtractor: fine-tuned small LLM (Qwen2.5-1.5B/3B + LoRA, scripts/train_extractor_sft.py)
    served by vLLM's OpenAI-compatible endpoint with JSON output.
Either way, actions are validated by dta.order before they touch the order.
"""
from __future__ import annotations

import json
import re
import urllib.request

from dta.core.menu import Menu
from dta.core.order import Action

QTY = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
       "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
SIZE_NUM = {"four": "4", "six": "6", "eight": "8", "ten": "10", "twelve": "12"}
CANCEL_CUES = ("scratch the", "take off the", "actually no", "cancel the", "remove the", "no more")
CORRECT_CUES = ("actually make", "make that", "make the", "wait", "no sorry", "change the", "instead")


class RuleExtractor:
    def __init__(self, menu: Menu):
        self.menu = menu
        self.surfaces = sorted(((s, it) for it in menu.items.values() for s in it.surface_forms),
                               key=lambda p: len(p[0]), reverse=True)
        self.sizes = sorted(menu.all_sizes(), key=len, reverse=True)

    def _mentions(self, text: str):
        found, taken = [], [False] * len(text)
        for s, it in self.surfaces:
            for m in re.finditer(rf"\b{re.escape(s)}\b", text):
                if not any(taken[m.start():m.end()]):
                    found.append((m.start(), m.end(), it))
                    for k in range(m.start(), m.end()):
                        taken[k] = True
        return sorted(found, key=lambda x: x[0])

    def extract(self, text: str, on_order: set[str] | None = None) -> list[Action]:
        """on_order: item ids already on the order from earlier turns, so that a correction or cancellation in a
        later turn ("no, make that two sunset stacks", "scratch the fries") edits the order instead of adding."""
        t = " " + re.sub(r"[^a-z0-9' ]+", " ", text.lower()) + " "
        t = re.sub(r"\s+", " ", t)
        # ASR writes sizes as words ("four-piece"); menu sizes are digits ("4 piece"). Without this the
        # number word was read as a quantity: "a four-piece tenders" -> 4 tenders, no size (seen with Parakeet).
        t = re.sub(r"\b(" + "|".join(SIZE_NUM) + r") piece\b", lambda m: f"{SIZE_NUM[m.group(1)]} piece", t)
        mentions = self._mentions(t)
        actions: list[Action] = []
        seen: set[str] = set(on_order or ())
        prev_end = 0
        for idx, (s, e, it) in enumerate(mentions):
            prefix = t[prev_end:s]
            nxt = mentions[idx + 1][0] if idx + 1 < len(mentions) else len(t)
            suffix = t[e:nxt]
            # local prefix = text after the last joiner, so "x and two y" gives qty 2 to y
            local = re.split(r"\b(?:and|plus|also)\b|,", prefix)[-1]
            size = next((z for z in self.sizes if re.search(rf"\b{re.escape(z)}\b", local) and z in it.sizes), None)
            if size is None:
                size = next((z for z in self.sizes if re.search(rf"^\s*(?:a |an )?{re.escape(z)}\b", suffix) and z in it.sizes), None)
            # strip size phrases first so "4 piece" isn't read as quantity 4
            local_q = local
            for z in self.sizes:
                local_q = re.sub(rf"\b{re.escape(z)}\b", " ", local_q)
            qtys = [QTY[w] for w in local_q.split() if w in QTY]
            qty = qtys[-1] if qtys else 1
            mods = [m for m in sorted(it.modifiers, key=len, reverse=True) if re.search(rf"\b{re.escape(m)}\b", suffix)]
            # avoid a modifier ("no onions") being read as a cancellation of a later item
            is_cancel = any(c in local for c in CANCEL_CUES)
            is_correct = any(c in local for c in CORRECT_CUES)
            if is_cancel and it.id in seen:
                actions.append(Action("remove", it.name))
            elif is_correct and it.id in seen:
                if size:
                    actions.append(Action("set_size", it.name, size=size))
                elif qtys:
                    actions.append(Action("set_qty", it.name, qty=qty))
                if mods:
                    actions.append(Action("add_mod", it.name, modifiers=mods))
            else:
                actions.append(Action("add", it.name, qty, size, mods))
                seen.add(it.id)
            prev_end = e
        return actions


class LLMExtractor:
    """Calls a fine-tuned extractor served with `vllm serve <merged_model> --port 8000`."""

    def __init__(self, menu: Menu, url: str = "http://localhost:8000/v1/chat/completions",
                 model: str = "extractor", fallback: RuleExtractor | None = None, timeout: float = 2.0):
        from dta.nlu.datagen import to_sft_record
        self.system = to_sft_record({"text": "", "actions": []}, menu)["messages"][0]["content"]
        self.url, self.model, self.timeout = url, model, timeout
        self.fallback = fallback or RuleExtractor(menu)

    def extract(self, text: str, on_order: set[str] | None = None) -> list[Action]:
        body = json.dumps({"model": self.model, "temperature": 0, "max_tokens": 400,
                           "response_format": {"type": "json_object"},
                           "messages": [{"role": "system", "content": self.system},
                                        {"role": "user", "content": text}]}).encode()
        try:
            req = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                content = json.loads(r.read())["choices"][0]["message"]["content"]
            return [Action.from_dict(a) for a in json.loads(content)["actions"]]
        except Exception:
            # degrade, don't break: a drive-thru can't hang because the model server hiccuped
            return self.fallback.extract(text, on_order)
