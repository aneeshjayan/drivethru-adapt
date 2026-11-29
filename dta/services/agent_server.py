"""agent-server: loads the models (ASR, TTS, LLM) and runs the agent turn against prompt-server + tool-server.

    DTA_TOOL_URL=http://127.0.0.1:8002 DTA_PROMPT_URL=http://127.0.0.1:8001 \
    DTA_LLM=Qwen/Qwen2.5-1.5B-Instruct uvicorn dta.services.agent_server:app --port 8000

Env: DTA_LLM (HF id, or "none" = rule extractor only), DTA_LLM_BACKEND (vllm | hf), DTA_LLM_URL (OpenAI base
     of the vLLM server), DTA_LLM_DEVICE (cuda|cpu, hf backend only), DTA_LLM_MAX_S (generation budget, default
     15 s), DTA_LLM_POLICY (rules_first | llm_first), DTA_ASR_DEVICE (cpu|cuda), DTA_LOAD_ASR=1, DTA_LOAD_TTS=1,
     DTA_TTS_DEVICE (cpu when vLLM owns the 6 GB GPU), DTA_PROMPT (default drive_thru), DTA_PROMPT_VERSION.
Hugging Face generate on this GPU takes 7-16 s per LLM turn. vLLM (WSL) keeps the system prompt in its prefix
cache, so later turns only prefill the new customer line. SGLang does not run here: this Quadro is compute
capability 7.5, and current SGLang kernels are built for 8.0 and newer.

A turn: prompt (prompt-server) + tool schemas (tool-server) + current order + customer text -> LLM proposes tool
calls -> tool-server validates and applies them -> a factual line is built from that order state. The model
then says that line in its own words. A price or an item that is not in the facts is dropped and the factual
line is spoken instead.
If the LLM is off, fails, or proposes nothing usable, the rule extractor's actions become the same tool calls.

GET  /health
POST /v1/sessions                 -> {session_id}
POST /v1/sessions/{sid}/fork      -> {session_id}    (speculative reply on a copy; the voice client adopts it)
POST /v1/turn                     {session_id, text} -> {reply, tool_calls, source, issues, order, timings}
GET  /v1/sessions/{sid}/order
POST /v1/asr                      raw float32 16 kHz mono bytes -> {text, ms}
POST /v1/tts                      {text} -> {clauses: [{text, audio_b64 (float32 16 kHz), synth_ms, cached}]}
"""
from __future__ import annotations

import base64
import json
import os
import re
import time
from contextlib import asynccontextmanager

from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from dta.agent.ordering import CLOSING
from dta.asr.grounding import MenuGrounder
from dta.core.menu import Menu
from dta.nlu.extractor import RuleExtractor
from dta.services.clients import PromptClient, ToolClient
from dta.services.templating import TemplateError, render, spoken_brand

WEB_DIR = Path(__file__).resolve().parents[2] / "web"
YES = re.compile(r"^(yes|yeah|yep|yup|ya|correct|right|that'?s right|that'?s correct|sure|sounds good|perfect|"
                 r"ok|okay|exactly|uh huh|mhm|you got it|confirm)\b")
NO = re.compile(r"^(no|nope|nah|wrong|that'?s wrong|not quite|not right|cancel that|never ?mind)\b")
OPS_TO_TOOL = {"add": "add_item", "remove": "remove_item", "set_size": "set_size", "set_qty": "set_quantity",
               "add_mod": "add_modifiers"}


# ------------------------------------------------------------------ LLM
class ToolCallingLLM:
    """Qwen2.5-Instruct via transformers; tool calls parsed from its <tool_call>{...}</tool_call> blocks."""

    def __init__(self, model_id: str, device: str = "cuda", max_new_tokens: int = 160, max_time_s: float = 4.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device, self.max_new_tokens, self.model_id = torch, device, max_new_tokens, model_id
        self.max_time_s = max_time_s
        self.tok = AutoTokenizer.from_pretrained(model_id)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.m = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    def propose(self, system: str, user: str, tools: list[dict]) -> tuple[list[dict], str]:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        ids = self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, return_tensors="pt")
        ids = ids.to(self.device)
        with self.torch.no_grad():
            # max_time: a voice turn can't wait for a slow generation; a cut-off answer has no complete
            # <tool_call> block and the caller falls back to the rule extractor
            out = self.m.generate(ids, attention_mask=self.torch.ones_like(ids), max_new_tokens=self.max_new_tokens,
                                  do_sample=False, pad_token_id=self.tok.eos_token_id, max_time=self.max_time_s)
        text = self.tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
        return parse_tool_calls(text), text


def calls_from_chat_message(message: dict) -> tuple[list[dict], str]:
    """OpenAI chat message -> {name, arguments} calls. vLLM fills tool_calls when its hermes parser is on;
    otherwise Qwen leaves <tool_call> JSON in the message content."""
    calls = []
    for tc in message.get("tool_calls") or []:
        fn = tc.get("function") or {}
        args = fn.get("arguments") if fn.get("arguments") is not None else {}
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                args = {}
        if fn.get("name"):
            calls.append({"name": fn["name"], "arguments": args if isinstance(args, dict) else {}})
    content = message.get("content") or ""
    if not calls and content:
        calls = parse_tool_calls(content)
    return calls, content or (json.dumps(calls) if calls else "")


class OpenAIToolLLM:
    """propose() against a vLLM OpenAI server. The weights stay in that process (WSL), so the agent
    server does not put a second copy of Qwen on the 6 GB GPU."""

    def __init__(self, model_id: str, base_url: str, max_new_tokens: int = 160, max_time_s: float = 15.0):
        self.model_id, self.base_url = model_id, base_url.rstrip("/")
        self.max_new_tokens, self.max_time_s = max_new_tokens, max_time_s

    def propose(self, system: str, user: str, tools: list[dict]) -> tuple[list[dict], str]:
        import httpx
        payload = {"model": self.model_id,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "tools": [{"type": "function", "function": t} for t in tools],
                   "tool_choice": "auto", "temperature": 0, "max_tokens": self.max_new_tokens}
        r = httpx.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.max_time_s)
        r.raise_for_status()
        return calls_from_chat_message(r.json()["choices"][0]["message"])

    def say(self, facts: str, customer: str, menu_context: str = "", holds: list[str] | None = None) -> str:
        """One short spoken reply. Tools already decided the facts; this call only phrases them."""
        import httpx
        system = ("You are the drive-thru order taker, talking to the customer. "
                  "Say one or two short sentences and nothing else. Sound like a person, not a script. "
                  "Use only the facts and the retrieved menu. Do not add items, sizes, names, times, or prices.")
        if holds:
            listed = "\n".join(f"- {h}" for h in holds)
            system += (" You may begin with one of these hold lines, copied exactly, and only when you need "
                       "to check the menu or the order. If you can answer right away, begin with none of them:\n"
                       + listed)
        user = f"Facts:\n{facts}\n\nCustomer said: {customer}"
        if menu_context.strip():
            user = "Menu retrieved for this turn:\n" + menu_context.strip() + "\n\n" + user
        payload = {"model": self.model_id,
                   "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
                   "temperature": 0.4, "max_tokens": 80}
        r = httpx.post(f"{self.base_url}/chat/completions", json=payload, timeout=self.max_time_s)
        r.raise_for_status()
        return (r.json()["choices"][0]["message"].get("content") or "").strip()


def order_summary(order: dict) -> str:
    """The order as the LLM sees it: items only. The tool-server's readback carries the total, and a price the LLM
    never sees is a price it can't repeat."""
    if not order["lines"]:
        return "empty"
    parts = []
    for ln in order["lines"]:
        s = f"{ln['qty']} {ln['size'] + ' ' if ln['size'] else ''}{ln['name']}"
        parts.append(s + (f" ({', '.join(ln['modifiers'])})" if ln["modifiers"] else ""))
    return "; ".join(parts)


ITEM_TOOLS = {"add_item", "remove_item", "set_size", "set_quantity", "add_modifiers", "check_availability"}
SCHEMA_KEYS = {"add_item": {"item", "quantity", "size", "modifiers"}, "remove_item": {"item"},
               "set_size": {"item", "size"}, "set_quantity": {"item", "quantity"},
               "add_modifiers": {"item", "modifiers"}, "check_availability": {"item"}}


def clean_args(call: dict, menu: Menu) -> dict:
    """Repair the small slips a small LLM makes before the tool-server sees them (it would reject them):
    'small Waffle Fries' as the item, size 'no sizes' on an unsized item, extra keys, modifier case."""
    name, a = call["name"], dict(call["arguments"])
    if name not in ITEM_TOOLS:
        return call
    a = {k: v for k, v in a.items() if k in SCHEMA_KEYS[name] and v not in (None, "", [])}
    raw = str(a.get("item", ""))
    it = menu.by_name(raw)
    if it is None:                                  # strip sizes / numbers the model folded into the name
        words = [w for w in raw.lower().split() if w not in menu.all_sizes() and not w.isdigit()]
        it = menu.by_name(" ".join(words))
    if it is None:
        return {"name": name, "arguments": a}       # genuinely unknown: let the tool-server say so
    a["item"] = it.name
    if "size" in a:
        sizes = {s.lower(): s for s in it.sizes}
        if str(a["size"]).lower() in sizes:
            a["size"] = sizes[str(a["size"]).lower()]
        elif name == "add_item":
            a.pop("size")                           # 'no sizes', 'regular', ...: drop rather than reject the item
    if "modifiers" in a:
        mods = {m.lower(): m for m in it.modifiers}
        a["modifiers"] = [mods[m.lower()] for m in a["modifiers"] if isinstance(m, str) and m.lower() in mods]
    return {"name": name, "arguments": a}


def parse_tool_calls(text: str) -> list[dict]:
    calls = []
    for blob in re.findall(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, flags=re.S):
        try:
            d = json.loads(blob)
        except json.JSONDecodeError:
            continue
        if isinstance(d, dict) and "name" in d:
            calls.append({"name": d["name"], "arguments": d.get("arguments") or {}})
    return calls


# ------------------------------------------------------------------ the turn
class AgentCore:
    def __init__(self, tools: ToolClient, prompts: PromptClient, llm: ToolCallingLLM | None = None,
                 prompt_name: str = "drive_thru", prompt_version: str | None = None, max_failures: int = 2,
                 policy: str = "rules_first", confirm_adds: bool = True):
        """policy: rules_first = rule extractor when it finds actions, LLM only for what it can't parse (voice);
        llm_first = LLM every turn, rules only as fallback (the vLLM backend on this laptop).
        confirm_adds: new items are staged and read back, and reach the cart only after the customer confirms."""
        self.tools, self.prompts, self.llm, self.policy = tools, prompts, llm, policy
        self.confirm_adds = confirm_adds
        self.pending: dict[str, list[dict]] = {}
        self.prompt_name, self.prompt_version, self.max_failures = prompt_name, prompt_version, max_failures
        self.rag = None                                   # RagClient; set when a rag-server is configured
        self.failures: dict[str, int] = {}
        self._cache: dict = {"t": 0.0}
        self.reload_menu()

    def reload_menu(self):
        """(Re)build everything that depends on the menu from the tool-server (after a new menu is published)."""
        self.menu = Menu.from_dict(self.tools.menu())
        self.grounder = MenuGrounder(self.menu)
        self.rules = RuleExtractor(self.menu)
        self._cache["t"] = 0.0

    def retrieved(self, text: str) -> list[str]:
        """Menu chunks for this utterance (prices stripped) when the rag-server's `augment_agent` is on."""
        if self.rag is None:
            return []
        try:
            st = self.rag.settings()
            if not st.get("augment_agent"):
                return []
            from dta.rag.ingest import strip_prices
            return [strip_prices(h["text"]) for h in self.rag.search(text)["hits"]]
        except Exception:                                 # retrieval is optional: never fail a turn on it
            return []

    def _context(self, force: bool = False):
        """Prompt + phrases (prompt-server) and tool schemas (tool-server), re-read every 30 s: an edited prompt or
        phrase goes live without restarting anything."""
        if force or time.time() - self._cache["t"] > 30:
            p = self.prompts.get(self.prompt_name, self.prompt_version)
            self._cache.update(t=time.time(), system=p["system"], version=p["version"], phrases=p.get("phrases", {}),
                               tools=self.tools.schemas(), prompt=p)
        return self._cache

    def phrase(self, key: str, **kw) -> str:
        """A spoken phrase from the prompt-server, with {readback} etc. filled from the order system."""
        defaults = {"anything_else": "Anything else?", "not_understood": "Sorry, I didn't catch that.",
                    "off_menu": "Sorry, that one isn't on our menu.", "closing": "Great. {readback}",
                    "handoff": "Let me get a team member to help you.", "reservation_confirmed": "You're booked.",
                    "chat": "I'm good, thanks for asking. What can I get for you?",
                    "let_it_go": "Sorry about that, I'll drop it. What would you like?"}
        ctx = self._context()
        tpl = (ctx["prompt"].get("phrase_templates") or ctx["phrases"]).get(key) or defaults.get(key, "")
        try:                                                 # Jinja2 in the sandbox; readback etc. from the tool-server
            return render(tpl, brand=spoken_brand(self.menu.brand), **kw)
        except TemplateError:
            return ctx["phrases"].get(key) or defaults.get(key, "")

    def turn(self, sid: str, text: str) -> dict:
        t0 = time.perf_counter()
        ctx = self._context()
        order = self.tools.order(sid)
        grounded, _ = self.grounder.correct(text)
        timings, source, raw = {}, "none", ""
        valid = {t["function"]["name"] for t in ctx["tools"]}
        pend = self.pending.setdefault(sid, []) if self.confirm_adds else []
        t1 = time.perf_counter()
        rule_calls = self._rule_calls(grounded, order, {self.menu.by_name(p["item"]).id for p in pend})
        timings["rules_ms"] = (time.perf_counter() - t1) * 1000
        calls: list[dict] = []
        # a short answer to our question ("yes", "no", "large", "no pickles") never waits on the LLM
        short_answer = bool(pend) and not rule_calls and (YES.match(grounded.lower()) or NO.match(grounded.lower())
                                                           or self._bare_answer(grounded, pend, dry=True))
        menu_bits = [] if short_answer else self.retrieved(grounded)
        if menu_bits:
            timings["retrieved_chunks"] = len(menu_bits)
        if short_answer or (self.confirm_adds and not rule_calls and YES.match(grounded.lower())):
            pass
        elif rule_calls and not re.search(r"\b(table|reserv|book|party)\b", grounded.lower()):
            calls, source = rule_calls, "rules"            # a parsed order is the fact; the model only phrases it
        elif self._social(grounded) and not rule_calls:
            pass                                            # greeting or pushback: the model phrases the reply below
        elif self.policy == "rules_first" and rule_calls:
            calls, source = rule_calls, "rules"                        # ~1 ms: the common case never waits on the LLM
        elif self.llm is not None and grounded.strip():
            t1 = time.perf_counter()
            user = f"Current order: {order_summary(order)}\nCustomer said: \"{grounded}\""
            system = ctx["system"]
            if menu_bits:                                          # the retrieved menu, in the prompt for this turn
                system += "\n\nMenu context retrieved for this turn:\n" + "\n---\n".join(menu_bits)
            try:
                calls, raw = self.llm.propose(system, user, [t["function"] for t in ctx["tools"]])
                calls = [clean_args(c, self.menu) for c in calls if c["name"] in valid]
                source = "llm" if calls else "none"
            except Exception as e:                                     # degrade, don't break
                raw = f"LLM error: {type(e).__name__}: {e}"
            timings["llm_ms"] = (time.perf_counter() - t1) * 1000
        grounded_calls = [c for c in calls if self._grounded_call(c, grounded)]
        if calls and not grounded_calls:
            source = "none"                               # the model invented an item the customer never said
        calls = grounded_calls
        if not calls and rule_calls:
            calls, source = rule_calls, "rules"
        t2 = time.perf_counter()
        if self.confirm_adds:
            results, reply, understood = self._confirm_flow(sid, grounded, calls, order)
            final = self.tools.order(sid)
        else:
            results = [self.tools.call(sid, c["name"], c["arguments"]) | {"call": c} for c in calls]
            final = self.tools.order(sid)
            reply, understood = self.compose(results, final, grounded)
        timings["tools_ms"] = (time.perf_counter() - t2) * 1000
        self.failures[sid] = 0 if understood else self.failures.get(sid, 0) + 1
        handoff = self.failures[sid] >= self.max_failures
        processing = None
        if handoff:
            reply = self.phrase("handoff")
        elif not short_answer:
            t_say = time.perf_counter()
            spoken, processing = self._in_their_words(reply, grounded, "\n".join(menu_bits))
            if spoken:
                reply = spoken
                if source == "none":
                    source = "llm"
                timings["say_ms"] = (time.perf_counter() - t_say) * 1000
        timings["total_ms"] = (time.perf_counter() - t0) * 1000
        return {"session_id": sid, "heard": text, "grounded": grounded, "reply": reply,
                "processing": processing, "handoff": handoff,
                "tool_calls": calls, "source": source, "prompt_version": ctx["version"],
                "issues": [i for r in results for i in r.get("issues", [])], "order": final,
                "pending": list(self.pending.get(sid, [])) if self.confirm_adds else [],
                "llm_raw": raw, "timings": {k: round(v, 1) for k, v in timings.items()}}

    # ---------------------------------------------------------------- confirm-then-add
    def _find(self, items: list[dict], name: str | None) -> dict | None:
        it = self.menu.by_name(name or "")
        return next((p for p in items if it and p["item"] == it.name), None)

    def _bare_answer(self, text: str, pend: list[dict], dry: bool = False) -> bool:
        """'large' or 'no pickles' answering our question: fill the staged item it belongs to."""
        low, hit = f" {re.sub(r'[^a-z0-9 ]', ' ', text.lower())} ", False
        sized = [p for p in pend if self.menu.by_name(p["item"]).sizes]
        # a size with no item: fill the staged item still missing one, else correct the most recently staged
        # sized item ("actually make that a large")
        target = next((p for p in sized if not p.get("size")), sized[-1] if sized else None)
        if target is not None:
            for z in sorted(self.menu.by_name(target["item"]).sizes, key=len, reverse=True):
                if f" {z} " in low and target.get("size") != z:
                    hit = True
                    if not dry:
                        target["size"] = z
                    break
        for p in pend:
            it = self.menu.by_name(p["item"])
            for m in it.modifiers:
                if f" {m} " in low and m not in p.get("modifiers", []):
                    hit = True
                    if not dry:
                        p.setdefault("modifiers", []).append(m)
        return hit

    def _describe(self, pend: list[dict], order: dict) -> str:
        """'2 small Waffle Fries and another 1 Firebird Sandwich (you already have 1)': no prices."""
        have = {}
        for ln in order["lines"]:
            have[ln["name"]] = have.get(ln["name"], 0) + ln["qty"]
        parts = []
        for p in pend:
            s = f"{p.get('quantity') or 1} {p['size'] + ' ' if p.get('size') else ''}{p['item']}"
            if p.get("modifiers"):
                s += " with " + ", ".join(p["modifiers"])
            if p["item"] in have:
                s = f"another {s} (you already have {have[p['item']]})"
            parts.append(s)
        return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]

    def _confirm_flow(self, sid: str, text: str, calls: list[dict], order: dict) -> tuple[list[dict], str, bool]:
        """New items are STAGED, read back, and added to the cart only when the customer confirms. A restated or
        repeated item is a confirmation, not a second add; "no" discards; "that's it" confirms and submits."""
        pend = self.pending.setdefault(sid, [])
        low = text.lower().strip()
        yes, closing = bool(YES.match(low)), bool(CLOSING.search(low))
        results, changed, issues = [], False, []
        adds = [dict(clean_args(c, self.menu)["arguments"]) for c in calls if c["name"] == "add_item"]
        other = [c for c in calls if c["name"] not in ("add_item", "submit_order")]
        for c in list(other):                              # corrections aimed at a staged item change the staged item
            p = self._find(pend, c["arguments"].get("item"))
            if p is None:
                continue
            a = c["arguments"]
            if c["name"] == "set_size":
                p["size"] = a.get("size")
            elif c["name"] == "set_quantity":
                p["quantity"] = a.get("quantity") or 1
            elif c["name"] == "add_modifiers":
                p["modifiers"] = sorted(set(p.get("modifiers") or []) | set(a.get("modifiers") or []))
            elif c["name"] == "remove_item":
                pend.remove(p)
            else:
                continue
            other.remove(c)
            changed = True
        for c in other:                                    # cart corrections, reservations, ...: apply now
            results.append(self.tools.call(sid, c["name"], c["arguments"]) | {"call": c})
        if not adds and not other and pend and self._bare_answer(text, pend):
            changed = True
        new = []
        for a in adds:
            it = self.menu.by_name(a.get("item") or "")
            if it is None:
                issues.append({"kind": "unknown_item", "detail": f"'{a.get('item')}' is not on the menu"})
                continue
            a["item"] = it.name
            if a.get("size") and a["size"] not in it.sizes:
                a.pop("size")
            a.setdefault("quantity", 1)
            # a restatement of something staged (or said twice in this sentence) is not a new item
            dup = self._find(pend, it.name) or self._find(new, it.name)
            if dup and (not a.get("size") or not dup.get("size") or a["size"] == dup["size"]):
                if a.get("size") and not dup.get("size"):
                    dup["size"] = a["size"]
                for m in a.get("modifiers") or []:
                    if m not in dup.setdefault("modifiers", []):
                        dup["modifiers"].append(m)
                continue
            new.append(a)
        committed = []
        if pend and (yes or closing):                       # confirmation: staged items go into the cart
            committed, pend[:] = list(pend), []
        if closing and new:                                 # "two fries, that's it": confirmed in the same breath
            committed += new
            new = []
        for a in committed:
            args = {k: v for k, v in a.items() if v not in (None, [], "")}
            results.append(self.tools.call(sid, "add_item", args) | {"call": {"name": "add_item", "arguments": args}})
        pend.extend(new)
        changed = changed or bool(new)
        final = self.tools.order(sid)
        results.append({"ok": not issues, "issues": issues, "call": {"name": "_staging", "arguments": {}}})
        prefix = self.phrase("off_menu") + " " if issues else ""
        if closing and final["lines"] and not pend:
            r = self.tools.call(sid, "submit_order", {})
            results.append(r | {"call": {"name": "submit_order", "arguments": {}}})
            if r.get("ok"):
                return results, self.phrase("closing", readback=self.tools.order(sid)["readback"]), True
            return results, final["missing"][0] if final["missing"] else self.phrase("anything_else"), True
        if (pend and not new and not changed and not yes and not closing and not NO.match(low)
                and not self._bare_answer(text, pend)):
            kept = [p for p in pend if self._named(text, p["item"])]
            if kept != list(pend):                         # they moved on; drop a staged guess they never named
                pend[:] = kept
                if not pend:
                    return results, self._social(text) or self.phrase("let_it_go"), True
        if pend and (changed or committed or not (yes or NO.match(low))):
            for p in pend:                                  # ask for a missing size before reading back
                it = self.menu.by_name(p["item"])
                if it.sizes and not p.get("size"):
                    return results, prefix + self.phrase("ask_size", item=it.name), True
            lead = "Got it. " if committed else ""
            return results, prefix + lead + self.phrase("confirm_pending", pending=self._describe(pend, final)), True
        if pend and NO.match(low):
            pend[:] = []
            return results, self.phrase("rejected"), True
        if committed:
            return results, self.phrase("confirmed", readback=final["readback"]), True
        ok = [r for r in results if r.get("ok") and r["call"]["name"] != "_staging"]
        if any(r["call"]["name"] == "make_reservation" for r in ok):
            r = next(r["result"] for r in ok if r["call"]["name"] == "make_reservation")
            return results, self.phrase("reservation_confirmed", **r), True
        if ok:                                              # a change to items already in the cart
            return results, prefix + (final["missing"][0] if final["missing"] else
                                      final["readback"] + " " + self.phrase("anything_else")), True
        if yes and final["lines"]:
            return results, self.phrase("anything_else"), True
        if issues:
            return results, prefix + "What else can I get for you?", True
        social = self._social(text)
        if social:
            return results, social, True
        return results, self.phrase("not_understood"), not text.strip()

    def _named(self, text: str, item_name: str) -> bool:
        """The customer actually said this item (its name or an alias), not a guess from the model."""
        it = self.menu.by_name(item_name or "")
        if it is None:
            return False
        said = re.sub(r"[^a-z0-9 ]+", " ", text.lower())
        return any(re.search(rf"\b{re.escape(form)}\b", said) for form in it.surface_forms)

    def _grounded_call(self, call: dict, text: str) -> bool:
        name = call["name"]
        if name == "add_item":
            return self._named(text, str(call["arguments"].get("item") or ""))
        if name == "make_reservation":
            return bool(re.search(r"\b(table|reserv|book|party)\b", text.lower()))
        return True

    def processing_options(self) -> list[str]:
        raw = self.phrase("processing")
        lines = [ln.strip(" -\t") for ln in raw.replace("|", "\n").splitlines()]
        return [ln for ln in lines if ln]

    def _take_hold(self, spoken: str, holds: list[str]) -> tuple[str | None, str]:
        text = spoken.strip()
        for h in holds:
            for prefix in (h, h.rstrip(".")):
                if prefix and text.lower().startswith(prefix.lower()):
                    return h, text[len(prefix):].lstrip(" .,!?:;")
        return None, text

    def _reply_ok(self, spoken: str, facts: str, customer: str, menu_context: str = "") -> bool:
        if not spoken or len(spoken) > 320 or "<tool" in spoken.lower():
            return False
        for amount in re.findall(r"\$\s?\d+(?:\.\d{2})?", spoken):
            if amount not in facts and amount not in customer:
                return False
        known = f"{facts} {customer} {menu_context}".lower()
        for it in self.menu.items.values():
            for form in it.surface_forms:
                if len(form) < 4:
                    continue
                if re.search(rf"\b{re.escape(form)}\b", spoken.lower()) and form not in known:
                    return False
        return True

    def _in_their_words(self, facts: str, customer: str, menu_context: str = "") -> tuple[str | None, str | None]:
        """Phrase the facts. The model may start with one hold line, or with none."""
        say = getattr(self.llm, "say", None)
        if say is None or not facts.strip():
            return None, None
        holds = self.processing_options()
        try:
            spoken = say(facts, customer, menu_context=menu_context, holds=holds)
        except TypeError:
            try:
                spoken = say(facts, customer)
            except Exception:
                return None, None
        except Exception:
            return None, None
        spoken = spoken.strip().strip('"')
        hold, body = self._take_hold(spoken, holds)
        candidate = body or spoken
        if not self._reply_ok(candidate, facts, customer, menu_context):
            return None, None
        if hold and body:
            return body, hold
        if hold:
            return None, hold
        return spoken, None

    def _social(self, text: str) -> str | None:
        """A spoken line for chat and pushback. Order turns return None and keep the normal readback."""
        if re.search(r"\b(didn'?t ask|did not ask|what are you|what're you|shut up|fuck|never ?mind|not what i)\b",
                     text.lower()):
            return self.phrase("let_it_go")
        if re.search(r"\b(hi|hey|hello|how are you|how're you|how's it going|what'?s up)\b", text.lower()):
            return self.phrase("chat")
        return None

    def _rule_calls(self, text: str, order: dict, staged_ids: set | None = None) -> list[dict]:
        """Rule extractor actions as tool calls (and 'that's it' -> submit_order). Staged items count as 'on the
        order' so 'make that a large' corrects them instead of adding a new item."""
        calls = []
        on = {ln["item_id"] for ln in order["lines"]} | set(staged_ids or ())
        for a in self.rules.extract(text, on_order=on):
            args = {"item": a.item}
            if a.op == "add":
                args.update(quantity=a.qty or 1, size=a.size, modifiers=a.modifiers)
            elif a.op == "set_size":
                args["size"] = a.size
            elif a.op == "set_qty":
                args["quantity"] = a.qty
            elif a.op == "add_mod":
                args["modifiers"] = a.modifiers
            calls.append({"name": OPS_TO_TOOL[a.op], "arguments": args})
        if not calls and CLOSING.search(text.lower()) and order["lines"] and not self.confirm_adds:
            calls = [{"name": "submit_order", "arguments": {}}]
        return calls

    def compose(self, results: list[dict], order: dict, text: str) -> tuple[str, bool]:
        """Deterministic reply from tool results + order state, worded by the prompt-server's phrases. Prices only
        ever enter through {readback}, which the tool-server computes."""
        ok = [r for r in results if r.get("ok")]
        names = {r["call"]["name"] for r in ok}
        if "submit_order" in names:
            return self.phrase("closing", readback=order["readback"]), True
        if "make_reservation" in names:
            r = next(r["result"] for r in ok if r["call"]["name"] == "make_reservation")
            return self.phrase("reservation_confirmed", **r), True
        parts = []
        if any(i["kind"] == "unknown_item" for r in results for i in r.get("issues", [])):
            parts.append(self.phrase("off_menu"))
        if not ok:
            parts.append(self.phrase("not_understood") if not parts else "What else can I get for you?")
            return " ".join(parts), bool(not text.strip())
        parts.append(order["missing"][0] if order["missing"] else
                     order["readback"] + " " + self.phrase("anything_else"))
        return " ".join(parts), True


# ------------------------------------------------------------------ app
STATE: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    tools = ToolClient(os.environ.get("DTA_TOOL_URL", "http://127.0.0.1:8002"))
    prompts = PromptClient(os.environ.get("DTA_PROMPT_URL", "http://127.0.0.1:8001"))
    llm_id = os.environ.get("DTA_LLM", "Qwen/Qwen2.5-1.5B-Instruct")
    backend = os.environ.get("DTA_LLM_BACKEND", "hf").lower()
    llm = None
    if llm_id.lower() != "none":
        max_s = float(os.environ.get("DTA_LLM_MAX_S", "15"))
        if backend == "vllm":
            llm = OpenAIToolLLM(llm_id, os.environ.get("DTA_LLM_URL", "http://127.0.0.1:8010/v1"), max_time_s=max_s)
        else:
            llm = ToolCallingLLM(llm_id, os.environ.get("DTA_LLM_DEVICE", "cuda"), max_time_s=max_s)
    STATE["llm_backend"] = "none" if llm is None else backend
    STATE["core"] = AgentCore(tools, prompts, llm, os.environ.get("DTA_PROMPT", "drive_thru"),
                              os.environ.get("DTA_PROMPT_VERSION") or None,
                              policy=os.environ.get("DTA_LLM_POLICY", "rules_first"),
                              confirm_adds=os.environ.get("DTA_CONFIRM_ADDS", "1") == "1")
    if os.environ.get("DTA_LOAD_ASR", "1") == "1":
        from dta.asr.backends import ParakeetASR
        # ASR on CPU by default: ~0.3-0.5 s per phrase (hidden by phrase-wise decoding) and it leaves the 6 GB
        # laptop GPU to the LLM; all three on the GPU spilled to system RAM and an LLM turn took > 30 s
        dev = os.environ.get("DTA_ASR_DEVICE", "cpu")
        prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if dev == "cuda" else ["CPUExecutionProvider"]
        STATE["asr"] = ParakeetASR(providers=prov, batch_size=1)
        STATE["asr"].transcribe([np.zeros(16000, np.float32)])
    if os.environ.get("DTA_LOAD_TTS", "1") == "1":
        from dta.realtime.tts import StreamingTTS
        STATE["tts"] = StreamingTTS(voice=os.environ.get("DTA_TTS_VOICE", "af_heart"),
                                    device=os.environ.get("DTA_TTS_DEVICE") or None)
    STATE["llm_id"] = llm_id
    if os.environ.get("DTA_RAG_URL"):
        from dta.services.clients import RagClient
        STATE["rag"] = RagClient(os.environ["DTA_RAG_URL"])
        STATE["core"].rag = STATE["rag"]
    try:
        _warm_phrases()                     # welcome / ack / processing play with ~0 ms TTS latency
    except Exception as e:                  # prompt-server not up yet: phrases get warmed on first save
        print("phrase warm-up skipped:", e)
    yield


app = FastAPI(title="dta agent-server", version="1.0", lifespan=lifespan)


class TurnIn(BaseModel):
    session_id: str
    text: str


class TTSIn(BaseModel):
    text: str
    warm: bool = False


@app.get("/health")
def health():
    out = {"ok": True, "service": "agent-server", "llm": STATE.get("llm_id"),
           "llm_backend": STATE.get("llm_backend", "hf"), "asr": "asr" in STATE, "tts": "tts" in STATE}
    try:
        import torch
        if torch.cuda.is_available():
            out["gpu_mem_mb"] = round(torch.cuda.memory_allocated() / 2 ** 20)
    except ImportError:
        pass
    return out


@app.post("/v1/sessions")
def new_session():
    return STATE["core"].tools.new_session()


@app.post("/v1/sessions/{sid}/fork")
def fork(sid: str):
    core = STATE["core"]
    f = core.tools.fork(sid)
    core.failures[f["session_id"]] = core.failures.get(sid, 0)
    return f


@app.get("/v1/sessions/{sid}/order")
def order(sid: str):
    return STATE["core"].tools.order(sid)


@app.post("/v1/turn")
def turn(t: TurnIn):
    return STATE["core"].turn(t.session_id, t.text)


@app.post("/v1/asr")
async def asr(request: Request):
    audio = np.frombuffer(await request.body(), dtype=np.float32)
    t0 = time.perf_counter()
    text = STATE["asr"].transcribe([audio])[0] if len(audio) > 1600 else ""
    return {"text": text, "ms": round((time.perf_counter() - t0) * 1000, 1)}


def _clause_json(c: dict) -> dict:
    return {"text": c["text"], "synth_ms": round(c["synth_ms"], 1), "cached": c["cached"],
            "audio_b64": base64.b64encode(np.asarray(c["audio"], np.float32).tobytes()).decode()}


@app.post("/v1/tts")
def tts(t: TTSIn):
    eng = STATE["tts"]
    if t.warm:
        eng.warm([t.text])
    return {"clauses": [_clause_json(c) for c in eng.speak(t.text)]}


@app.post("/v1/tts/stream")
def tts_stream(t: TTSIn):
    """NDJSON, one line per clause as soon as it is synthesised: the client plays clause 1 while 2 is being made."""
    eng = STATE["tts"]
    return StreamingResponse((json.dumps(_clause_json(c)) + "\n" for c in eng.speak_iter(t.text)),
                             media_type="application/x-ndjson")


class PromptEdit(BaseModel):
    version: str
    system: str
    phrases: dict[str, str] = {}
    note: str = ""
    activate: bool = True


def _warm_phrases():
    if "tts" in STATE:
        ph = STATE["core"]._context()["phrases"]
        lines = []
        for k in ("welcome", "ack", "anything_else", "not_understood"):
            if ph.get(k):
                lines.append(ph[k])
        lines.extend(STATE["core"].processing_options())
        STATE["tts"].warm(lines)


@app.get("/v1/config")
def config():
    core = STATE["core"]
    ctx = core._context()
    return {"prompt": ctx["prompt"], "policy": core.policy, "llm": STATE.get("llm_id"),
            "brand": core.menu.brand, "tools": [t["function"]["name"] for t in ctx["tools"]]}


@app.post("/v1/prompts")
def save_prompt(p: PromptEdit):
    """Add a prompt version through the prompt-server (it validates rules and phrases), then use it at once."""
    core = STATE["core"]
    r = core.prompts.h.post(f"/v1/prompts/{core.prompt_name}", json=p.model_dump())
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.json().get("detail", r.text))
    if p.activate:
        core.prompt_version = None                                   # follow the prompt-server's active version
    core._context(force=True)
    _warm_phrases()
    return config()


@app.get("/v1/menu")
def menu():
    return STATE["core"].tools.menu()


class PublishIn(BaseModel):
    doc_id: str
    brand: str | None = None


def _go_live(menu: dict) -> dict:
    """New menu -> tool-server -> prompt-server cache -> agent's grounder/extractor -> spoken phrases."""
    core = STATE["core"]
    r = core.tools.h.put("/v1/menu", json=menu)
    if r.status_code >= 400:
        raise HTTPException(r.status_code, r.json().get("detail", r.text))
    core.prompts.h.post("/v1/cache/clear")
    core.reload_menu()
    core._context(force=True)
    _warm_phrases()                                   # the welcome phrase names the new brand
    return {"published": r.json(), "config": config()}


@app.post("/v1/rag/publish")
def rag_publish(p: PublishIn):
    """Make a parsed, uploaded menu the live menu the agent takes orders from."""
    if STATE.get("rag") is None:
        raise HTTPException(503, "no rag-server configured (DTA_RAG_URL)")
    m = STATE["rag"].doc_menu(p.doc_id)["menu"]
    if p.brand:
        m["brand"] = p.brand
    return _go_live(m)


@app.post("/v1/rag/restore")
def rag_restore():
    """Go back to the default menu (configs/menu.json)."""
    import json as _json
    return _go_live(_json.loads(Path(os.environ.get("DTA_MENU", "configs/menu.json")).read_text()))


@app.api_route("/v1/rag/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def rag_proxy(path: str, request: Request):
    """Same-origin pass-through to the rag-server for the console (uploads included)."""
    if STATE.get("rag") is None:
        raise HTTPException(503, "no rag-server configured (DTA_RAG_URL)")
    import httpx
    url = f"{os.environ.get('DTA_RAG_URL', 'http://127.0.0.1:8003')}/v1/{path}"
    headers = {k: v for k, v in request.headers.items() if k.lower() in ("content-type",)}
    async with httpx.AsyncClient(timeout=120) as c:
        r = await c.request(request.method, url, params=request.query_params, content=await request.body(),
                            headers=headers)
    from fastapi.responses import Response
    return Response(r.content, status_code=r.status_code, media_type=r.headers.get("content-type"))


app.mount("/", StaticFiles(directory=str(WEB_DIR), html=True), name="web")   # the React UI (web/index.html)
