"""Verifiable rewards for RL fine-tuning (GRPO / PPO).

Why RL here at all: supervised fine-tuning optimises token likelihood, but nobody gets paid
for likelihood. What matters at a drive-thru is "did the order come out right". These rewards
score what the business cares about, are computed by code (no reward model to hack), and
reuse the exact same metrics as the eval harness, so training and evaluation can't drift apart.

  asr_reward       : entity-weighted. Getting "horchata" wrong costs far more than dropping "uh".
  extractor_reward : parse -> validate -> apply to the real order state machine -> compare to gold.
                     Hallucinated items are penalised harder than missed ones.
  reply_reward     : for an agent/S2S reply policy: no stated prices, no off-menu or unordered
                     items, ask for missing slots, stay short.
"""
from __future__ import annotations

import json
import re

from dta.agent.s2s import audit_spoken
from dta.core.menu import Menu
from dta.core.order import Action, Order
from dta.eval.metrics import item_prf, menu_entity_error_rate, norm, wer


def asr_reward(ref: str, hyp: str, menu: Menu, w_wer: float = 0.3, w_entity: float = 1.0,
               hallucination_penalty: float = 0.5) -> float:
    """Higher is better, roughly in [-2, 1]. 1.0 = perfect transcript."""
    w = min(wer(ref, hyp), 1.5)
    e = menu_entity_error_rate(ref, hyp, menu)
    # menu terms in the hypothesis that the customer never said (ASR "hearing" an item)
    r, h = f" {norm(ref)} ", f" {norm(hyp)} "
    ghost = sum(1 for t in menu.keyterms() if f" {t} " in h and f" {t} " not in r)
    return 1.0 - w_wer * w - w_entity * e - hallucination_penalty * min(ghost, 2)


def _completion_text(c) -> str:
    """TRL passes str for plain prompts or [{'role','content'}] for chat prompts."""
    if isinstance(c, str):
        return c
    if isinstance(c, list) and c and isinstance(c[-1], dict):
        return c[-1].get("content", "")
    return str(c)


def extractor_reward(completion, gold_order: list[dict], menu: Menu) -> float:
    """Range [-1, 1]. -1 unparseable, 1 exact order."""
    text = _completion_text(completion).strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        actions = [Action.from_dict(a) for a in json.loads(m.group(0))["actions"]]
    except Exception:
        return -1.0
    order, invalid = Order(menu), 0
    for a in actions:
        if order.apply(a):
            invalid += 1
    pred = order.canonical()
    if pred == gold_order:
        base = 1.0
    else:
        p, r, f1 = item_prf(gold_order, pred)
        # precision weighted above recall: adding an unordered item is worse than missing one
        base = 0.6 * (0.6 * p + 0.4 * r) - 0.2
    return max(-1.0, base - 0.15 * invalid)


def reply_reward(reply: str, order: Order, menu: Menu, max_words: int = 14) -> float:
    a = audit_spoken(reply, order, menu)
    r = 1.0 - 0.6 * a.violations
    words = len(reply.split())
    if words > max_words:
        r -= 0.05 * (words - max_words)
    missing = order.missing_slots()
    if missing and "size" in missing[0].lower() and "size" not in reply.lower():
        r -= 0.3
    return max(-1.0, r)


# ---- TRL-compatible wrappers: reward_func(completions, **dataset_columns) -> list[float] ----
def make_trl_extractor_reward(menu: Menu):
    def order_correctness(completions, gold_order, **_):
        return [extractor_reward(c, json.loads(g) if isinstance(g, str) else g, menu)
                for c, g in zip(completions, gold_order)]
    return order_correctness


def json_format_reward(completions, **_):
    """Small shaping term so early training learns the output contract quickly."""
    out = []
    for c in completions:
        t = _completion_text(c).strip()
        try:
            ok = isinstance(json.loads(t).get("actions"), list)
        except Exception:
            ok = False
        out.append(0.2 if ok else -0.2)
    return out
