"""Agent scoring: stage-wise metrics so a regression can be traced to the layer that caused it.

  ASR        : WER, and Menu-Entity Error Rate (MEER) - did the item/size/modifier words survive?
               Overall WER can improve while MEER gets worse; MEER is what drives order accuracy.
  Extraction : order exact match, item-level P/R/F1, modifier accuracy, quantity accuracy.
  End-to-end : containment proxy (order exactly right with no handoff), latency p50/p95.
Every metric is reported per SNR bucket and per behaviour tag (correction, cancellation, off_menu).
"""
from __future__ import annotations

import re
from collections import defaultdict

import jiwer
import numpy as np

from dta.core.menu import Menu


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", s.lower())).strip()


def wer(ref: str, hyp: str) -> float:
    return jiwer.wer(norm(ref), norm(hyp)) if norm(ref) else 0.0


def menu_entity_error_rate(ref: str, hyp: str, menu: Menu) -> float:
    """Fraction of menu terms present in the reference that are missing from the hypothesis."""
    r, h = " " + norm(ref) + " ", " " + norm(hyp) + " "
    terms = set(menu.keyterms()) | menu.all_sizes()
    present = [t for t in terms if f" {t} " in r]
    # count occurrences, longest-first so 'iced tea' isn't double-counted as 'tea'
    present = [t for t in present if not any(t != o and f" {t} " in f" {o} " for o in present)]
    if not present:
        return 0.0
    missed = sum(1 for t in present if f" {t} " not in h)
    return missed / len(present)


def item_prf(gold: list[dict], pred: list[dict]) -> tuple[float, float, float]:
    g = {(x["item_id"], x["size"]) for x in gold}
    p = {(x["item_id"], x["size"]) for x in pred}
    tp = len(g & p)
    prec = tp / len(p) if p else (1.0 if not g else 0.0)
    rec = tp / len(g) if g else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return prec, rec, f1


def field_accuracy(gold: list[dict], pred: list[dict], field: str) -> float | None:
    gi = {(x["item_id"], x["size"]): x for x in gold}
    pi = {(x["item_id"], x["size"]): x for x in pred}
    shared = gi.keys() & pi.keys()
    if not shared:
        return None
    return float(np.mean([gi[k][field] == pi[k][field] for k in shared]))


class Scoreboard:
    def __init__(self):
        self.rows: list[dict] = []

    def add(self, **row):
        self.rows.append(row)

    def summary(self, group_by: str | None = None) -> dict:
        groups = defaultdict(list)
        for r in self.rows:
            keys = r.get(group_by) if group_by else "all"
            for k in (keys if isinstance(keys, list) else [keys]) or ["none"]:
                groups[k].append(r)
        out = {}
        for k, rs in sorted(groups.items(), key=lambda x: str(x[0])):
            def m(f):
                v = [r[f] for r in rs if r.get(f) is not None]
                return round(float(np.mean(v)), 4) if v else None
            lat = [r["latency_ms"] for r in rs if r.get("latency_ms") is not None]
            out[k] = {"n": len(rs), "wer": m("wer"), "meer": m("meer"),
                      "order_exact_match": m("exact"), "item_f1": m("f1"),
                      "qty_acc": m("qty_acc"), "mod_acc": m("mod_acc"),
                      "containment": m("contained"),
                      "latency_p50_ms": round(float(np.percentile(lat, 50)), 2) if lat else None,
                      "latency_p95_ms": round(float(np.percentile(lat, 95)), 2) if lat else None}
        return out
