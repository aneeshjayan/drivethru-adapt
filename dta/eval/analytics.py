"""Real-time operational analytics from the agent's event stream.

The same events power three audiences:
  * Store ops: containment rate, handoffs per hour, average order time per lane.
  * Customer success: which menu items get mis-heard (grounding fixes), which get rejected.
  * Applied AI: what to put in the next fine-tuning batch (the failure clusters).

In production, events go to Kafka/Redpanda -> ClickHouse (or DuckDB for a single-store box);
this module computes the same rollups over a JSONL file or an in-memory list.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pandas as pd


def load_events(path_or_list) -> list[dict]:
    if isinstance(path_or_list, (str, Path)):
        return [json.loads(l) for l in Path(path_or_list).read_text().splitlines() if l.strip()]
    return list(path_or_list)


def rollup(events: list[dict]) -> dict:
    df = pd.DataFrame(events)
    if df.empty:
        return {}
    done = df[df.kind == "order_complete"]
    turns = df[df.kind == "turn"]
    fixes = Counter()
    for f in df[df.kind == "grounding_fix"].get("fixes", []):
        for x in f:
            fixes[f"{x['original']} -> {x['replacement']}"] += 1
    rejects = Counter(r["issue"] for rs in turns.get("rejected", []) for r in rs)
    handoff_reasons = Counter(df[df.kind == "handoff"].get("reason", pd.Series(dtype=str)))
    return {
        "orders": int(len(done)),
        # NOTE: this is "no handoff", which is what a live system can observe. It OVERSTATES
        # true containment (order correct + no handoff), because a wrong order the customer
        # fixes at the window still looks contained. Calibrate it against the eval harness
        # and against window-correction / remake logs from the POS.
        "no_handoff_rate": round(float(done.contained.mean()), 3) if len(done) else None,
        "avg_order_value": round(float(done.total.mean()), 2) if len(done) else None,
        "turns_per_order": round(len(turns) / max(1, len(done)), 2),
        "nlu_latency_p50_ms": round(float(turns.nlu_latency_ms.quantile(0.5)), 2) if len(turns) else None,
        "nlu_latency_p95_ms": round(float(turns.nlu_latency_ms.quantile(0.95)), 2) if len(turns) else None,
        "top_misheard_terms": fixes.most_common(8),
        "rejection_reasons": dict(rejects),
        "handoff_reasons": dict(handoff_reasons),
        "by_lane": done.groupby("lane").contained.mean().round(3).to_dict() if len(done) else {},
    }


def finetune_queue(events: list[dict], k: int = 50) -> list[str]:
    """Turns that led to rejection or handoff: candidates for labeling + the next LoRA batch."""
    out = []
    for e in events:
        if e.get("kind") == "turn" and (e.get("handoff") or e.get("rejected")):
            out.append(e["asr_text"])
    return out[:k]
