"""Promotion gate for self-service fine-tuning.

A customer uploads a menu (or a batch of failed calls) and gets a new adapter. Nobody reviews
it by hand, so the gate is the safety mechanism: a candidate adapter is promoted only if it
beats the current one on the held-out drive-thru test set without regressing any SNR bucket or
behaviour slice beyond tolerance. Regressions on the noisiest bucket are the ones customers feel.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class GateDecision:
    promote: bool
    reasons: list[str]


def gate(current: dict, candidate: dict, metric: str = "order_exact_match",
         min_gain: float = 0.005, max_slice_drop: float = 0.01, max_latency_increase_ms: float = 50.0) -> GateDecision:
    """current/candidate: eval outputs with 'by_snr' and 'by_tag' summaries (dta.evaluation.Scoreboard)."""
    reasons = []

    def avg(s):
        v = [b[metric] for b in s.values() if b.get(metric) is not None]
        return sum(v) / len(v) if v else 0.0

    gain = avg(candidate["by_snr"]) - avg(current["by_snr"])
    if gain < min_gain:
        reasons.append(f"mean {metric} gain {gain:+.4f} < required {min_gain}")
    for group in ("by_snr", "by_tag"):
        for k, cur in current[group].items():
            cand = candidate[group].get(k)
            if cand is None or cur.get(metric) is None:
                continue
            drop = cur[metric] - cand[metric]
            if drop > max_slice_drop:
                reasons.append(f"{group}[{k}] {metric} regressed by {drop:.4f}")
            cl, nl = cur.get("latency_p95_ms"), cand.get("latency_p95_ms")
            if cl and nl and nl - cl > max_latency_increase_ms:
                reasons.append(f"{group}[{k}] p95 latency +{nl - cl:.1f}ms")
    return GateDecision(promote=not reasons, reasons=reasons or [f"mean {metric} gain {gain:+.4f}, no slice regressions"])


def register(registry: str | Path, store_id: str, adapter_path: str, decision: GateDecision, eval_out: dict) -> dict:
    """Append-only registry: which adapter each store serves, and why. Rollback = previous entry."""
    p = Path(registry)
    reg = json.loads(p.read_text()) if p.exists() else []
    entry = {"ts": time.time(), "store": store_id, "adapter": adapter_path, "promoted": decision.promote,
             "reasons": decision.reasons, "summary": eval_out.get("by_snr")}
    reg.append(entry)
    p.write_text(json.dumps(reg, indent=2))
    return entry


def active_adapter(registry: str | Path, store_id: str) -> str | None:
    p = Path(registry)
    if not p.exists():
        return None
    promoted = [e for e in json.loads(p.read_text()) if e["store"] == store_id and e["promoted"]]
    return promoted[-1]["adapter"] if promoted else None
