"""Simulated noisy-ASR errors for CPU-only testing of everything downstream of ASR.

This is NOT a substitute for running a real ASR model on real/augmented audio
(see scripts/run_asr_eval.py). It exists so the grounding, extraction, agent and
eval layers can be developed and regression-tested on a laptop.

Error rate scales with SNR, and menu terms get phonetically plausible corruptions,
which is how real ASR fails on out-of-vocabulary brand words.
"""
from __future__ import annotations

import random

CONFUSIONS = {
    "horchata": ["or chata", "orchata", "or shot a"],
    "elote": ["a lot", "elo tay", "a low tea"],
    "chipotle": ["chip ottley", "chipotlay", "chip pole"],
    "ranchero": ["ran chero", "rancher o", "ranch hero"],
    "mesa": ["mesa", "messa", "may sa"],
    "prickly": ["prick lee", "prickley", "pickly"],
    "firebird": ["fire bird", "fire burt", "firebert"],
    "waffle": ["waffle", "waffel", "wolf all"],
    "tenders": ["tender", "tendies", "tenders"],
    "jalapenos": ["hala penos", "jalapeno", "holla peenyos"],
    "lemonade": ["lemon aid", "lemonaid"],
    "large": ["larch", "lard", "large"],
    "medium": ["medium", "meteor", "medim"],
    "onions": ["onion", "unions"],
    "pickles": ["pickle", "nickels"],
}


def corrupt(text: str, snr_db: float, rng: random.Random) -> str:
    # word error probability rises as SNR falls: ~2% at 20 dB, ~25% at 0 dB
    p = min(0.35, max(0.01, 0.25 * (10 ** (-snr_db / 20)) * 1.0 + 0.01))
    out = []
    for w in text.split():
        r = rng.random()
        if w in CONFUSIONS and r < min(0.9, 3 * p):
            out.append(rng.choice(CONFUSIONS[w]))
        elif r < p * 0.4:
            continue                       # deletion (masked by engine noise)
        elif r < p * 0.6:
            out.append(w); out.append(rng.choice(["uh", "the", "a"]))  # insertion
        elif r < p:
            out.append(w[:-1] if len(w) > 3 else w)  # partial word
        else:
            out.append(w)
    return " ".join(out)
