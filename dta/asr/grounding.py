"""Menu-grounded ASR post-correction.

Generic ASR mangles exactly the words that matter most: brand item names ("horchata" -> "or shada",
"elote" -> "a low tay"). Instead of hoping the LLM figures it out, we snap n-grams of the hypothesis
to the closest menu term using both spelling similarity and a phonetic key, gated by a threshold.

This is the cheap, per-store, zero-training layer of model adaptation. It pairs with:
  * ASR biasing (keyterm prompting / hotwords / Whisper initial_prompt) at decode time, and
  * LoRA fine-tuning of the acoustic model for the hard cases.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import jellyfish
from rapidfuzz import fuzz

from dta.core.menu import Menu

STOP = {"a", "an", "the", "and", "uh", "um", "i", "can", "get", "with", "of", "to", "on", "that", "it",
        "make", "one", "two", "three", "four", "five", "no", "yeah", "hi", "hey", "please", "me", "have",
        "be", "is", "for", "do", "some", "like", "plus", "also", "actually", "wait", "sorry", "lemme"}


def phonetic_key(s: str) -> str:
    return " ".join(jellyfish.metaphone(w) for w in s.split() if w)


@dataclass
class Correction:
    original: str
    replacement: str
    score: float


class MenuGrounder:
    def __init__(self, menu: Menu, threshold: float = 80.0, max_n: int = 4):
        self.threshold = threshold
        self.max_n = max_n
        terms = set(menu.keyterms()) | menu.all_sizes()
        self.terms = sorted(terms, key=len, reverse=True)
        self.keys = {t: phonetic_key(t) for t in self.terms}

    def _score(self, span: str, term: str) -> float:
        spell = fuzz.ratio(span.replace(" ", ""), term.replace(" ", ""))
        phon = fuzz.ratio(phonetic_key(span).replace(" ", ""), self.keys[term].replace(" ", ""))
        return 0.45 * spell + 0.55 * phon

    def correct(self, text: str) -> tuple[str, list[Correction]]:
        words = re.findall(r"[a-z0-9']+", text.lower())
        out, fixes, i = [], [], 0
        while i < len(words):
            best = None
            for n in range(min(self.max_n, len(words) - i), 0, -1):
                span_words = words[i:i + n]
                span = " ".join(span_words)
                if span in self.keys:  # already a clean menu term ("no salt", "6 piece")
                    best = (100.0, span, n)
                    break
                # never absorb quantity/function words at a span edge ("a medium" must keep "a")
                if span_words[0] in STOP or span_words[-1] in STOP or span_words[0].isdigit():
                    continue
                for t in self.terms:
                    tw = t.split()
                    # length gates: similar word count and char length
                    if abs(len(tw) - n) > 1 or abs(len(t) - len(span)) > max(3, 0.4 * len(t)):
                        continue
                    # truncation guard: "piece" is a fragment of "4 piece", not a mishearing of it
                    if n < len(tw) and all(w in tw for w in span_words):
                        continue
                    sc = self._score(span, t)
                    if sc >= self.threshold and (best is None or sc > best[0] or (sc == best[0] and n > best[2])):
                        best = (sc, t, n)
            if best:
                sc, term, n = best
                orig = " ".join(words[i:i + n])
                if orig != term:
                    fixes.append(Correction(orig, term, round(sc, 1)))
                out.append(term)
                i += n
            else:
                out.append(words[i])
                i += 1
        return " ".join(out), fixes
