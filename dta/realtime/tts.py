"""TTS layer: text front-end (correctness) + clause-wise synthesis with a phrase cache (latency).

1. Text front-end (`normalize_for_tts`): prices and quantities become words the way a drive-thru says them
   ("$13.47" -> "thirteen forty-seven", "2 small" -> "two small", "(no salt)" -> ", no salt"). The text itself comes
   from the order state machine, so no model ever invents a price; this layer only decides how it is spoken.
2. Clause-wise synthesis (`StreamingTTS.speak`): the reply is split into clauses and synthesised one by one, so
   the first clause can play while the rest is being made. Time-to-first-audio = synthesis time of clause 1.
3. Phrase cache: fixed phrases ("Okay.", "Anything else?", the greeting) are synthesised once at start-up and
   cost ~0 ms afterwards.
Kokoro-82M (Apache-2.0) runs on CPU here: it is non-autoregressive and synthesises a sentence at a time, which is
why clause splitting matters. A chunk-streaming model (CosyVoice 2) would cut time-to-first-audio further.
"""
from __future__ import annotations

import re
import time

import numpy as np
from scipy.signal import resample_poly

SR = 16000
_ONES = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
         "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen"]
_TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def num_words(n: int) -> str:
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else "-" + _ONES[n % 10])
    if n < 1000:
        rest = n % 100
        return _ONES[n // 100] + " hundred" + ("" if rest == 0 else " " + num_words(rest))
    return str(n)


def money_words(dollars: int, cents: int) -> str:
    """Drive-thru style: $13.47 -> 'thirteen forty-seven'; $5.00 -> 'five dollars'; $0.99 -> 'ninety-nine cents'."""
    if dollars == 0:
        return f"{num_words(cents)} cents"
    if cents == 0:
        return f"{num_words(dollars)} dollar{'s' if dollars != 1 else ''}"
    c = num_words(cents) if cents >= 10 else f"oh {num_words(cents)}"
    return f"{num_words(dollars)} {c}"


def normalize_for_tts(text: str) -> str:
    t = re.sub(r"\$(\d+)\.(\d{2})", lambda m: money_words(int(m.group(1)), int(m.group(2))), text)
    t = re.sub(r"\$(\d+)\b", lambda m: money_words(int(m.group(1)), 0), t)
    t = re.sub(r"\b(\d+) piece\b", lambda m: f"{num_words(int(m.group(1)))} piece", t)
    t = re.sub(r"\b(\d+)\b", lambda m: num_words(int(m.group(1))), t)
    t = re.sub(r"\s*\(([^)]*)\)", r", \1", t)                   # "(no salt)" -> ", no salt"
    t = t.replace(";", ",")
    return re.sub(r"\s+", " ", t).strip()


def clauses(text: str, first_max_words: int = 6) -> list[str]:
    """Sentences; a long first sentence is split at its first comma so the first audio is short."""
    sents = [s for s in re.split(r"(?<=[.?!])\s+", text.strip()) if s]
    if sents and len(sents[0].split()) > first_max_words and "," in sents[0]:
        a, b = sents[0].split(",", 1)
        sents = [a.strip() + ",", b.strip()] + sents[1:]
    return sents


class StreamingTTS:
    def __init__(self, voice: str = "af_heart", device: str | None = None, speed: float = 1.05):
        # measured on a laptop RTX 3000: ~0.28 x real time on GPU vs ~0.55 on CPU; phonemisation is only ~4 ms
        import torch
        from kokoro import KPipeline
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device=device)
        self.voice, self.speed = voice, speed
        self.cache: dict[str, np.ndarray] = {}
        self._synth("Warm up.")                                   # first CUDA call is ~3 s; keep it out of turns

    def _synth(self, text: str) -> np.ndarray:
        parts = [np.asarray(a, dtype=np.float32) for _, _, a in self.pipe(text, voice=self.voice, speed=self.speed)]
        a = np.concatenate(parts) if parts else np.zeros(0, np.float32)
        return resample_poly(a, 2, 3).astype(np.float32)          # 24 kHz -> 16 kHz

    def warm(self, phrases):
        """Cache each CLAUSE of each phrase: speak() looks clauses up, not whole phrases."""
        for p in phrases:
            for c in clauses(normalize_for_tts(p)):
                self.cache[c] = self._synth(c)

    def speak_iter(self, text: str):
        """Yield {text, audio, synth_ms, cached} one clause at a time, as soon as each is synthesised."""
        for c in clauses(normalize_for_tts(text)):
            t0 = time.perf_counter()
            hit = c in self.cache
            audio = self.cache[c] if hit else self._synth(c)
            yield {"text": c, "audio": audio, "synth_ms": (time.perf_counter() - t0) * 1000, "cached": hit}

    def speak(self, text: str) -> list[dict]:
        """-> [{text, audio, synth_ms, cached}] in order; synth_ms is measured on this machine."""
        return list(self.speak_iter(text))
