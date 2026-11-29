"""End-of-turn detection: hazard over silence evidence, rate set by what the customer has said so far.

Replaces "one silent frame + fixed timeout" (which cuts off customers reading the menu board, or waits too long
after "that's it") with a cumulative hazard (cf. Decagon's Bayesian VAD; Deepgram Flux fuses acoustic and
semantic cues for the same reason):

    H += (1 - p_speech) * frame_ms / (base_ms * slowdown(text))

`slowdown` > 1 after continuation cues ("...and uh", "a large"), < 1 after completion cues ("that's it",
"thanks"). Events:
    speech_start  customer started talking (after `min_speech_frames` frames)  -> barge-in
    phrase_end    silence reached `phrase_ms`                                  -> transcribe the phrase now
    eager_eot     H >= eager                                                   -> start the reply speculatively
    eot           H >= 1                                                       -> commit the turn
Speech resuming before `eot` resets H (the speculative reply is discarded by the caller).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

COMPLETE = ("that's it", "thats it", "that's all", "thats all", "that's everything", "thats everything",
            "that'll be all", "thatll be all", "that will be all", "thanks", "thank you", "nothing else", "i'm good",
            "im good", "that's good", "no that's it", "yes", "yeah", "yep", "correct", "no thanks")
CONTINUE = {"and", "uh", "um", "uhh", "umm", "with", "a", "an", "the", "plus", "also", "some", "of", "make", "get",
            "can", "could", "i'll", "ill", "i'd", "id", "like", "one", "two", "three",
            "extra", "no", "add", "want", "have", "me", "hmm", "actually", "wait", "to", "for", "or"}
# Size words are NOT continuation cues: "can you make the shake a small?" ends a correction, and treating "small"
# as mid-thought made the agent wait 3.9-4.8 s in simulation.


def semantic_slowdown(text: str) -> float:
    """>1: they're mid-thought (wait longer); <1: they sound finished (commit sooner); 1: no opinion."""
    t = re.sub(r"[^a-z' ]+", " ", (text or "").lower()).strip()
    if not t:
        return 1.0
    if any(t.endswith(c) for c in COMPLETE):
        return 0.5
    if t.split()[-1] in CONTINUE:
        return 6.0                  # menu-board pauses run 1-3 s; 2.5x and 4x still cut off ~2 s pauses in simulation.
                                    # Customers almost never END a turn on "and uh", so a long wait here is cheap.
    return 1.0


@dataclass
class TurnConfig:
    frame_ms: float = 32.0
    base_ms: float = 800.0          # neutral silence needed to commit (scaled by semantic_slowdown); 600 confirmed
                                    # long orders mid-way at natural sentence pauses in simulation
    eager: float = 0.45             # fraction of the hazard that triggers the speculative reply
    phrase_ms: float = 240.0        # silence that closes a phrase for transcription
    on_threshold: float = 0.5       # p_speech counted as speech
    min_speech_frames: int = 3      # ~100 ms of speech before speech_start (horns/clicks rarely last)
    semantic: bool = True           # False = plain fixed-timeout baseline


@dataclass
class TurnDetector:
    cfg: TurnConfig = field(default_factory=TurnConfig)
    state: str = "idle"             # idle | speaking | paused
    hazard: float = 0.0
    speech_run: int = 0
    silence_ms: float = 0.0
    text: str = ""
    eager_sent: bool = False
    phrase_sent: bool = False

    def set_text(self, text: str):
        self.text = text

    def reset(self):
        self.state, self.hazard, self.speech_run, self.silence_ms = "idle", 0.0, 0, 0.0
        self.text, self.eager_sent, self.phrase_sent = "", False, False

    def update(self, p_speech: float) -> list[str]:
        c, ev = self.cfg, []
        speech = p_speech >= c.on_threshold
        self.speech_run = self.speech_run + 1 if speech else 0
        if self.state == "idle":
            if self.speech_run >= c.min_speech_frames:
                self.state = "speaking"
                ev.append("speech_start")
            return ev
        if speech and self.speech_run >= 2:                          # (re)started talking
            if self.state == "paused":
                ev.append("resume")
            self.state, self.hazard, self.silence_ms = "speaking", 0.0, 0.0
            self.eager_sent = self.phrase_sent = False
            return ev
        if speech:
            return ev
        self.state = "paused"
        self.silence_ms += c.frame_ms
        if not self.phrase_sent and self.silence_ms >= c.phrase_ms:
            self.phrase_sent = True
            ev.append("phrase_end")
        slow = semantic_slowdown(self.text) if c.semantic else 1.0
        self.hazard += (1.0 - p_speech) * c.frame_ms / (c.base_ms * slow)
        if not self.eager_sent and self.hazard >= c.eager:
            self.eager_sent = True
            ev.append("eager_eot")
        if self.hazard >= 1.0:
            ev.append("eot")
            self.state, self.hazard, self.silence_ms = "idle", 0.0, 0.0
            self.eager_sent = self.phrase_sent = False
            self.speech_run = 0
        return ev
