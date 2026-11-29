"""Full-duplex voice agent, driven one audio chunk at a time.

    agent = VoiceAgent(cfg, n_mics=4, asr=..., tts=...)
    agent.start(t=0.0)                       # greeting
    for each 160 ms chunk at time t:  agent.step(mic_chunk, t)
    agent.items                              # what the agent plays and when (the far-end signal)

Per chunk: streaming front-end (AEC uses the agent's own playback as reference) -> Silero VAD per 32 ms frame ->
TurnDetector events:
    speech_start  while the agent is speaking -> barge-in: playback is cut
    phrase_end    the phrase is transcribed now, while the customer is still deciding (hides STT latency)
    eager_eot     reply prepared speculatively (agent on a copy of the order + TTS of the first clauses)
    resume        speculative reply discarded
    eot           commit: use the speculative reply if the transcript didn't change; if the reply still isn't ready
                  after `ack_after_ms`, play a cached "Okay." first (fast path)
Times are AUDIO time (seconds since session start); every model call's compute time is MEASURED on this machine
and added, so the latency report reflects this hardware running these models sequentially on one lane.
"""
from __future__ import annotations

import copy
import re
import time
from dataclasses import dataclass, field

import numpy as np

from dta.core.menu import Menu
from dta.nlu.extractor import RuleExtractor
from dta.agent.ordering import OrderingAgent
from dta.pipeline.stages import ModelCache
from dta.realtime.streaming_frontend import StreamingFrontEnd
from dta.realtime.turn import TurnConfig, TurnDetector

SR = 16000
GREETING = "Welcome to Sunset Grill! What can I get for you today?"
ACK = "Okay."
# Mic audio that matches the agent's own playback this closely is echo, not a customer.
ECHO_CORR = 0.55


def _words(text: str) -> list[str]:
    return re.sub(r"[^a-z0-9' ]+", " ", (text or "").lower()).split()


def is_self_echo(text: str, spoken: list[str]) -> bool:
    """True when the transcript is the agent's own greeting, acknowledgement, or reply coming back
    through the mic. A short hear must match entirely; a longer one mostly."""
    heard = _words(text)
    said = set(_words(" ".join(spoken)))
    if not heard or not said:
        return False
    hit = sum(w in said for w in heard)
    if len(heard) <= 4:
        return hit == len(heard)
    return hit / len(heard) >= 0.75


def echo_correlation(mic: np.ndarray, far: np.ndarray, sr: int = SR) -> float:
    """Peak correlation of the latest mic window with the recent far-end (what we sent to the speakers),
    over lags up to 300 ms. A delayed copy of our own TTS scores high; another voice does not."""
    mic = np.asarray(mic, np.float64).reshape(-1)
    far = np.asarray(far, np.float64).reshape(-1)
    win = int(0.12 * sr)
    if len(mic) < win or len(far) < win + 16:
        return 0.0
    m = mic[-win:]
    m = m - m.mean()
    mn = np.linalg.norm(m)
    if mn < 1e-5 or float(np.sqrt(np.mean(far ** 2))) < 0.008:
        return 0.0
    max_lag = min(int(0.30 * sr), len(far) - win)
    best = 0.0
    for lag in range(0, max_lag + 1, 16):
        seg = far[-(win + lag): len(far) - lag if lag else None]
        if len(seg) != win:
            continue
        seg = seg - seg.mean()
        sn = np.linalg.norm(seg)
        if sn < 1e-8:
            continue
        best = max(best, abs(float(np.dot(m, seg))) / (mn * sn))
    return best


class SileroStream:
    def __init__(self):
        import torch
        from silero_vad import load_silero_vad
        self.torch, self.m = torch, load_silero_vad()
        self.buf = np.zeros(0, np.float32)

    def process(self, y: np.ndarray) -> list[float]:
        self.buf = np.concatenate([self.buf, y.astype(np.float32)])
        out = []
        while len(self.buf) >= 512:
            fr = self.buf[:512]
            self.buf = self.buf[512:]
            g = 0.5 / (np.abs(fr).max() + 1e-6) if np.abs(fr).max() > 1 else 1.0
            with self.torch.no_grad():
                out.append(float(self.m(self.torch.from_numpy(fr * g), SR)))
        return out


@dataclass
class PlayItem:
    start: float
    audio: np.ndarray
    text: str
    kind: str                     # greeting | ack | reply
    turn: int

    @property
    def end(self) -> float:
        return self.start + len(self.audio) / SR


@dataclass
class VoiceAgent:
    cfg: dict
    n_mics: int
    asr: object
    tts: object
    models: ModelCache = field(default_factory=ModelCache)
    turn_cfg: TurnConfig = field(default_factory=TurnConfig)
    ack_after_ms: float = 350.0
    preroll_s: float = 0.3
    # Barge-in while the agent talks: >= barge_frames of the last barge_window VAD frames above barge_p.
    # Measured over agent playback: frames with the customer also talking exceed 0.5 45% of the time, echo-only
    # frames 1.7%. The earlier rule (8 consecutive frames >= 0.9) almost never fired and left the agent deaf.
    barge_p: float = 0.5
    barge_frames: int = 5
    barge_window: int = 12          # 12 x 32 ms = 384 ms
    echo_tail_s: float = 0.3
    order_agent_factory: object = None   # e.g. lambda: RemoteOrderAgent(AgentClient(url)) to use the agent-server
    greeting: str = GREETING             # spoken phrases; the live client loads them from the prompt-server
    ack: str = ACK

    def __post_init__(self):
        self.menu = Menu.load(self.cfg["menu"])
        self.order_agent = (self.order_agent_factory() if self.order_agent_factory else
                            OrderingAgent(self.menu, RuleExtractor(self.menu), grounding=self.cfg["agent"]["grounding"]))
        self.frontend = StreamingFrontEnd(self.cfg["frontend"], self.n_mics, self.models)
        self.vad = SileroStream()
        self.turn = TurnDetector(self.turn_cfg)
        self.items: list[PlayItem] = []
        self.log: list[dict] = []
        self.turns: list[dict] = []
        self.turn_idx = 0
        self.phrases: list[tuple[str, float]] = []
        self.seg: list[np.ndarray] = []
        self.spec = None
        self.t_eager = None
        self.out: list[np.ndarray] = []
        self.timing: dict[str, list[float]] = {"frontend_ms": [], "vad_ms": []}
        self.barged, self.recent = False, []
        self.spoken: list[str] = []
        self._mic_hist = np.zeros(0, np.float64)
        self._far_hist = np.zeros(0, np.float64)
        self.p_log: list[tuple[float, float, bool]] = []          # (time, p_speech, agent speaking) diagnostics
        self.tts.warm([self.greeting, self.ack, "Anything else?", "Please pull forward to the window.",
                       "Sorry, I didn't catch that. What can I get for you?"])

    # ------------------------------------------------ playback
    def start(self, t: float = 0.2):
        self._remember(self.greeting)
        self._schedule(self.tts.speak(self.greeting), t, "greeting", -1)

    def _remember(self, text: str):
        words = " ".join((text or "").split())
        if words:
            self.spoken = (self.spoken + [words])[-12:]

    def _schedule(self, clauses: list[dict], t_compute: float, kind: str, turn: int, not_before: float = 0.0):
        ready, prev_end, first = t_compute, not_before, None
        for c in clauses:
            self._remember(c.get("text", ""))
            ready += c["synth_ms"] / 1000
            st = max(ready, prev_end)
            it = PlayItem(st, c["audio"], c["text"], kind, turn)
            self.items.append(it)
            prev_end = it.end
            first = st if first is None else first
        return first, prev_end

    def far_at(self, t0: float, n: int) -> np.ndarray:
        out = np.zeros(n)
        for it in self.items:
            a = int(round((it.start - t0) * SR))
            lo, hi = max(0, a), min(n, a + len(it.audio))
            if lo < hi:
                out[lo:hi] += it.audio[lo - a: hi - a]
        return out

    def speaking_at(self, t: float, tail: float = 0.0) -> bool:
        """`tail` extends each item to cover the room's echo tail after the agent stops."""
        return any(it.start <= t < it.end + tail for it in self.items)

    def busy_until(self) -> float:
        return max([it.end for it in self.items], default=0.0)

    def _barge_in(self, t: float):
        kept = []
        for it in self.items:
            if it.start >= t:
                continue
            if it.end > t:
                it.audio = it.audio[: int((t - it.start) * SR)]
            kept.append(it)
        self.items = kept

    # ------------------------------------------------ per chunk
    def _note_echo(self, mic: np.ndarray, far: np.ndarray) -> bool:
        """Remember this chunk's mic and the samples actually sent to the speakers. True when the mic
        is still just that playback coming back, so it must not open a customer turn."""
        mic = np.asarray(mic, np.float64).reshape(-1)
        far = np.asarray(far, np.float64).reshape(-1)
        keep_m, keep_f = int(0.5 * SR), int(0.7 * SR)
        self._mic_hist = np.concatenate([self._mic_hist, mic])[-keep_m:]
        self._far_hist = np.concatenate([self._far_hist, far])[-keep_f:]
        return echo_correlation(self._mic_hist, self._far_hist) >= ECHO_CORR

    def step(self, chunk: np.ndarray, t0: float, far: np.ndarray | None = None):
        n = chunk.shape[-1]
        if far is None:
            far = self.far_at(t0, n)
        far = np.asarray(far, np.float64).reshape(-1)
        if len(far) < n:
            far = np.pad(far, (0, n - len(far)))
        far = far[:n]
        mic0 = chunk[0] if getattr(chunk, "ndim", 1) == 2 else chunk
        echoing = self._note_echo(mic0[:n], far)
        y, fe_t = self.frontend.process(chunk, far)
        fe_ms = sum(fe_t.values())
        self.timing["frontend_ms"].append(fe_ms)
        self.out.append(y)
        self.seg.append(y)
        tv = time.perf_counter()
        probs = self.vad.process(y)
        vad_ms = (time.perf_counter() - tv) * 1000
        self.timing["vad_ms"].append(vad_ms)
        t_avail = t0 + n / SR + (fe_ms + vad_ms) / 1000          # chunk processed: algorithmic + compute latency
        for i, p in enumerate(probs):
            tf = t0 + (i + 1) * 512 / SR                          # audio time of this VAD frame
            self.p_log.append((tf, p, self.speaking_at(tf, tail=self.echo_tail_s)))
            if echoing and self.speaking_at(tf, tail=self.echo_tail_s) and not self.barged:
                # The mic is the agent's own voice. Drop it before the barge-in rule can cut playback.
                p = 0.0
                self.recent = []
            elif self.speaking_at(tf, tail=self.echo_tail_s) and not self.barged:
                # The agent is talking: residual echo must not open a customer turn. Only strong, sustained
                # speech counts, and it means the customer is barging in.
                self.recent = (self.recent + [p >= self.barge_p])[-self.barge_window:]
                if sum(self.recent) < self.barge_frames:
                    p = 0.0
                else:
                    self.barged = True
                    self._barge_in(t_avail)
                    self.log.append({"t": round(t_avail, 3), "event": "barge_in_stop", "turn": self.turn_idx})
                    for _ in range(self.turn_cfg.min_speech_frames):
                        for ev in self.turn.update(1.0):
                            self._on(ev, t_avail)
            elif not self.speaking_at(tf, tail=self.echo_tail_s):
                self.barged, self.recent = False, []
            for ev in self.turn.update(p):
                self._on(ev, t_avail)
        if self.turn.state == "idle" and not self.phrases:      # outside a turn keep only a short pre-roll
            tail = np.concatenate(self.seg)[-int(self.preroll_s * SR):]
            self.seg = [tail]

    def _on(self, ev: str, t: float):
        self.log.append({"t": round(t, 3), "event": ev, "turn": self.turn_idx})
        if ev == "phrase_end":
            audio = np.concatenate(self.seg)
            self.seg = []
            t1 = time.perf_counter()
            text = self.asr.transcribe([audio])[0] if len(audio) > SR * 0.2 else ""
            ms = (time.perf_counter() - t1) * 1000
            if is_self_echo(text, self.spoken):
                self.log.append({"t": round(t, 3), "event": "self_echo", "text": text, "stt_ms": round(ms, 1)})
                text = ""
            if text.strip():
                self.phrases.append((text, t + ms / 1000))
                self.turn.set_text(" ".join(p for p, _ in self.phrases))
            self.log.append({"t": round(t, 3), "event": "phrase_text", "text": text, "stt_ms": round(ms, 1)})
        elif ev == "eager_eot":
            self.t_eager = t
            self.spec = self._prepare(t)
        elif ev == "resume":
            self.spec, self.t_eager = None, None
        elif ev == "eot":
            self._commit(t)

    def _text(self) -> str:
        return " ".join(p for p, _ in self.phrases).strip()

    def _prepare(self, t: float):
        text = self._text()
        if not text:
            return None
        t_start = max([t] + [r for _, r in self.phrases])
        trial = copy.deepcopy(self.order_agent)
        t1 = time.perf_counter()
        res = trial.handle(text)
        agent_ms = (time.perf_counter() - t1) * 1000
        clauses = []
        if res.data.get("processing"):                 # the model asked for a hold line before the answer
            clauses.extend(self.tts.speak(res.data["processing"]))
        clauses.extend(self.tts.speak(res.reply))
        return {"text": text, "reply": res.reply, "agent": trial, "res": res, "clauses": clauses,
                "t_start": t_start, "agent_ms": agent_ms}

    def _commit(self, t: float):
        text = self._text()
        rec = {"turn": self.turn_idx, "t_eot": t, "t_eager": self.t_eager, "text": text}
        if not text:
            rec["empty"] = True                                   # noise woke the detector; say nothing
        else:
            spec = self.spec if (self.spec and self.spec["text"] == text) else None
            used_spec = spec is not None
            spec = spec or self._prepare(t)
            self.order_agent = spec["agent"]
            ready0 = spec["t_start"] + (spec["agent_ms"] + spec["clauses"][0]["synth_ms"]) / 1000
            not_before = t
            ack = None
            if not spec["res"].data.get("processing") and ready0 - t > self.ack_after_ms / 1000:
                ack_c = self.tts.speak(self.ack)
                a_first, a_end = self._schedule(ack_c, t, "ack", self.turn_idx)
                ack, not_before = a_first, a_end
            first, end = self._schedule(spec["clauses"], spec["t_start"] + spec["agent_ms"] / 1000, "reply",
                                        self.turn_idx, not_before=not_before)
            last_ready = max(r for _, r in self.phrases)
            rec.update({"reply": spec["reply"], "speculative": used_spec, "ack_at": ack, "reply_at": first,
                        "first_audio_at": ack if ack is not None else first, "reply_end": end,
                        "stt_wait_ms": max(0.0, last_ready - t) * 1000, "agent_ms": spec["agent_ms"],
                        "tts_first_ms": spec["clauses"][0]["synth_ms"],
                        "tts_first_cached": spec["clauses"][0]["cached"], "handoff": spec["res"].handoff})
        self.turns.append(rec)
        self.phrases, self.spec, self.t_eager = [], None, None
        self.turn.set_text("")
        self.turn_idx += 1
