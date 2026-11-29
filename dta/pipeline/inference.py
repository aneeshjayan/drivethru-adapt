"""Inference layer: audio in -> transcript, order, reply, per-stage latency out.

    from dta.pipeline.inference import DriveThruPipeline
    pipe = DriveThruPipeline.from_config("configs/pipeline.yaml", ["frontend.denoise.oa_alpha=0.4"])
    res = pipe.run_file("order.wav", far_path="agent_prompt.wav")      # mono or multichannel wav
    print(res.transcript, res.order, res.reply, res.timings_ms)

One utterance = one customer turn on a fresh order. For a multi-turn session keep the agent:
    sess = pipe.session(); sess.turn(audio1); sess.turn(audio2); sess.agent.order.canonical()

Prices and item names in the result come only from the menu via the order state machine.
"""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from dta.agent.ordering import OrderingAgent
from dta.core.menu import Menu
from dta.nlu.extractor import LLMExtractor, RuleExtractor
from dta.pipeline.config import load_config
from dta.pipeline.stages import FrontEnd, ModelCache, build_asr

SR = 16000


@dataclass
class InferenceResult:
    transcript: str
    grounded_text: str
    order: list
    order_detail: dict
    reply: str
    handoff: bool
    timings_ms: dict = field(default_factory=dict)
    audio_sec: float = 0.0

    @property
    def rtf(self) -> float:
        return sum(self.timings_ms.values()) / 1000 / max(self.audio_sec, 1e-9)

    def to_dict(self) -> dict:
        return asdict(self) | {"rtf": round(self.rtf, 4)}


def to_16k(audio: np.ndarray, sr: int) -> np.ndarray:
    """(N,) or (M, N) at any rate -> float64 at 16 kHz."""
    a = np.asarray(audio, dtype=np.float64)
    return a if sr == SR else resample_poly(a, SR, sr, axis=-1)


def read_wav(path: str | Path) -> tuple[np.ndarray, int]:
    import soundfile as sf
    a, sr = sf.read(str(path), always_2d=True)          # (N, M)
    a = a.T
    return (a[0] if a.shape[0] == 1 else a), sr


class Session:
    def __init__(self, pipe: "DriveThruPipeline"):
        self.pipe = pipe
        self.agent = pipe.new_agent()

    def turn(self, audio, sr=SR, far_end=None, far_sr=None) -> InferenceResult:
        return self.pipe.run(audio, sr, far_end, agent=self.agent, far_sr=far_sr)


class DriveThruPipeline:
    def __init__(self, cfg: dict, asr=None, models: ModelCache | None = None):
        self.cfg = cfg
        self.menu = Menu.load(cfg["menu"])
        self.models = models or ModelCache()
        self.frontend = FrontEnd(cfg["frontend"], self.models)
        self.asr = asr if asr is not None else build_asr(cfg["asr"], self.menu)

    @classmethod
    def from_config(cls, path: str | Path | None = None, overrides=None, **kw) -> "DriveThruPipeline":
        return cls(load_config(path, overrides), **kw)

    def new_agent(self) -> OrderingAgent:
        a = self.cfg["agent"]
        ex = (LLMExtractor(self.menu, url=a["llm_url"], model=a["llm_model"]) if a["extractor"] == "llm"
              else RuleExtractor(self.menu))
        return OrderingAgent(self.menu, ex, grounding=a["grounding"], max_failures=a["max_failures"])

    def session(self) -> Session:
        return Session(self)

    # ---- the three layers, usable separately
    def enhance(self, audio, sr=SR, far_end=None, clean_ref=None, far_sr=None):
        far = None if far_end is None else to_16k(far_end, far_sr or sr)
        return self.frontend(to_16k(audio, sr), far=far, clean_ref=clean_ref)

    def understand(self, transcript: str, agent: OrderingAgent | None = None):
        agent = agent or self.new_agent()
        t0 = time.perf_counter()
        res = agent.handle(transcript)
        turn = next(e for e in res.events if e["kind"] == "turn")
        return agent, res, turn, (time.perf_counter() - t0) * 1000

    def _result(self, transcript, asr_ms, fe_t, n, agent):
        agent, res, turn, nlu_ms = self.understand(transcript, agent)
        return InferenceResult(transcript=transcript, grounded_text=turn["grounded_text"],
                               order=agent.order.canonical(), order_detail=json.loads(agent.order.to_json()),
                               reply=res.reply, handoff=res.handoff,
                               timings_ms={**{k: round(v, 2) for k, v in fe_t.items()},
                                           "asr_ms": round(asr_ms, 2), "agent_ms": round(nlu_ms, 2)},
                               audio_sec=n / SR)

    # ---- end to end
    def run(self, audio, sr=SR, far_end=None, clean_ref=None, agent=None, far_sr=None) -> InferenceResult:
        y, fe_t = self.enhance(audio, sr, far_end, clean_ref, far_sr)
        t0 = time.perf_counter()
        text = self.asr.transcribe([y])[0]
        return self._result(text, (time.perf_counter() - t0) * 1000, fe_t, len(y), agent)

    def run_batch(self, items: list[dict]) -> list[InferenceResult]:
        """items: [{"audio": ..., "sr": 16000, "far_end": optional}] - front-end per item, ASR batched."""
        enhanced = [self.enhance(it["audio"], it.get("sr", SR), it.get("far_end"), it.get("clean_ref"),
                                 it.get("far_sr")) for it in items]
        t0 = time.perf_counter()
        texts = self.asr.transcribe([y for y, _ in enhanced])
        asr_each = (time.perf_counter() - t0) * 1000 / max(1, len(items))
        return [self._result(tx, asr_each, t, len(y), None) for (y, t), tx in zip(enhanced, texts)]

    def run_file(self, path, far_path=None) -> InferenceResult:
        audio, sr = read_wav(path)
        far, fsr = None, None
        if far_path:
            far, fsr = read_wav(far_path)
            far = far if far.ndim == 1 else far[0]
        return self.run(audio, sr, far_end=far, far_sr=fsr)
