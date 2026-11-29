"""Builders that turn config blocks into callable layers.

    FrontEnd(cfg["frontend"])(audio (M,N) | (N,), far=None, clean_ref=None) -> (mono 16 kHz, timings_ms)
    build_asr(cfg["asr"], menu) -> object with .transcribe([audio]) -> [text]

Layer order is fixed: AEC (every mic that is used) -> spatial (M -> 1) -> denoise + Observation Adding.
Neural models are loaded once per (type, params) through ModelCache, so ten configs that all use
DeepFilterNet share one copy on the GPU.
"""
from __future__ import annotations

import time
from typing import Callable

import numpy as np

from dta.audio import aec as aec_mod
from dta.audio import beamform as bf
from dta.audio import enhance, frontend

SR = 16000


class ModelCache:
    def __init__(self):
        self._m: dict = {}

    def get(self, kind: str, **params) -> Callable[[np.ndarray], np.ndarray]:
        key = (kind, tuple(sorted((k, v) for k, v in params.items() if v is not None)))
        if key not in self._m:
            from dta.audio import neural_se
            self._m[key] = neural_se.LOADERS[kind](**{k: v for k, v in params.items() if v is not None})
        return self._m[key]


def denoiser_params(dcfg: dict) -> dict:
    if dcfg["type"] == "deepfilternet":
        return {"atten_lim_db": dcfg.get("atten_lim_db"), "post_filter": dcfg.get("post_filter", False)}
    return {}


# ------------------------------------------------------------------ masks for the spatial layer
def active_frames(x: np.ndarray, frame: int = 480, rel: float = 0.05) -> np.ndarray:
    """Frame-level activity from a CLEAN reference (oracle) - evaluation only."""
    e = np.array([np.sqrt(np.mean(x[i:i + frame] ** 2)) for i in range(0, len(x) - frame + 1, frame)])
    return e > rel * e.max()


def _frames_to_hops(act_frames: np.ndarray, T: int, frame: int, hop: int) -> np.ndarray:
    act = np.repeat(act_frames, frame)
    return np.array([act[min(t * hop, len(act) - 1)] for t in range(T)]) if len(act) else np.zeros(T, bool)


def make_masks(X: np.ndarray, x_ref: np.ndarray, scfg: dict, models: ModelCache, clean_ref=None):
    """(speech_mask, noise_mask), each (F, T)."""
    kind, hop = scfg["mask"], scfg["hop"]
    T = X.shape[2]
    if kind == "dfn":                                   # neural mask, linear filter (Heymann et al. 2016)
        E = bf.to_stft(models.get("deepfilternet")(x_ref)[None], n_fft=scfg["n_fft"], hop=hop)[0]
        Tm = min(E.shape[1], T)
        ms = np.zeros(X.shape[1:])
        ms[:, :Tm] = np.clip(np.abs(E[:, :Tm]) ** 2 / (np.abs(X[scfg["ref_mic"], :, :Tm]) ** 2 + 1e-10), 0, 1)
        return ms, 1 - ms
    if kind == "oracle_vad":
        if clean_ref is None:
            raise ValueError("mask=oracle_vad needs clean_ref (evaluation only; use dfn or energy_vad to deploy)")
        return bf.vad_mask(X, _frames_to_hops(active_frames(clean_ref), T, 480, hop))
    if kind == "energy_vad":
        spans = frontend.energy_vad(x_ref)
        act = np.zeros(len(x_ref), bool)
        for a, b in spans:
            act[a:b] = True
        return bf.vad_mask(X, np.array([act[min(t * hop, len(act) - 1)] for t in range(T)]))
    raise ValueError(kind)


# ------------------------------------------------------------------ front-end
class FrontEnd:
    def __init__(self, fcfg: dict, models: ModelCache | None = None):
        self.cfg = fcfg
        self.models = models or ModelCache()
        d = fcfg["denoise"]
        self.denoiser = self.models.get(d["type"], **denoiser_params(d)) if d["type"] != "none" else None
        # the DFN mask model for gev/mvdr loads on the first multichannel input (mono input never needs it)

    def _aec(self, mic: np.ndarray, far: np.ndarray) -> np.ndarray:
        a = self.cfg["aec"]
        if a["type"] == "nlms":
            e = frontend.nlms_aec(mic, far, taps=a["taps"], mu=a["mu"], eps=aec_mod.nlms_reg(far, a["taps"]))
            y_lin = mic - e
        else:
            e, y_lin = aec_mod.pbfdaf_aec(mic, far, block=a["block"], partitions=a["partitions"], mu=a["mu"],
                                          far_floor=a["far_floor"])
        if a["res"]:
            e = aec_mod.residual_echo_suppress(e, y_lin, over=a["res_over"], floor_db=a["res_floor_db"])
        return e

    def __call__(self, audio: np.ndarray, far: np.ndarray | None = None, clean_ref: np.ndarray | None = None
                 ) -> tuple[np.ndarray, dict]:
        X = np.atleast_2d(np.asarray(audio, dtype=np.float64))
        s, t = self.cfg["spatial"], {}
        ref = min(s["ref_mic"], X.shape[0] - 1)
        multi = X.shape[0] > 1 and s["type"] != "none"
        used = range(X.shape[0]) if multi else [ref]

        t0 = time.perf_counter()
        if self.cfg["aec"]["type"] != "none" and far is not None:
            far = np.pad(np.asarray(far, dtype=np.float64)[: X.shape[1]], (0, max(0, X.shape[1] - len(far))))
            X = X.copy()
            for m in used:
                X[m] = self._aec(X[m], far)
        t["aec_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        if not multi:
            x = X[ref]
        elif s["type"] == "das":
            x = frontend.delay_and_sum(np.roll(X, -ref, axis=0), max_shift=s["max_shift"])
        else:
            Xs = bf.to_stft(X, n_fft=s["n_fft"], hop=s["hop"])
            ms, mn = make_masks(Xs, X[ref], s, self.models, clean_ref)
            x = bf.beamform(np.roll(X, -ref, axis=0), np.asarray(ms), np.asarray(mn), method=s["type"],
                            n_fft=s["n_fft"], hop=s["hop"])[0]
        t["spatial_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        y = x
        if self.denoiser is not None:
            y = self.denoiser(x)
            if self.cfg["denoise"]["oa_alpha"] > 0:
                y = enhance.observation_adding(y, x, float(self.cfg["denoise"]["oa_alpha"]))
        t["denoise_ms"] = (time.perf_counter() - t0) * 1000
        return np.asarray(y, dtype=np.float64)[: X.shape[1]], t


# ------------------------------------------------------------------ ASR
def build_asr(acfg: dict, menu=None):
    from dta.asr.backends import ParakeetASR, WhisperASR
    if acfg["type"] == "parakeet":
        return ParakeetASR(acfg["model"], providers=acfg["providers"], quantization=acfg["quantization"],
                           batch_size=acfg["batch_size"])
    model = acfg["model"] if acfg["model"].startswith("openai/") or "/" in acfg["model"] else "openai/whisper-small"
    prompt = ("Drive-thru order. Menu: " + ", ".join(it.name for it in menu.items.values())) \
        if acfg["keyterms"] and menu is not None else None
    return WhisperASR(model, adapter=acfg["adapter"], prompt=prompt, batch_size=acfg["batch_size"],
                      max_new_tokens=acfg["max_new_tokens"])
