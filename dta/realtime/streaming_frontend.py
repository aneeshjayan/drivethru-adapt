"""Streaming front-end: chunk in (M mics x N samples, + far-end chunk) -> one cleaned chunk out.

Same layers as dta/pipeline/stages.FrontEnd, made causal:
  AEC      : one PBFDAF per used mic (state carried across chunks); residual suppressor on [context + chunk].
  spatial  : MVDR/GEV with RECURSIVE spatial covariances (exponential forgetting, time constant `tau_s`),
             updated only with the new chunk's STFT frames; weights recomputed every chunk. The mask for the new
             frames comes from DeepFilterNet run on a sliding window of the reference mic (or energy VAD).
             Until enough speech has been seen to estimate the speech covariance, the reference mic passes through.
  denoise  : optional, on [context + chunk], + Observation Adding.
Chunk size should be a multiple of the AEC block (256). Algorithmic latency = one chunk (160 ms default).
"""
from __future__ import annotations

import time

import numpy as np

from dta.audio import aec as aec_mod
from dta.audio import beamform as bf
from dta.audio import enhance
from dta.pipeline.stages import ModelCache, denoiser_params

SR = 16000


class StreamingFrontEnd:
    def __init__(self, fcfg: dict, n_mics: int, models: ModelCache | None = None, tau_s: float = 4.0,
                 window_s: float = 0.5, mask_fn=None):
        self.cfg, self.M = fcfg, n_mics
        self.models = models or ModelCache()
        a, s, d = fcfg["aec"], fcfg["spatial"], fcfg["denoise"]
        self.multi = n_mics > 1 and s["type"] != "none"
        self.ref = min(s["ref_mic"], n_mics - 1)
        self.used = list(range(n_mics)) if self.multi else [self.ref]
        self.aec = {m: aec_mod.PBFDAF(a["block"], a["partitions"], a["mu"], far_floor=a["far_floor"])
                    for m in self.used} if a["type"] == "pbfdaf" else None
        if a["type"] == "nlms":
            raise ValueError("streaming front-end supports aec.type pbfdaf or none (NLMS is per-sample Python)")
        self.n_fft, self.hop = s["n_fft"], s["hop"]
        self.win = int(window_s * SR)
        self.hist = np.zeros((n_mics, 0))                       # post-AEC history for STFT context / mask window
        self.e_hist = np.zeros((n_mics, 2048))                  # AEC error / echo-estimate context for the RES
        self.y_hist = np.zeros((n_mics, 2048))
        F = self.n_fft // 2 + 1
        self.S_s = np.zeros((F, n_mics, n_mics), complex)
        self.S_n = np.zeros((F, n_mics, n_mics), complex)
        self.w_s = np.zeros(F)
        self.w_n = np.zeros(F)
        self.lam = np.exp(-self.hop / (tau_s * SR))             # per-frame forgetting
        self.W = None
        self.mask_fn = mask_fn
        self.denoiser = self.models.get(d["type"], **denoiser_params(d)) if d["type"] != "none" else None
        self.out_hist = np.zeros(0)

    # -------------------------------------------------- masks
    def _mask(self, x_ref: np.ndarray, X_ref: np.ndarray) -> np.ndarray:
        if self.mask_fn is not None:
            return self.mask_fn(x_ref, X_ref)
        kind = self.cfg["spatial"]["mask"]
        if kind == "dfn":
            E = bf.to_stft(self.models.get("deepfilternet")(x_ref)[None], n_fft=self.n_fft, hop=self.hop)[0]
            T = min(E.shape[1], X_ref.shape[1])
            m = np.zeros(X_ref.shape)
            m[:, :T] = np.clip(np.abs(E[:, :T]) ** 2 / (np.abs(X_ref[:, :T]) ** 2 + 1e-10), 0, 1)
            return m
        if kind == "energy_vad":                                 # frame energy vs a running floor
            e = np.mean(np.abs(X_ref) ** 2, axis=0)
            floor = np.percentile(e, 20) + 1e-12
            return np.broadcast_to((e > 4 * floor).astype(float), X_ref.shape).copy()
        raise ValueError(f"streaming mask '{kind}' not supported (use dfn or energy_vad)")

    # -------------------------------------------------- main
    def process(self, chunk: np.ndarray, far: np.ndarray | None = None) -> tuple[np.ndarray, dict]:
        X = np.atleast_2d(np.asarray(chunk, dtype=np.float64))
        n = X.shape[1]
        t = {}
        t0 = time.perf_counter()
        a = self.cfg["aec"]
        if self.aec is not None and far is not None:
            farc = np.pad(np.asarray(far, dtype=np.float64)[:n], (0, max(0, n - len(far))))
            X = X.copy()
            for m in self.used:
                e, y = self.aec[m].process(X[m], farc)
                e = np.pad(e, (0, n - len(e)))[:n]
                y = np.pad(y, (0, n - len(y)))[:n]
                if a["res"]:
                    eh = np.concatenate([self.e_hist[m, -1024:], e])
                    yh = np.concatenate([self.y_hist[m, -1024:], y])
                    X[m] = aec_mod.residual_echo_suppress(eh, yh, over=a["res_over"], floor_db=a["res_floor_db"])[-n:]
                else:
                    X[m] = e
                self.e_hist[m] = np.concatenate([self.e_hist[m], e])[-2048:]
                self.y_hist[m] = np.concatenate([self.y_hist[m], y])[-2048:]
        t["aec_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        self.hist = np.concatenate([self.hist, X], axis=1)[:, -(self.win + n):]
        if not self.multi:
            x = X[self.ref]
        else:
            x = self._beamform(n)
        t["spatial_ms"] = (time.perf_counter() - t0) * 1000

        t0 = time.perf_counter()
        y = x
        if self.denoiser is not None:
            ctx = np.concatenate([self.out_hist[-4000:], x])
            yy = self.denoiser(ctx)[-n:]
            y = enhance.observation_adding(yy, x, float(self.cfg["denoise"]["oa_alpha"])) \
                if self.cfg["denoise"]["oa_alpha"] > 0 else yy
        self.out_hist = np.concatenate([self.out_hist, x])[-8000:]
        t["denoise_ms"] = (time.perf_counter() - t0) * 1000
        return np.asarray(y, dtype=np.float64), t

    def _beamform(self, n: int) -> np.ndarray:
        s = self.cfg["spatial"]
        H = np.roll(self.hist, -self.ref, axis=0)               # reference mic first
        if s["type"] == "das":
            from dta.audio.frontend import delay_and_sum
            return delay_and_sum(H, max_shift=s["max_shift"])[-n:]
        Xs = bf.to_stft(H, n_fft=self.n_fft, hop=self.hop)      # (M, F, T) over [window + chunk]
        mask = self._mask(H[0], Xs[0])
        new = min(Xs.shape[2], int(np.ceil(n / self.hop)))
        sl = slice(Xs.shape[2] - new - 1, Xs.shape[2] - 1)      # frames centred in the new chunk
        Xn, mn = Xs[:, :, sl], mask[:, sl]
        L = self.lam ** new
        xx = np.einsum("mft,nft->fmnt", Xn, Xn.conj())
        self.S_s = L * self.S_s + np.einsum("fmnt,ft->fmn", xx, mn)
        self.S_n = L * self.S_n + np.einsum("fmnt,ft->fmn", xx, 1 - mn)
        self.w_s = L * self.w_s + mn.sum(axis=1)
        self.w_n = L * self.w_n + (1 - mn).sum(axis=1)
        if self.w_s.mean() < 1 or self.w_n.mean() < 1:           # not enough evidence yet: pass the ref mic
            return H[0, -n:]
        phi_x = self.S_s / self.w_s[:, None, None]
        phi_n = self.S_n / self.w_n[:, None, None]
        phi_s = phi_x - phi_n
        v, U = np.linalg.eigh(phi_s)
        phi_s = np.einsum("fij,fj,fkj->fik", U, np.clip(v, 0, None), U.conj())
        self.W = bf.gev_weights(phi_s, phi_n) if s["type"] == "gev" else bf.mvdr_weights(phi_s, phi_n)
        y = bf.from_stft(bf.apply_weights(self.W, Xs), H.shape[1], n_fft=self.n_fft, hop=self.hop)
        return y[-n:]
