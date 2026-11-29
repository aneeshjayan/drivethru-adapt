"""GEV vs MVDR vs delay-and-sum on a simulated 4-mic drive-thru post.

Scene: the customer's speech arrives from one direction; an idling engine (the car behind, or
the customer's own engine) arrives from another direction; plus uncorrelated mic/wind noise.
Because the beamformers are linear, we apply each filter separately to the speech and noise
components and measure output SNR exactly.

  python scripts/eval/beamformer_demo.py
"""
from __future__ import annotations

import json

import numpy as np

from dta.audio import augment, beamform as bf, frontend

SR = 16000


def frac_delay(x: np.ndarray, d: float) -> np.ndarray:
    """Delay by d samples (fractional) via a frequency-domain phase shift."""
    n = len(x)
    f = np.fft.rfftfreq(n)
    return np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * f * d), n)


def scene(seed=0, mics=4, spacing_m=0.05, speech_deg=10, engine_deg=-60, sir_db=0.0, wind_db=10.0):
    rng = np.random.default_rng(seed)
    n = SR * 4
    t = np.arange(n) / SR
    # speech proxy: 1 s silence, 2.5 s voiced harmonic stack with syllable-rate modulation, 0.5 s silence
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.5 * t)
    voiced = sum(np.sin(2 * np.pi * np.cumsum(k * f0) / SR) / k for k in range(1, 20))
    env = (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2
    speech = voiced * env * ((t > 1.0) & (t < 3.5))
    engine = augment.engine_idle(n, SR, rng)
    c = 343.0

    def array(sig, deg):
        tau = spacing_m * np.sin(np.deg2rad(deg)) / c * SR
        return np.stack([frac_delay(sig, m * tau) for m in range(mics)])

    S = array(speech, speech_deg)
    E = array(engine, engine_deg)
    E *= np.sqrt(np.mean(S[0][speech != 0] ** 2) / np.mean(E[0] ** 2) / 10 ** (sir_db / 10))
    Wn = rng.standard_normal((mics, n))
    Wn *= np.sqrt(np.mean(S[0][speech != 0] ** 2) / np.mean(Wn ** 2) / 10 ** (wind_db / 10))
    return S, E + Wn, (t > 1.0) & (t < 3.5)


def out_snr(W, S, N):
    ys = bf.apply_weights(W, bf.to_stft(S))
    yn = bf.apply_weights(W, bf.to_stft(N))
    return 10 * np.log10(np.sum(np.abs(ys) ** 2) / np.sum(np.abs(yn) ** 2))


def in_snr(S, N):
    return 10 * np.log10(np.sum(S[0] ** 2) / np.sum(N[0] ** 2))


def main():
    rows = []
    for sir in (5.0, 0.0, -5.0, -10.0):
        S, N, active = scene(sir_db=sir)
        X = bf.to_stft(S + N)
        hop = 128
        frames = np.array([active[min(i * hop, len(active) - 1)] for i in range(X.shape[2])])
        res = {"input_engine_SIR_dB": sir, "mic0_SNR_dB": round(in_snr(S, N), 2)}
        # oracle masks (upper bound) and VAD masks (deployable without training)
        Sx, Nx = bf.to_stft(S), bf.to_stft(N)
        oracle_s = (np.abs(Sx[0]) ** 2 > np.abs(Nx[0]) ** 2).astype(float)
        masks = {"oracle": (oracle_s, 1 - oracle_s), "vad": bf.vad_mask(X, frames)}
        for mname, (ms, mn) in masks.items():
            phi_s = bf.spatial_covariance(X, ms)
            phi_n = bf.spatial_covariance(X, mn)
            phi_ss = phi_s - phi_n
            v, U = np.linalg.eigh(phi_ss)
            phi_ss = np.einsum("fij,fj,fkj->fik", U, np.clip(v, 0, None), U.conj())
            for meth, fn in (("gev", bf.gev_weights), ("mvdr", bf.mvdr_weights)):
                res[f"{meth}_{mname}_SNR_dB"] = round(out_snr(fn(phi_ss, phi_n), S, N), 2)
        das = frontend.delay_and_sum(S + N, max_shift=8)
        # delay-and-sum is a time-domain filter: estimate its output SNR with the same alignment applied to S, N
        d = [frontend.gcc_phat_delay(ch, (S + N)[0], 8) for ch in (S + N)]
        s_out = np.mean([np.roll(S[i], -d[i]) for i in range(len(d))], axis=0)
        n_out = np.mean([np.roll(N[i], -d[i]) for i in range(len(d))], axis=0)
        res["delay_and_sum_SNR_dB"] = round(10 * np.log10(np.sum(s_out ** 2) / np.sum(n_out ** 2)), 2)
        rows.append(res)
    print(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    main()
