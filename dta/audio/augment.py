"""Drive-thru acoustic simulation for training-data augmentation and robustness eval.

Real drive-thru audio is: a cheap outdoor mic, a speaker box a metre away, idling engines,
wind, road traffic, staff chatter, and an 8 kHz-ish band-limited line. We simulate each piece
so we can (a) augment fine-tuning data and (b) report WER/entity error *per SNR bucket*.

Plug real noise (MUSAN, DEMAND, WHAM!, or recordings from a pilot store) via `mix_at_snr`.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

SR = 16000


def engine_idle(n: int, sr: int = SR, rng=None) -> np.ndarray:
    """Low-frequency harmonic rumble with RPM jitter (idling car)."""
    rng = rng or np.random.default_rng()
    t = np.arange(n) / sr
    f0 = rng.uniform(25, 45)
    jitter = 1 + 0.03 * np.sin(2 * np.pi * rng.uniform(0.2, 1.0) * t)
    x = sum((1 / k) * np.sin(2 * np.pi * f0 * k * jitter * t + rng.uniform(0, 6.28)) for k in range(1, 8))
    return x + 0.3 * _bandpass(rng.standard_normal(n), 40, 400, sr)


def wind(n: int, sr: int = SR, rng=None) -> np.ndarray:
    """Gusty low-passed noise; amplitude-modulated to mimic gusts hitting the mic."""
    rng = rng or np.random.default_rng()
    base = _lowpass(rng.standard_normal(n), 300, sr)
    gust = _lowpass(np.abs(rng.standard_normal(n)), 2, sr)
    return base * (0.3 + gust / (gust.max() + 1e-9))


def babble(n: int, sr: int = SR, rng=None, talkers: int = 4) -> np.ndarray:
    """Cheap speech-shaped babble proxy (replace with real overlapping speech when available)."""
    rng = rng or np.random.default_rng()
    out = np.zeros(n)
    for _ in range(talkers):
        env = _lowpass(np.abs(rng.standard_normal(n)), 4, sr)
        out += _bandpass(rng.standard_normal(n), 200, 3500, sr) * env
    return out


def car_horn(n: int, sr: int = SR, rng=None, honks: tuple[int, int] = (1, 3)) -> np.ndarray:
    """1-3 honks from a car in the queue: two-tone (low ~400 Hz + a major third up), buzzy harmonics,
    0.25-0.9 s each, with 15 ms attack / 40 ms release. Silence elsewhere: a loud *transient*,
    the kind of noise that triggers false barge-in."""
    rng = rng or np.random.default_rng()
    out = np.zeros(n)
    t_all = np.arange(n) / sr
    for _ in range(rng.integers(honks[0], honks[1] + 1)):
        dur = int(rng.uniform(0.25, 0.9) * sr)
        start = int(rng.integers(0, max(1, n - dur)))
        f1 = rng.uniform(370, 430)
        t = t_all[:dur]
        tone = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (f1, f1 * 1.26))   # square-ish = buzzy
        tone = _bandpass(tone, 300, 4000, sr)
        env = np.minimum(1, np.minimum(t / 0.015, (dur / sr - t) / 0.04))
        out[start:start + dur] += tone * np.clip(env, 0, 1)
    return out


def synthetic_rir(sr: int = SR, rt60: float = 0.25, rng=None) -> np.ndarray:
    """Exponentially decaying impulse response: mic-to-car distance + canopy reflections."""
    rng = rng or np.random.default_rng()
    n = int(rt60 * sr)
    decay = np.exp(-6.9 * np.arange(n) / n)
    rir = rng.standard_normal(n) * decay
    rir[0] = 1.0
    return rir / np.abs(rir).max()


def mix_at_snr(speech: np.ndarray, noise: np.ndarray, snr_db: float) -> np.ndarray:
    if len(noise) < len(speech):
        noise = np.tile(noise, int(np.ceil(len(speech) / len(noise))))
    noise = noise[: len(speech)]
    ps = np.mean(speech ** 2) + 1e-12
    pn = np.mean(noise ** 2) + 1e-12
    scale = np.sqrt(ps / (pn * 10 ** (snr_db / 10)))
    return speech + scale * noise


def speaker_box_channel(x: np.ndarray, sr: int = SR, clip: float = 0.9) -> np.ndarray:
    """Telephone-band filter + soft clipping: the post/menu-board hardware path."""
    y = _bandpass(x, 300, 3400, sr)
    y = y / (np.abs(y).max() + 1e-9)
    return np.tanh(y / clip) * clip


def drive_thru(speech: np.ndarray, snr_db: float, sr: int = SR, seed: int | None = None) -> np.ndarray:
    """Full chain: reverb -> noise mix (engine+wind+babble) -> hardware channel."""
    rng = np.random.default_rng(seed)
    wet = fftconvolve(speech, synthetic_rir(sr, rng.uniform(0.15, 0.4), rng))[: len(speech)]
    n = len(wet)
    noise = 1.0 * engine_idle(n, sr, rng) + rng.uniform(0.2, 0.8) * wind(n, sr, rng) + 0.4 * babble(n, sr, rng)
    return speaker_box_channel(mix_at_snr(wet, noise, snr_db), sr)


def snr_db(clean: np.ndarray, noisy: np.ndarray) -> float:
    noise = noisy[: len(clean)] - clean
    return 10 * np.log10((np.mean(clean ** 2) + 1e-12) / (np.mean(noise ** 2) + 1e-12))


def _bandpass(x, lo, hi, sr):
    return sosfilt(butter(4, [lo, hi], btype="band", fs=sr, output="sos"), x)


def _lowpass(x, hi, sr):
    return sosfilt(butter(2, hi, btype="low", fs=sr, output="sos"), x)
