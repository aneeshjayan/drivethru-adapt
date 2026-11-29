"""Acoustic echo cancellation for full-duplex drive-thru audio (agent TTS leaking from the speaker post).

Three stages, compared in scripts/eval/frontend_compare.py:

1. `dta.audio.frontend.nlms_aec`: time-domain NLMS, one sample at a time. Simple, slow to converge on
   long echo paths, O(L) per sample.
2. `pbfdaf_aec`: partitioned-block frequency-domain adaptive filter. This is the algorithm family behind
   SpeexDSP's MDF ("multidelay block frequency domain") and the linear stage of WebRTC AEC3. Per-bin
   step normalisation decorrelates speech input, so it converges much faster than NLMS on coloured
   far-end signals like TTS. Cost is O(log B) per sample.
3. `residual_echo_suppress`: the linear filter can't model the speaker post's nonlinearity (cheap cone,
   clipping amplifier), so a spectral suppressor removes the residual using the linear echo estimate as a
   guide. AEC3 and DeepVQE-style systems do the same thing, with a neural network in place of this rule.

These are reference implementations meant to be testable and readable, not tuned production code.
No double-talk detector: the step size is kept small and the harness lets the filter converge on
agent-only audio before the customer barges in, which is the realistic barge-in order of events.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import istft, stft

SR = 16000


def pbfdaf_aec(mic: np.ndarray, far_end: np.ndarray, block: int = 256, partitions: int = 4,
               mu: float = 0.2, smooth: float = 0.9, reg: float = 0.1, eps: float = 1e-10,
               far_floor: float = 3e-3) -> tuple[np.ndarray, np.ndarray]:
    """Constrained partitioned-block FDAF (overlap-save). Filter length = block * partitions.

    Step normalisation: per-bin far-end power summed over partitions, initialised from the first block
    (starting from ~0 makes the first steps ~10x too large and diverges), plus a regulariser proportional
    to the mean power so that bins between speech harmonics, which are nearly empty, don't take huge steps.
    Measured (tests): >100 dB ERLE on white far-end; ~20 dB on harmonic speech-like far-end within 3 s,
    where per-sample NLMS reaches more. Its advantage is cost (O(log B) per sample vs O(L)), not
    convergence on harmonic input.

    Far-end activity gate: adapt only when the current far-end block RMS exceeds `far_floor` (dBFS-style
    absolute level; the far end is our own digital TTS, so its level is known). Without it, ambient mic noise
    during near-silent playback (X tiny, E large -> step ~ E/X) diverged the filter to -44 dB ERLE.

    Returns (error signal = echo-cancelled mic, linear echo estimate), both len(mic).
    """
    n = len(mic)
    far = np.zeros(n)
    far[: min(n, len(far_end))] = far_end[:n]
    f = PBFDAF(block, partitions, mu, smooth, reg, eps, far_floor)
    e, y = f.process(np.asarray(mic, dtype=np.float64), far, flush=True)
    return e[:n], y[:n]


class PBFDAF:
    """Streaming form of `pbfdaf_aec`: feed any-size chunks of (mic, far_end), get echo-cancelled audio back.

    Output lags input by < one block (256 samples = 16 ms) because work is done in whole blocks; `flush=True`
    zero-pads the tail (offline use). State (filter, far-end history, power estimate) persists across calls.
    """

    def __init__(self, block=256, partitions=4, mu=0.2, smooth=0.9, reg=0.1, eps=1e-10, far_floor=3e-3):
        self.B, self.mu, self.smooth, self.reg, self.eps, self.far_floor = block, mu, smooth, reg, eps, far_floor
        K = block + 1                                           # rfft bins of a 2*block FFT
        self.W = np.zeros((partitions, K), dtype=complex)
        self.Xbuf = np.zeros((partitions, K), dtype=complex)    # Xbuf[p] = spectrum of block k-p
        self.P = None
        self.p_ref = eps                                        # peak mean far-end power seen so far
        self.prev_far = np.zeros(block)
        self.mic_q = np.zeros(0)
        self.far_q = np.zeros(0)

    def _block(self, d: np.ndarray, xf: np.ndarray):
        B = self.B
        seg = np.concatenate([self.prev_far, xf])               # [previous block, current block]
        self.prev_far = xf
        self.Xbuf = np.roll(self.Xbuf, 1, axis=0)
        self.Xbuf[0] = np.fft.rfft(seg)
        y = np.fft.irfft(np.sum(self.W * self.Xbuf, axis=0))[B:]   # overlap-save: keep the last block
        e = d - y
        if np.sqrt(np.mean(xf ** 2)) >= self.far_floor:
            E = np.fft.rfft(np.concatenate([np.zeros(B), e]))
            cur = np.sum(np.abs(self.Xbuf) ** 2, axis=0)
            self.P = cur.copy() if self.P is None else self.smooth * self.P + (1 - self.smooth) * cur
            self.p_ref = max(self.p_ref, float(self.P.mean()))
            # regulariser tracks the *peak* far-end level: in TTS pauses / leading near-silence the current power
            # is tiny and ambient mic noise would otherwise drive huge updates (observed: -70 dB ERLE divergence)
            G = self.mu * np.conj(self.Xbuf) * E[None, :] / (self.P[None, :] + self.reg * self.p_ref + self.eps)
            # gradient constraint: keep each partition a causal length-`block` filter (no circular wrap)
            g = np.fft.irfft(G, axis=1)
            g[:, B:] = 0.0
            self.W += np.fft.rfft(g, axis=1)
        return e, y

    def process(self, mic: np.ndarray, far: np.ndarray, flush: bool = False) -> tuple[np.ndarray, np.ndarray]:
        self.mic_q = np.concatenate([self.mic_q, mic])
        self.far_q = np.concatenate([self.far_q, far[: len(mic)], np.zeros(max(0, len(mic) - len(far)))])
        if flush and len(self.mic_q) % self.B:
            pad = self.B - len(self.mic_q) % self.B
            self.mic_q = np.concatenate([self.mic_q, np.zeros(pad)])
            self.far_q = np.concatenate([self.far_q, np.zeros(pad)])
        es, ys = [], []
        while len(self.mic_q) >= self.B:
            e, y = self._block(self.mic_q[: self.B], self.far_q[: self.B])
            es.append(e)
            ys.append(y)
            self.mic_q, self.far_q = self.mic_q[self.B:], self.far_q[self.B:]
        if not es:
            return np.zeros(0), np.zeros(0)
        return np.concatenate(es), np.concatenate(ys)


def nlms_reg(far_end: np.ndarray, taps: int, frac: float = 0.1) -> float:
    """NLMS regulariser scaled to the far-end level (an absolute 1e-6 diverges in playback pauses)."""
    return frac * taps * float(np.mean(far_end ** 2)) + 1e-10


def residual_echo_suppress(err: np.ndarray, echo_est: np.ndarray, sr: int = SR, n_fft: int = 512,
                           hop: int = 128, over: float = 2.0, floor_db: float = -18.0,
                           smooth: float = 0.6) -> np.ndarray:
    """Spectral residual-echo suppressor: G = max(1 - over*|Y_echo|^2/|E|^2, floor), smoothed in time.

    Uses the linear echo estimate as a proxy for where the nonlinear residual sits in time-frequency.
    """
    _, _, E = stft(err, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, Y = stft(echo_est, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    T = min(E.shape[1], Y.shape[1])
    E, Y = E[:, :T], Y[:, :T]
    g_floor = 10 ** (floor_db / 20)
    G = np.clip(1.0 - over * np.abs(Y) ** 2 / (np.abs(E) ** 2 + 1e-12), g_floor, 1.0)
    for t in range(1, T):                                       # attack fast, release slow
        G[:, t] = np.minimum(G[:, t], smooth * G[:, t - 1] + (1 - smooth) * 1.0)
    _, out = istft(G * E, fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    out = out[: len(err)]
    return np.pad(out, (0, len(err) - len(out)))


def erle_db(mic: np.ndarray, out: np.ndarray, region: slice | None = None) -> float:
    """Echo return loss enhancement on an echo-only region: 10 log10(E[mic^2] / E[out^2])."""
    region = region or slice(None)
    return float(10 * np.log10((np.mean(mic[region] ** 2) + 1e-12) / (np.mean(out[region] ** 2) + 1e-12)))
