"""Enhancement-for-ASR utilities: Observation Adding and artifact-aware signal metrics.

Why these exist: perceptual or SNR gains from a denoiser don't predict ASR gains. Iwamoto et al.
(Interspeech 2022, arXiv:2201.06685) split the enhanced signal into

    est = target + e_noise + e_artifact

with an orthogonal projection (BSS-Eval style) and showed that *artifacts*, not residual noise, are what
degrade ASR. Observation Adding (OA), y = (1 - a) * enhanced + a * noisy, trades a little noise back
for a large cut in artifacts, and improves ASR.

`decompose` gives SDR / SNR(residual noise) / SAR so the harness can show *why* a front-end helps or
hurts, next to the WER/MEER numbers that say *whether* it does.
"""
from __future__ import annotations

import numpy as np


def align_to(est: np.ndarray, ref: np.ndarray, max_lag: int = 1600) -> np.ndarray:
    """Shift `est` by the integer lag that best matches `ref` (neural SE models can add delay)."""
    n = len(ref)
    est = np.pad(est[:n], (0, max(0, n - len(est))))
    m = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(ref, m) * np.conj(np.fft.rfft(est, m)), m)
    cc = np.concatenate([cc[-max_lag:], cc[: max_lag + 1]])
    lag = int(np.argmax(cc) - max_lag)                       # est delayed by -lag relative to ref
    out = np.roll(est, lag)
    if lag > 0:
        out[:lag] = 0.0
    elif lag < 0:
        out[lag:] = 0.0
    return out


def observation_adding(enhanced: np.ndarray, noisy: np.ndarray, alpha: float,
                       align: bool = False, match_gain: bool = True) -> np.ndarray:
    """y = (1 - alpha) * enhanced + alpha * noisy.

    Enhanced output is least-squares gain-matched to the noisy input (many models peak-normalise their
    output), so the mix doesn't change level. Alignment is opt-in: measure a model's delay on CLEAN
    speech once and compensate it. Estimating the lag per utterance from noisy audio is unreliable:
    on Conv-TasNet it locked onto a pitch-period side peak (-50 samples) and cut SI-SDR by 3.6 dB.
    """
    n = len(noisy)
    enh = align_to(enhanced, noisy) if align else np.pad(enhanced[:n], (0, max(0, n - len(enhanced))))
    if match_gain:
        enh = enh * (float(noisy @ enh) / (float(enh @ enh) + 1e-12))
    return (1.0 - alpha) * enh + alpha * noisy


def si_sdr(ref: np.ndarray, est: np.ndarray) -> float:
    n = min(len(ref), len(est))
    ref, est = ref[:n] - ref[:n].mean(), est[:n] - est[:n].mean()
    s = (est @ ref) / (ref @ ref + 1e-12) * ref
    return float(10 * np.log10((s @ s + 1e-12) / ((est - s) @ (est - s) + 1e-12)))


def _shifted(x: np.ndarray, taps: int) -> np.ndarray:
    """Columns = x shifted by -taps//2 .. taps//2 - 1 samples (zero fill): allowed distortion filter."""
    n = len(x)
    cols = []
    for s in range(-(taps // 2), taps - taps // 2):
        c = np.zeros(n)
        if s >= 0:
            c[s:] = x[: n - s]
        else:
            c[:s] = x[-s:]
        cols.append(c)
    return np.stack(cols, axis=1)


def decompose(clean: np.ndarray, noise: np.ndarray, est: np.ndarray, taps: int = 32) -> dict:
    """Iwamoto-style decomposition of `est` into target, residual noise and artifact.

    target   = projection of est onto {clean filtered by a short `taps` FIR}
    e_noise  = projection onto {clean, noise} (filtered) minus target
    e_artif  = est - target - e_noise
    Returns dB values: sdr, snr (target / residual noise), sar ((target + noise) / artifact).
    """
    n = min(len(clean), len(noise), len(est))
    c, z, e = clean[:n], noise[:n], est[:n]
    A_c = _shifted(c, taps)
    A = np.concatenate([A_c, _shifted(z, taps)], axis=1)
    target = A_c @ np.linalg.lstsq(A_c, e, rcond=None)[0]
    both = A @ np.linalg.lstsq(A, e, rcond=None)[0]
    e_noise, e_art = both - target, e - both

    def db(a, b):
        return float(10 * np.log10((a @ a + 1e-12) / (b @ b + 1e-12)))

    return {"sdr": db(target, e_noise + e_art), "snr": db(target, e_noise), "sar": db(both, e_art)}
