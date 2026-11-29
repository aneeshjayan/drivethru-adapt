"""On-site audio front-end: what runs on the store's edge box before any model sees audio.

Three problems that are hardware problems, not model problems:
1. Echo: the agent's own TTS plays from the speaker post and leaks back into the mic.
   Without AEC the agent transcribes itself and barge-in detection fires on its own voice.
2. Multiple mics (lane mic + order-point mic, or a 2-4 mic array): beamform toward the car.
3. Endpointing: decide when the customer stopped talking in wind/engine noise.

Production swaps: WebRTC APM / speexdsp for AEC, Silero VAD for endpointing,
DeepFilterNet for neural denoise. These numpy versions document the logic and are testable.
"""
from __future__ import annotations

import numpy as np

SR = 16000


# ---------------- Acoustic echo cancellation (NLMS) ----------------
def nlms_aec(mic: np.ndarray, far_end: np.ndarray, taps: int = 256, mu: float = 0.5, eps: float = 1e-6) -> np.ndarray:
    """Remove the agent's own playback (far_end) from the mic signal with an NLMS adaptive filter."""
    w = np.zeros(taps)
    buf = np.zeros(taps)
    out = np.zeros_like(mic)
    for n in range(len(mic)):
        buf = np.roll(buf, 1)
        buf[0] = far_end[n] if n < len(far_end) else 0.0
        e = mic[n] - w @ buf
        w += mu * e * buf / (buf @ buf + eps)
        out[n] = e
    return out


# ---------------- Multi-mic beamforming ----------------
def gcc_phat_delay(sig: np.ndarray, ref: np.ndarray, max_shift: int) -> int:
    """Estimate integer-sample delay of `sig` relative to `ref` (GCC-PHAT)."""
    n = len(sig) + len(ref)
    S = np.fft.rfft(sig, n) * np.conj(np.fft.rfft(ref, n))
    cc = np.fft.irfft(S / (np.abs(S) + 1e-12), n)
    cc = np.concatenate((cc[-max_shift:], cc[: max_shift + 1]))
    return int(np.argmax(np.abs(cc)) - max_shift)


def delay_and_sum(channels: np.ndarray, max_shift: int = 32) -> np.ndarray:
    """channels: (n_mics, n_samples). Align every mic to mic 0 and average."""
    ref = channels[0]
    aligned = [ref]
    for ch in channels[1:]:
        d = gcc_phat_delay(ch, ref, max_shift)
        aligned.append(np.roll(ch, -d))
    return np.mean(aligned, axis=0)


# ---------------- Endpointing / VAD ----------------
def energy_vad(x: np.ndarray, sr: int = SR, frame_ms: int = 30, k: float = 2.5,
               hangover_ms: int = 600) -> list[tuple[int, int]]:
    """Adaptive-threshold VAD with hangover; returns (start, end) sample spans.

    Noise floor is tracked from the quietest frames so a constant engine idle doesn't count as speech.
    Hangover is long (600ms) because drive-thru customers pause mid-order to read the board.
    """
    f = int(sr * frame_ms / 1000)
    n = len(x) // f
    e = np.array([np.sqrt(np.mean(x[i * f:(i + 1) * f] ** 2)) for i in range(n)])
    floor = np.percentile(e, 20) + 1e-9
    active = e > k * floor
    hang = int(hangover_ms / frame_ms)
    spans, start, quiet = [], None, 0
    for i, a in enumerate(active):
        if a:
            start = i if start is None else start
            quiet = 0
        elif start is not None:
            quiet += 1
            if quiet > hang:
                spans.append((start * f, (i - quiet + 1) * f)); start, quiet = None, 0
    if start is not None:
        spans.append((start * f, n * f))
    return spans


def load_silero_vad():
    """Production VAD (pip install silero-vad). Returns (model, get_speech_timestamps)."""
    from silero_vad import get_speech_timestamps, load_silero_vad as _load  # type: ignore
    return _load(), get_speech_timestamps
