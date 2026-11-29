"""Statistically optimal multichannel beamformers: GEV (Max-SNR) and MVDR (Souden).

GEV is spatio-spectral decomposition for microphones. For every STFT frequency bin f:

    w_f = argmax_w  (w^H Phi_ss(f) w) / (w^H Phi_nn(f) w)
        = principal generalized eigenvector of  Phi_ss(f) w = lambda * Phi_nn(f) w

  Phi_ss : speech spatial covariance   (M x M, from speech-dominated time-frequency bins)
  Phi_nn : noise spatial covariance    (M x M, from noise-dominated bins)

SSD in EEG solves the same eigenproblem with "signal" = peak band and "noise" = flanking bands.
Here the split comes from a time-frequency MASK instead of a band-pass filter:
  * oracle mask   (simulation, upper bound)
  * VAD mask      (no training: noise covariance from frames where nobody is talking)
  * neural mask   (Heymann et al. 2016: a small network predicts speech/noise per bin)

Two practical fixes on top of the raw eigenvector:
  1. Phase/scale ambiguity: an eigenvector is defined up to a complex scalar per frequency, which
     smears the output. Normalise the phase to a reference mic.
  2. Blind Analytic Normalisation (BAN, Warsitz & Haeb-Umbach 2007): a per-frequency gain that
     makes GEV approximately distortionless, so the ASR doesn't see a coloured spectrum.

Why it beats delay-and-sum at a drive-thru: delay-and-sum only steers *toward* the car. GEV/MVDR
also place spatial nulls on *directional* interferers (idling engine of the next car, the speaker
post itself, traffic), because Phi_nn tells them where the noise is coming from.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import eigh
from scipy.signal import istft, stft

SR = 16000


def to_stft(x: np.ndarray, sr: int = SR, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    """x: (M, N) -> X: (M, F, T) complex."""
    _, _, X = stft(x, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return X


def from_stft(Y: np.ndarray, n: int, sr: int = SR, n_fft: int = 512, hop: int = 128) -> np.ndarray:
    _, y = istft(Y, fs=sr, nperseg=n_fft, noverlap=n_fft - hop, window="hann")
    return y[:n]


def spatial_covariance(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """X: (M, F, T); mask: (F, T) in [0,1] -> Phi: (F, M, M), mask-weighted and normalised."""
    Xf = X.transpose(1, 0, 2)                                  # (F, M, T)
    w = mask[:, None, :]
    phi = np.einsum("fmt,fnt->fmn", Xf * w, Xf.conj())
    return phi / np.maximum(mask.sum(axis=1), 1e-6)[:, None, None]


def gev_weights(phi_ss: np.ndarray, phi_nn: np.ndarray, ref: int = 0, reg: float = 1e-6, ban: bool = True) -> np.ndarray:
    """phi_*: (F, M, M) -> W: (F, M)."""
    F, M, _ = phi_ss.shape
    W = np.zeros((F, M), dtype=complex)
    for f in range(F):
        nn = phi_nn[f] + reg * np.trace(phi_nn[f]).real / M * np.eye(M)
        ss = phi_ss[f] + reg * np.eye(M)
        try:
            _, vecs = eigh(ss, nn)                             # ascending eigenvalues
            w = vecs[:, -1]
        except np.linalg.LinAlgError:
            w = np.eye(M)[ref].astype(complex)
        w = w * np.exp(-1j * np.angle(w[ref]))                 # fix phase ambiguity
        if ban:
            num = np.sqrt(np.real(w.conj() @ nn @ nn @ w) / M)
            den = np.real(w.conj() @ nn @ w)
            w = w * (num / max(den, 1e-12))
        W[f] = w
    return W


def mvdr_weights(phi_ss: np.ndarray, phi_nn: np.ndarray, ref: int = 0, reg: float = 1e-6) -> np.ndarray:
    """Souden MVDR (no steering vector needed): w = (Phi_nn^-1 Phi_ss) u_ref / tr(Phi_nn^-1 Phi_ss)."""
    F, M, _ = phi_ss.shape
    W = np.zeros((F, M), dtype=complex)
    for f in range(F):
        nn = phi_nn[f] + reg * np.trace(phi_nn[f]).real / M * np.eye(M)
        num = np.linalg.solve(nn, phi_ss[f])
        W[f] = num[:, ref] / max(np.trace(num).real, 1e-12)
    return W


def apply_weights(W: np.ndarray, X: np.ndarray) -> np.ndarray:
    """y(f,t) = w_f^H x(f,t).  W: (F, M), X: (M, F, T) -> (F, T)."""
    return np.einsum("fm,mft->ft", W.conj(), X)


def vad_mask(X: np.ndarray, speech_frames: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Training-free masks from a frame-level VAD: (speech_mask, noise_mask), each (F, T)."""
    F, T = X.shape[1], X.shape[2]
    s = np.broadcast_to(speech_frames[None, :T].astype(float), (F, T)).copy()
    return s, 1.0 - s


def beamform(x: np.ndarray, speech_mask: np.ndarray, noise_mask: np.ndarray, method: str = "gev",
             sr: int = SR, n_fft: int = 512, hop: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Full pipeline on time-domain multichannel audio. Returns (enhanced signal, weights)."""
    X = to_stft(x, sr, n_fft, hop)
    phi_xx_s = spatial_covariance(X, speech_mask)
    phi_nn = spatial_covariance(X, noise_mask)
    # speech-dominated bins still contain noise: subtract the noise estimate, keep it PSD
    phi_ss = phi_xx_s - phi_nn
    vals, vecs = np.linalg.eigh(phi_ss)
    phi_ss = np.einsum("fij,fj,fkj->fik", vecs, np.clip(vals, 0, None), vecs.conj())
    W = gev_weights(phi_ss, phi_nn) if method == "gev" else mvdr_weights(phi_ss, phi_nn)
    return from_stft(apply_weights(W, X), x.shape[1], sr, n_fft, hop), W
