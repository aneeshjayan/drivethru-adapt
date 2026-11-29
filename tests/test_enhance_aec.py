import numpy as np

from dta.audio import aec, enhance
from dta.audio.frontend import nlms_aec


def _speechlike(n, rng, sr=16000):
    t = np.arange(n) / sr
    f0 = 130 + 15 * np.sin(2 * np.pi * 0.7 * t)
    v = sum(np.sin(2 * np.pi * np.cumsum(k * f0) / sr) / k for k in range(1, 15))
    return v * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2 + 0.01 * rng.standard_normal(n)


def test_oa_endpoints():
    rng = np.random.default_rng(0)
    clean = _speechlike(16000, rng)
    noisy = clean + 0.3 * rng.standard_normal(16000)
    assert np.allclose(enhance.observation_adding(clean, noisy, 1.0), noisy)
    # alpha=0 returns the enhanced signal, re-scaled to the noisy level, even if the model halved it and delayed it
    enh = 0.5 * np.roll(clean, 40)
    y = enhance.observation_adding(enh, noisy, 0.0, align=True)
    assert enhance.si_sdr(clean, y) > 30


def test_decompose_separates_noise_from_artifact():
    rng = np.random.default_rng(1)
    clean = _speechlike(32000, rng)
    noise = rng.standard_normal(32000) * 0.5
    noise *= np.sqrt(np.mean(clean ** 2) / np.mean(noise ** 2))
    d = enhance.decompose(clean, noise, clean + 0.1 * noise)          # residual noise only
    assert abs(d["snr"] - 20) < 1 and d["sar"] > 40
    art = clean * (1 + 0.3 * np.sign(np.sin(np.arange(32000) * 0.05)))  # multiplicative distortion
    d2 = enhance.decompose(clean, noise, art)
    assert d2["sar"] < 20 and d2["snr"] > 40


def _echo_case(far, rng):
    h = rng.standard_normal(600) * np.exp(-np.arange(600) / 120)   # 37 ms echo path
    return np.convolve(far, h)[: len(far)] + 1e-3 * rng.standard_normal(len(far))


def test_pbfdaf_identifies_echo_path_on_white_far_end():
    rng = np.random.default_rng(0)
    far = rng.standard_normal(16000 * 3)
    mic = _echo_case(far, rng)
    e, y = aec.pbfdaf_aec(mic, far, mu=0.5)                          # default mu=0.2 is tuned for noisy scenes
    assert aec.erle_db(mic, e, slice(32000, None)) > 40              # floor set by the 1e-3 mic noise
    assert np.isfinite(y).all()


def test_pbfdaf_and_nlms_converge_on_speechlike_far_end():
    # Regression for a divergence bug (power estimate started at ~0). Records the measured gap:
    # per-sample NLMS converges further than block FDAF on harmonic input in 3 s.
    rng = np.random.default_rng(2)
    far = _speechlike(16000 * 3, rng)
    mic = _echo_case(far, rng)
    late = slice(32000, None)
    erle_fd = aec.erle_db(mic, aec.pbfdaf_aec(mic, far)[0], late)
    erle_nlms = aec.erle_db(mic, nlms_aec(mic, far, taps=1024, mu=0.5), late)
    assert erle_fd > 15 and erle_nlms > 15


def test_residual_suppressor_keeps_near_end():
    rng = np.random.default_rng(3)
    near = _speechlike(16000, rng)
    out = aec.residual_echo_suppress(near, np.zeros_like(near))      # no echo estimate -> unity gain
    assert enhance.si_sdr(near, out) > 30


def test_car_horn_is_a_transient():
    from dta.audio.augment import car_horn
    x = car_horn(16000 * 6, rng=np.random.default_rng(0))
    active = np.abs(x) > 1e-3 * np.abs(x).max()
    assert 0.03 < active.mean() < 0.5                      # honks, not a continuous tone
    spec = np.abs(np.fft.rfft(x))
    peak_hz = np.argmax(spec) * 16000 / len(x)
    assert 300 < peak_hz < 1500
