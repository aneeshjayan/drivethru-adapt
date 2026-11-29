"""Realtime layer, CPU only: turn detector, TTS text front-end, streaming AEC and beamformer."""
import numpy as np

from dta.audio import aec, enhance
from dta.pipeline.config import load_config
from dta.realtime.streaming_frontend import StreamingFrontEnd
from dta.realtime.tts import clauses, money_words, normalize_for_tts
from dta.realtime.agent import echo_correlation, is_self_echo
from dta.realtime.turn import TurnConfig, TurnDetector, semantic_slowdown


def run(det, probs, text=None):
    events = []
    for i, p in enumerate(probs):
        if text is not None and i == 10:
            det.set_text(text)
        events += [(i, e) for e in det.update(p)]
    return events


def first(events, name):
    return next((i for i, e in events if e == name), None)


def test_own_voice_is_not_a_customer_turn():
    said = ["Welcome to Sunset Grill! What can I get for you today?", "Okay.",
            "Let me get a team member to help you with that, one moment."]
    assert is_self_echo("Welcome.", said)
    assert is_self_echo("Okay.", said)
    assert is_self_echo("Let me get a team member to help you with that. One moment.", said)
    assert not is_self_echo("two small waffle fries", said)
    sr = 16000
    t = np.arange(sr) / sr
    far = (0.4 * np.sin(2 * np.pi * 180 * t) + 0.25 * np.sin(2 * np.pi * 420 * t))
    lag = int(0.08 * sr)
    mic = np.concatenate([np.zeros(lag), 0.3 * far])[:sr]
    assert echo_correlation(mic, far) >= 0.55
    other = 0.3 * np.sin(2 * np.pi * 700 * t)
    assert echo_correlation(other, far) < 0.55


def test_semantic_cues():
    assert semantic_slowdown("two small fries and uh") > 1
    assert semantic_slowdown("that's it thanks") < 1
    assert semantic_slowdown("a crispy tenders") == 1.0


def test_turn_events_and_timing():
    speech, sil = [0.95] * 20, [0.02] * 60                  # 640 ms speech, then ~1.9 s silence (32 ms frames)
    ev = run(TurnDetector(TurnConfig(base_ms=800)), speech + sil)
    assert [e for _, e in ev][:1] == ["speech_start"]
    assert first(ev, "phrase_end") < first(ev, "eager_eot") < first(ev, "eot")
    eot_ms = (first(ev, "eot") - 20) * 32
    assert 700 <= eot_ms <= 900                              # ~base_ms of silence


def test_continuation_cue_waits_through_menu_board_pause():
    # "...and uh" then a 1.6 s pause, then more speech: must NOT commit in the pause
    det = TurnDetector()
    ev = run(det, [0.95] * 20 + [0.02] * 50 + [0.95] * 10 + [0.02] * 5, text="two small fries and uh")
    assert first(ev, "eot") is None and first(ev, "resume") is not None
    # same pause without the cue and with a fixed timeout DOES commit (the failure the cue prevents)
    base = TurnDetector(TurnConfig(base_ms=700, semantic=False))
    ev2 = run(base, [0.95] * 20 + [0.02] * 50 + [0.95] * 10, text="two small fries and uh")
    assert first(ev2, "eot") is not None


def test_completion_cue_commits_sooner():
    def eot_frame(text):
        return first(run(TurnDetector(), [0.95] * 20 + [0.02] * 80, text=text), "eot")
    assert eot_frame("that's it thanks") < eot_frame("a crispy tenders")


def test_short_noise_burst_is_not_a_turn():
    ev = run(TurnDetector(), [0.02] * 10 + [0.95] * 2 + [0.02] * 40)   # 64 ms click
    assert ev == []


def test_tts_text_front_end():
    assert money_words(13, 47) == "thirteen forty-seven"
    assert money_words(5, 0) == "five dollars"
    assert money_words(7, 5) == "seven oh five"
    t = normalize_for_tts("I have 2 small Waffle Fries (no salt); 1 4 piece Crispy Tenders. Your total is $12.97.")
    assert "$" not in t and "(" not in t and not any(ch.isdigit() for ch in t)
    assert "twelve ninety-seven" in t and "four piece" in t
    cl = clauses("I have two small Waffle Fries, no salt. Anything else?")
    assert cl[0].endswith(",") and cl[-1] == "Anything else?"


def test_streaming_pbfdaf_matches_offline():
    rng = np.random.default_rng(0)
    far = rng.standard_normal(16000 * 2) * 0.1
    mic = np.convolve(far, rng.standard_normal(200) * np.exp(-np.arange(200) / 40))[: len(far)]
    e_off, _ = aec.pbfdaf_aec(mic, far, mu=0.5)
    f = aec.PBFDAF(mu=0.5)
    e_on = np.concatenate([f.process(mic[i:i + 2560], far[i:i + 2560])[0] for i in range(0, len(mic), 2560)])
    assert np.allclose(e_on[: len(e_off)], e_off[: len(e_on)], atol=1e-9)


def test_streaming_mvdr_improves_snr_on_directional_noise():
    rng = np.random.default_rng(1)
    n, M = 16000 * 4, 4
    t = np.arange(n) / 16000
    s = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 12)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) ** 2
    s *= (t > 1.0)
    noise = rng.standard_normal(n)

    def arr(x, deg):
        tau = 0.05 * np.sin(np.deg2rad(deg)) / 343 * 16000
        f = np.fft.rfftfreq(n)
        return np.stack([np.fft.irfft(np.fft.rfft(x) * np.exp(-2j * np.pi * f * m * tau), n) for m in range(M)])

    S, N = arr(s, 10), arr(noise, -60) * 0.5               # speech at +10 deg, directional noise at -60 deg
    fcfg = load_config(None, {"frontend": {"spatial": {"type": "mvdr", "mask": "energy_vad"}}})["frontend"]
    fe = StreamingFrontEnd(fcfg, M)
    y = np.concatenate([fe.process((S + N)[:, i:i + 2560])[0] for i in range(0, n - 2559, 2560)])
    ref = S[0][: len(y)]
    assert enhance.si_sdr(ref[32000:], y[32000:]) > enhance.si_sdr(ref[32000:], (S + N)[0][32000:len(y)]) + 3
