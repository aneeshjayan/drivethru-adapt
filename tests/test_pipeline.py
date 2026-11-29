"""Config-driven pipeline + inference layer, CPU only (fake ASR, no neural front-end models)."""
import numpy as np
import pytest

from dta.audio import aec
from dta.core.menu import Menu
from dta.nlu.datagen import generate
from dta.pipeline.config import DEFAULTS, load_config, parse_overrides
from dta.pipeline.inference import DriveThruPipeline
from dta.pipeline.stages import FrontEnd


class FakeASR:
    def __init__(self, texts):
        self.texts = list(texts)

    def transcribe(self, audios, sr=16000):
        return [self.texts.pop(0) for _ in audios]


def _speechlike(n, rng, sr=16000):
    t = np.arange(n) / sr
    f0 = 130 + 15 * np.sin(2 * np.pi * 0.7 * t)
    v = sum(np.sin(2 * np.pi * np.cumsum(k * f0) / sr) / k for k in range(1, 15))
    return v * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2


def test_config_overrides_and_validation(tmp_path):
    cfg = load_config("configs/pipeline.yaml", ["frontend.denoise.oa_alpha=0.25", "asr.batch_size=2"])
    assert cfg["frontend"]["denoise"]["oa_alpha"] == 0.25 and cfg["asr"]["batch_size"] == 2
    assert cfg["frontend"]["aec"]["taps"] == DEFAULTS["frontend"]["aec"]["taps"]     # untouched keys keep defaults
    assert parse_overrides(["a.b=[1, 2]"]) == {"a": {"b": [1, 2]}}
    with pytest.raises(KeyError):                                      # typo in a key is an error, not ignored
        load_config(None, ["frontend.denoise.oa_alhpa=0.2"])
    with pytest.raises(ValueError):
        load_config(None, ["frontend.spatial.type=superbeam"])
    with pytest.raises(ValueError):
        load_config(None, ["frontend.denoise.oa_alpha=1.5"])


def test_frontend_all_off_is_identity_on_ref_mic():
    x = np.random.default_rng(0).standard_normal((4, 8000))
    y, t = FrontEnd(load_config()["frontend"])(x)
    assert np.allclose(y, x[0]) and set(t) == {"aec_ms", "spatial_ms", "denoise_ms"}


def test_frontend_layers_run_from_config():
    rng = np.random.default_rng(1)
    n = 16000 * 2
    s = _speechlike(n, rng)
    X = np.stack([np.roll(s, m) for m in range(4)]) + 0.3 * rng.standard_normal((4, n))
    for spatial in ({"type": "das"}, {"type": "mvdr", "mask": "energy_vad"}, {"type": "gev", "mask": "energy_vad"}):
        y, _ = FrontEnd(load_config(None, {"frontend": {"spatial": spatial}})["frontend"])(X)
        assert y.shape == (n,) and np.isfinite(y).all()
    with pytest.raises(ValueError):                                    # oracle mask is eval-only
        FrontEnd(load_config(None, {"frontend": {"spatial": {"type": "mvdr", "mask": "oracle_vad"}}})["frontend"])(X)


def test_frontend_aec_from_config_removes_echo():
    rng = np.random.default_rng(2)
    far = rng.standard_normal(16000 * 3) * 0.1
    h = rng.standard_normal(300) * np.exp(-np.arange(300) / 60)
    mic = np.convolve(far, h)[: len(far)]
    fe = FrontEnd(load_config(None, {"frontend": {"aec": {"type": "pbfdaf", "mu": 0.5}}})["frontend"])
    y, _ = fe(mic, far=far)
    assert aec.erle_db(mic, y, slice(32000, None)) > 20
    y_noref, _ = fe(mic)                                               # no far-end -> AEC skipped, not crashed
    assert np.allclose(y_noref, mic)


def test_inference_layer_end_to_end_with_fake_asr():
    menu = Menu.load("configs/menu.json")
    s = generate(menu, 1, seed=11)[0]
    cfg = load_config("configs/pipeline.yaml")
    pipe = DriveThruPipeline(cfg, asr=FakeASR([s["text"], s["text"]]))
    x = np.random.default_rng(3).standard_normal(16000) * 0.01
    r = pipe.run(x)
    assert r.order == s["gold_order"]
    assert r.order_detail["total"] > 0 and r.reply
    assert {"aec_ms", "spatial_ms", "denoise_ms", "asr_ms", "agent_ms"} <= set(r.timings_ms)
    r44 = pipe.run(np.random.default_rng(4).standard_normal(44100) * 0.01, sr=44100)     # resampled to 16 kHz
    assert abs(r44.audio_sec - 1.0) < 1e-3


def test_session_keeps_order_across_turns():
    menu = Menu.load("configs/menu.json")
    name = next(iter(menu.items.values())).name.lower()
    # regression: corrections/cancellations in a LATER turn used to be read as new items (qty became 3)
    pipe = DriveThruPipeline(load_config(), asr=FakeASR([f"can i get a {name}", f"actually make that two {name}",
                                                         f"scratch the {name}"]))
    sess = pipe.session()
    sess.turn(np.zeros(16000))
    r2 = sess.turn(np.zeros(16000))
    assert r2.order and r2.order[0]["qty"] == 2
    assert sess.turn(np.zeros(16000)).order == []


def test_size_written_as_words_is_a_size_not_a_quantity():
    # regression from a real Parakeet transcript: "a four-piece Krispy Tinders" -> 4 tenders, no size
    from dta.nlu.extractor import RuleExtractor
    menu = Menu.load("configs/menu.json")
    acts = RuleExtractor(menu).extract("a four-piece crispy tenders with spicy")
    assert len(acts) == 1 and acts[0].qty == 1 and acts[0].size == "4 piece"
