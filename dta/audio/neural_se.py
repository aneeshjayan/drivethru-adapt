"""Pretrained single-channel neural front-ends behind one signature: f(x16k: np.ndarray) -> np.ndarray (16 kHz).

All imports are lazy (torch is not needed to import this module).

| name         | model                                   | domain   | trained on                 | causal |
|--------------|-----------------------------------------|----------|----------------------------|--------|
| deepfilternet| DeepFilterNet3 (ERB gains + deep filter) | STFT     | DNS-style mix, 48 kHz      | yes (~40 ms lookahead) |
| convtasnet   | Asteroid ConvTasNet Libri1Mix enhsingle | waveform | LibriSpeech + WHAM! noise  | no     |
| bsrnn        | ESPnet BSRNN medium (band-split RNN)    | STFT     | VoiceBank-DEMAND           | yes    |

BSRNN status: NOT USABLE as of Nov 2026. The checkpoint (wyz/vctk_bsrnn_medium_causal, ESPnet 202304 from the
se-scaling fork) only loads after patching `causal`/`norm_type` into its config, and then outputs a signal
uncorrelated with speech (SI-SDR < -27 dB for cfLN/cLN at 16 and 48 kHz). Current ESPnet's BSRNN layer differs from
the one it was trained with. Excluded from results rather than reported as 'BSRNN performs badly'.

None of these was trained with an ASR loss; the harness measures how they affect ASR, rather than assuming.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

SR = 16000


def _device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_deepfilternet(model: str | None = None, atten_lim_db: float | None = None, post_filter: bool = False):
    """model: None (= DeepFilterNet3) or a name/dir accepted by df.init_df ("DeepFilterNet2", ...).
    atten_lim_db caps how much the model may suppress (e.g. 12 dB): a built-in way to limit artifacts."""
    import torch
    from df.enhance import enhance, init_df
    net, state, _ = init_df(model_base_dir=model, post_filter=post_filter, log_level="ERROR", log_file=None)
    sr = state.sr()

    def run(x: np.ndarray) -> np.ndarray:
        up = resample_poly(x, sr // 1000, SR // 1000).astype(np.float32)
        with torch.no_grad():
            y = enhance(net, state, torch.from_numpy(up)[None], atten_lim_db=atten_lim_db).squeeze(0).cpu().numpy()
        return resample_poly(y, SR // 1000, sr // 1000)[: len(x)]

    return run


def load_convtasnet(repo: str = "JorisCos/ConvTasNet_Libri1Mix_enhsingle_16k"):
    import torch
    from asteroid.models import ConvTasNet
    from huggingface_hub import hf_hub_download
    model = ConvTasNet.from_pretrained(hf_hub_download(repo, "pytorch_model.bin")).to(_device()).eval()

    def run(x: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            y = model(torch.from_numpy(x.astype(np.float32))[None].to(_device()))
        return y[0, 0].cpu().numpy()[: len(x)]

    return run


def load_bsrnn(repo: str = "wyz/vctk_bsrnn_medium_causal", norm_type: str = "cfLN"):
    """The checkpoint was saved by a 2023 ESPnet whose config omits `causal`; current ESPnet defaults to
    non-causal (bidirectional time-LSTM), which doesn't match the weights. Patch causal + norm into a copy."""
    import tempfile
    from pathlib import Path

    import yaml
    from espnet2.bin.enh_inference import SeparateSpeech
    from huggingface_hub import snapshot_download
    d = Path(snapshot_download(repo, allow_patterns=["*.yaml", "*.pth"]))
    cfg = next(d.rglob("config.yaml"))
    conf = yaml.safe_load(cfg.read_text())
    conf["separator_conf"].update(causal="_causal" in repo, norm_type=norm_type)
    patched = Path(tempfile.gettempdir(), f"bsrnn_{norm_type}_config.yaml")
    patched.write_text(yaml.safe_dump(conf))
    model = SeparateSpeech(train_config=str(patched), model_file=str(next(cfg.parent.glob("*.pth"))),
                           normalize_output_wav=False, device=_device())

    def run(x: np.ndarray) -> np.ndarray:
        return np.asarray(model(x[None, :].astype(np.float32), fs=SR)[0][0])[: len(x)]

    return run


LOADERS = {"deepfilternet": load_deepfilternet, "convtasnet": load_convtasnet, "bsrnn": load_bsrnn}
