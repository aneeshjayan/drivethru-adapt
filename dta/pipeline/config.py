"""Pipeline configuration: defaults + YAML file + dotted overrides (`frontend.denoise.oa_alpha=0.4`).

Every layer is {type: <name>, ...params}. `type: none` disables a layer. Unknown keys raise, so a typo in a
config can't silently fall back to a default.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "sample_rate": 16000,
    "menu": "configs/menu.json",
    "frontend": {
        # acoustic echo cancellation, applied to every mic channel; needs the far-end (TTS) signal
        "aec": {"type": "none",                     # none | nlms | pbfdaf
                "taps": 1024, "mu": 0.2,             # nlms: filter length, step size
                "block": 256, "partitions": 4,       # pbfdaf: block size, partitions (filter = block*partitions)
                "far_floor": 0.003,                  # pbfdaf: adapt only when far-end block RMS exceeds this
                "res": False,                        # residual echo suppressor after the linear filter
                "res_over": 2.0, "res_floor_db": -18.0},
        # multichannel -> one channel; with a single mic this layer passes the reference mic through
        "spatial": {"type": "none",                 # none | das | gev | mvdr
                    "mask": "dfn",                   # dfn | energy_vad | oracle_vad (oracle: evaluation only)
                    "ref_mic": 0, "n_fft": 512, "hop": 128, "max_shift": 8},
        # single-channel neural enhancement + Observation Adding y = (1-a)*enh + a*input
        "denoise": {"type": "none",                 # none | deepfilternet | convtasnet | bsrnn
                    "oa_alpha": 0.0,
                    "atten_lim_db": None,            # deepfilternet: cap on suppression in dB (None = no cap)
                    "post_filter": False},           # deepfilternet: extra post-filter
    },
    "asr": {"type": "parakeet",                     # parakeet | whisper
            "model": "nemo-parakeet-tdt-0.6b-v2",    # parakeet: onnx-asr model id; whisper: HF id
            "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "quantization": None,                    # parakeet: None | int8
            "batch_size": 8,
            "keyterms": False,                       # whisper: bias decoding with menu names (prompt)
            "adapter": None,                         # whisper: LoRA adapter path
            "max_new_tokens": 160},
    "agent": {"grounding": True,                    # snap misheard words to menu terms before extraction
              "extractor": "rule",                   # rule | llm (vLLM server, falls back to rule on error)
              "llm_url": "http://localhost:8000/v1/chat/completions", "llm_model": "extractor",
              "max_failures": 2},                     # hand off to a human after this many failed turns
}

# models each layer type needs; `spatial` with mask=dfn also needs deepfilternet
VALID = {
    "frontend.aec.type": {"none", "nlms", "pbfdaf"},
    "frontend.spatial.type": {"none", "das", "gev", "mvdr"},
    "frontend.spatial.mask": {"dfn", "energy_vad", "oracle_vad"},
    "frontend.denoise.type": {"none", "deepfilternet", "convtasnet", "bsrnn"},
    "asr.type": {"parakeet", "whisper"},
    "agent.extractor": {"rule", "llm"},
}


def deep_merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        where = f"{path}{k}"
        if k not in out:
            raise KeyError(f"unknown config key '{where}' (valid: {sorted(out)})")
        out[k] = deep_merge(out[k], v, where + ".") if isinstance(out[k], dict) and isinstance(v, dict) else v
    return out


def parse_overrides(items: list[str] | None) -> dict:
    """['frontend.denoise.type=deepfilternet', 'asr.batch_size=4'] -> nested dict (values parsed as YAML)."""
    out: dict = {}
    for item in items or []:
        key, _, val = item.partition("=")
        if not _:
            raise ValueError(f"override must be key=value, got '{item}'")
        d = out
        *parents, leaf = key.strip().split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[leaf] = yaml.safe_load(val)
    return out


def validate(cfg: dict) -> dict:
    for dotted, allowed in VALID.items():
        v: Any = cfg
        for p in dotted.split("."):
            v = v[p]
        if v not in allowed:
            raise ValueError(f"{dotted}={v!r}; allowed: {sorted(allowed)}")
    a = cfg["frontend"]["denoise"]["oa_alpha"]
    if not 0.0 <= float(a) <= 1.0:
        raise ValueError(f"frontend.denoise.oa_alpha must be in [0, 1], got {a}")
    return cfg


def load_config(path: str | Path | None = None, overrides: list[str] | dict | None = None) -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text()) or {})
    if overrides:
        cfg = deep_merge(cfg, overrides if isinstance(overrides, dict) else parse_overrides(overrides))
    return validate(cfg)
