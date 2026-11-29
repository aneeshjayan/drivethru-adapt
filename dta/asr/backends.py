"""ASR backends behind one interface.

    asr.transcribe([audio16k, ...]) -> [text, ...]     batched (used by the pipeline and the harness)
    asr(audio, sr) -> text                             single utterance (kept for run_asr_eval.py)

ParakeetASR : NVIDIA Parakeet-TDT-0.6B-v2 (FastConformer encoder + Token-and-Duration Transducer, CC-BY-4.0)
              through ONNX Runtime (`onnx-asr`), so it runs on Windows without NeMo. Transducer decoding is
              monotonic: it can't hallucinate whole sentences in silence/noise the way attention decoders can.
WhisperASR  : HF transformers, optional LoRA adapter and menu prompt (decode-time biasing).
NemoASR     : NeMo models (Parakeet, Canary) when NeMo is installed (Linux).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

SR = 16000


def _to16k(audio, sr):
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    return audio if sr == SR else resample_poly(audio, SR, sr).astype(np.float32)


def _level(a):
    """RMS-normalise so a front-end that only changes loudness doesn't change the transcript."""
    return (a / (np.sqrt(np.mean(a ** 2)) + 1e-9) * 0.05).astype(np.float32)


class ParakeetASR:
    def __init__(self, model="nemo-parakeet-tdt-0.6b-v2", providers=("CUDAExecutionProvider", "CPUExecutionProvider"),
                 quantization=None, batch_size=8, **_):
        try:
            import torch  # noqa: F401  (loads the CUDA 12 / cuDNN DLLs onnxruntime-gpu reuses on Windows)
        except ImportError:
            pass
        import onnx_asr
        import onnxruntime as ort
        ort.set_default_logger_severity(3)                 # hide the harmless "Memcpy nodes added" warning
        self.m = onnx_asr.load_model(model, providers=list(providers), quantization=quantization)
        self.batch_size = batch_size

    def transcribe(self, audios, sr=SR):
        out = []
        for i in range(0, len(audios), self.batch_size):
            batch = [_level(_to16k(a, sr)) for a in audios[i:i + self.batch_size]]
            out += [t.strip() for t in self.m.recognize(batch, sample_rate=SR)]
        return out

    def __call__(self, audio, sr=SR):
        return self.transcribe([audio], sr)[0]


class WhisperASR:
    def __init__(self, model="openai/whisper-small", adapter=None, prompt=None, batch_size=12, max_new_tokens=160, **_):
        import torch
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        self.torch = torch
        self.dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.dtype = torch.float16 if self.dev == "cuda" else torch.float32
        self.proc = WhisperProcessor.from_pretrained(adapter or model)
        m = WhisperForConditionalGeneration.from_pretrained(model, dtype=self.dtype)
        if adapter:
            from peft import PeftModel
            m = PeftModel.from_pretrained(m, adapter).merge_and_unload()
        self.m = m.to(self.dev).eval()
        self.prompt_ids = self.proc.get_prompt_ids(prompt, return_tensors="pt").to(self.dev) if prompt else None
        self.batch_size, self.max_new_tokens = batch_size, max_new_tokens

    def transcribe(self, audios, sr=SR):
        out = []
        for i in range(0, len(audios), self.batch_size):
            batch = [_level(_to16k(a, sr)) for a in audios[i:i + self.batch_size]]
            f = self.proc(batch, sampling_rate=SR, return_tensors="pt").input_features.to(self.dev, self.dtype)
            with self.torch.no_grad():
                ids = self.m.generate(f, language="en", task="transcribe", prompt_ids=self.prompt_ids,
                                      max_new_tokens=self.max_new_tokens)
            texts = self.proc.batch_decode(ids, skip_special_tokens=True)
            if self.prompt_ids is not None:                    # HF returns the prompt as a prefix: strip it
                p = self.proc.decode(self.prompt_ids, skip_special_tokens=True).strip()
                texts = [t.strip()[len(p):] if t.strip().startswith(p) else t for t in texts]
            out += [t.strip() for t in texts]
        return out

    def __call__(self, audio, sr):
        return self.transcribe([audio], sr)[0]


class NemoASR:
    def __init__(self, model, **_):
        import nemo.collections.asr as nemo_asr
        self.m = nemo_asr.models.ASRModel.from_pretrained(model).eval()

    def transcribe(self, audios, sr=SR):
        out = self.m.transcribe([_to16k(a, sr) for a in audios])
        hyps = out[0] if isinstance(out, tuple) else out
        return [getattr(h, "text", h) for h in hyps]

    def __call__(self, path_or_audio, sr=None):
        out = self.m.transcribe([path_or_audio])
        h = out[0][0] if isinstance(out, tuple) else out[0]
        return getattr(h, "text", h)
