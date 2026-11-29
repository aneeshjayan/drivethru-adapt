"""LoRA fine-tune Whisper on drive-thru audio (noise + menu vocabulary adaptation).

  pip install "transformers>=4.44" peft datasets soundfile accelerate jiwer
  python scripts/train/train_asr_lora.py --base openai/whisper-small --manifest data/audio/manifest_train.jsonl

Why LoRA: per-customer adapters are a few MB, train in under an hour on one A10/L4, and can be
hot-swapped per store on the same base model. That's what makes fine-tuning *self-service*.

Production alternative (better streaming latency): NVIDIA Parakeet-TDT-0.6B via NeMo
(`speech_to_text_finetune.py` with the same manifest format: audio_filepath/text/duration).
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass

import numpy as np


def load_manifest(path):
    return [json.loads(l) for l in open(path)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--manifest", default="data/audio/manifest_train.jsonl")
    ap.add_argument("--out", default="checkpoints/whisper-drivethru-lora")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=32)
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments, WhisperForConditionalGeneration,
                              WhisperProcessor)

    proc = WhisperProcessor.from_pretrained(args.base, language="en", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.config.forced_decoder_ids = None
    model.generation_config.language, model.generation_config.task = "en", "transcribe"
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
                                             target_modules=["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]))
    model.print_trainable_parameters()

    rows = load_manifest(args.manifest)

    def prep(ex):
        audio, sr = sf.read(ex["audio"])
        ex["input_features"] = proc.feature_extractor(audio, sampling_rate=sr).input_features[0]
        ex["labels"] = proc.tokenizer(ex["text"]).input_ids
        return ex

    ds = Dataset.from_list([{"audio": r["audio"], "text": r["text"]} for r in rows]).map(prep, remove_columns=["audio", "text"])
    split = ds.train_test_split(test_size=0.05, seed=0)

    @dataclass
    class Collator:
        def __call__(self, feats):
            batch = proc.feature_extractor.pad([{"input_features": f["input_features"]} for f in feats], return_tensors="pt")
            lab = proc.tokenizer.pad([{"input_ids": f["labels"]} for f in feats], return_tensors="pt")
            labels = lab["input_ids"].masked_fill(lab.attention_mask.ne(1), -100)
            if (labels[:, 0] == model.config.decoder_start_token_id).all():
                labels = labels[:, 1:]
            batch["labels"] = labels
            return batch

    targs = Seq2SeqTrainingArguments(
        output_dir=args.out, per_device_train_batch_size=16, gradient_accumulation_steps=1,
        learning_rate=args.lr, warmup_steps=50, num_train_epochs=args.epochs,
        fp16=torch.cuda.is_available(), eval_strategy="epoch", save_strategy="epoch",
        logging_steps=25, report_to=[], remove_unused_columns=False, label_names=["labels"])
    Seq2SeqTrainer(model=model, args=targs, train_dataset=split["train"], eval_dataset=split["test"],
                   data_collator=Collator()).train()
    model.save_pretrained(args.out)
    proc.save_pretrained(args.out)
    print("saved adapter ->", args.out)


if __name__ == "__main__":
    main()
