"""LoRA SFT a small LLM: drive-thru transcript -> JSON order actions.

  pip install "trl>=0.12" peft transformers datasets accelerate
  python scripts/train/train_extractor_sft.py --base Qwen/Qwen2.5-1.5B-Instruct --n 6000

Training data is generated from the menu (dta.datagen) and *passed through the noisy-ASR
simulator + grounding* for half the examples, so the model learns to read imperfect transcripts,
not clean text. Add real failed turns from results/finetune_queue.txt once you have them.

Serve after merge:  vllm serve checkpoints/extractor-merged --served-model-name extractor --port 8000
then dta.extractor.LLMExtractor talks to it (falls back to RuleExtractor on timeout).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

from dta.asr.simulate import corrupt
from dta.nlu.datagen import generate, to_sft_record
from dta.asr.grounding import MenuGrounder
from dta.core.menu import Menu


def build_records(menu, n, seed=0):
    rng, g = random.Random(seed), MenuGrounder(menu)
    recs = []
    for s in generate(menu, n, seed=seed + 100):
        if rng.random() < 0.5:
            s = dict(s, text=g.correct(corrupt(s["text"], rng.choice([20, 10, 5]), rng))[0])
        recs.append(to_sft_record(s, menu))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--menu", default="configs/menu.json")
    ap.add_argument("--n", type=int, default=6000)
    ap.add_argument("--out", default="checkpoints/extractor-lora")
    ap.add_argument("--merge_to", default="checkpoints/extractor-merged")
    args = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    menu = Menu.load(args.menu)
    ds = Dataset.from_list(build_records(menu, args.n)).train_test_split(test_size=0.05, seed=0)
    trainer = SFTTrainer(
        model=args.base, train_dataset=ds["train"], eval_dataset=ds["test"],
        peft_config=LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]),
        args=SFTConfig(output_dir=args.out, num_train_epochs=2, per_device_train_batch_size=8,
                       gradient_accumulation_steps=2, learning_rate=2e-4, lr_scheduler_type="cosine",
                       warmup_ratio=0.03, logging_steps=25, eval_strategy="epoch", save_strategy="epoch",
                       bf16=True, report_to=[], assistant_only_loss=False))
    trainer.train()
    trainer.save_model(args.out)
    merged = trainer.model.merge_and_unload()
    merged.save_pretrained(args.merge_to)
    trainer.processing_class.save_pretrained(args.merge_to)
    print("adapter ->", args.out, "| merged ->", args.merge_to)


if __name__ == "__main__":
    main()
