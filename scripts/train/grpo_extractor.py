"""Stage 2 extractor training: GRPO with TRL, rewarded by the real order state machine.

  python scripts/train/grpo_extractor.py --model checkpoints/extractor-merged --n 3000

The prompts are *noisy* transcripts (simulated ASR errors + grounding) because that's what the
extractor sees in production. The reward applies the model's JSON actions to dta.core.order.Order
and compares the result to the gold order, so the model is rewarded for the outcome (the right
order), not for matching one particular action sequence. Two different action lists that produce
the same order score the same, which SFT can't express.
"""
from __future__ import annotations

import argparse
import json
import random

from dta.asr.grounding import MenuGrounder
from dta.asr.simulate import corrupt
from dta.core.menu import Menu
from dta.nlu.datagen import generate, to_sft_record
from dta.rl.rewards import json_format_reward, make_trl_extractor_reward


def build(menu: Menu, n: int, seed: int = 0):
    rng, g = random.Random(seed), MenuGrounder(menu)
    rows = []
    for s in generate(menu, n, seed=seed + 500):
        noisy = g.correct(corrupt(s["text"], rng.choice([20, 10, 5, 0]), rng))[0]
        msgs = to_sft_record(dict(s, text=noisy), menu)["messages"][:2]   # system + user only
        rows.append({"prompt": msgs, "gold_order": json.dumps(s["gold_order"])})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="checkpoints/extractor-merged", help="start from the SFT model")
    ap.add_argument("--menu", default="configs/menu.json")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--out", default="checkpoints/extractor-grpo")
    ap.add_argument("--use_vllm", action="store_true", help="fast generation if vllm is installed")
    args = ap.parse_args()

    from datasets import Dataset
    from peft import LoraConfig
    from trl import GRPOConfig, GRPOTrainer

    menu = Menu.load(args.menu)
    ds = Dataset.from_list(build(menu, args.n))
    trainer = GRPOTrainer(
        model=args.model,
        reward_funcs=[make_trl_extractor_reward(menu), json_format_reward],
        train_dataset=ds,
        peft_config=LoraConfig(r=16, lora_alpha=32, task_type="CAUSAL_LM",
                               target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
        args=GRPOConfig(output_dir=args.out, learning_rate=1e-6, per_device_train_batch_size=8,
                        gradient_accumulation_steps=2, num_generations=8, max_completion_length=256,
                        temperature=0.9, beta=0.04, num_train_epochs=1, logging_steps=10, save_steps=200,
                        bf16=True, report_to=[], use_vllm=args.use_vllm))
    trainer.train()
    trainer.save_model(args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
