"""Stage 2 ASR training: GRPO on top of the SFT LoRA, with an entity-weighted reward.

  python scripts/train/grpo_asr.py \
      --base openai/whisper-small --sft_adapter checkpoints/whisper-drivethru-lora \
      --manifest data/audio/manifest_train.jsonl --steps 400

Order of operations matters: SFT first (teaches the acoustics and vocabulary), then GRPO
(optimises the decision that matters, with the menu words right). GRPO on a base model that
can't produce a correct sample in K tries gets zero-variance groups and learns nothing; watch
`frac_zero_adv_groups` in the logs. If it stays near 1.0, raise K or temperature, or do more SFT.

Curriculum: sample low-SNR clips more often as training goes on (--hard_frac), since that's
where the reward has room to move.
"""
from __future__ import annotations

import argparse
import json
import random

from dta.core.menu import Menu
from dta.rl.grpo_asr import GRPOConfig, grpo_step
from dta.rl.rewards import asr_reward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--sft_adapter", default="checkpoints/whisper-drivethru-lora")
    ap.add_argument("--manifest", default="data/audio/manifest_train.jsonl")
    ap.add_argument("--menu", default="configs/menu.json")
    ap.add_argument("--out", default="checkpoints/whisper-drivethru-grpo")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--kl_beta", type=float, default=0.04)
    ap.add_argument("--hard_frac", type=float, default=0.6, help="final fraction of clips drawn from <=5 dB")
    args = ap.parse_args()

    import soundfile as sf
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    menu = Menu.load(args.menu)
    proc = WhisperProcessor.from_pretrained(args.sft_adapter or args.base)
    model = WhisperForConditionalGeneration.from_pretrained(args.base, torch_dtype=torch.float32)
    if args.sft_adapter:
        model = PeftModel.from_pretrained(model, args.sft_adapter).merge_and_unload()   # SFT -> reference
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0,
                                             target_modules=["q_proj", "v_proj", "out_proj", "fc1", "fc2"])).to(dev)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    cfg = GRPOConfig(k=args.k, kl_beta=args.kl_beta)

    tok = proc.tokenizer
    special = set(tok.all_special_ids)
    eos = tok.eos_token_id
    decode = lambda seqs: tok.batch_decode(seqs, skip_special_tokens=True)
    reward = lambda ref, hyp: asr_reward(ref, hyp, menu)
    gen_kwargs = {"language": "en", "task": "transcribe"}

    rows = [json.loads(l) for l in open(args.manifest)]
    hard = [r for r in rows if r["snr_db"] <= 5] or rows
    rng = random.Random(0)
    log = open(f"{args.out}.log.jsonl", "w")
    for step in range(1, args.steps + 1):
        frac = args.hard_frac * step / args.steps
        batch = [rng.choice(hard if rng.random() < frac else rows) for _ in range(args.batch)]
        audio = [sf.read(r["audio"])[0] for r in batch]
        feats = proc.feature_extractor(audio, sampling_rate=16000, return_tensors="pt").input_features.to(dev)
        stats = grpo_step(model, opt, feats, [r["text"] for r in batch], decode, reward, special, eos, cfg, gen_kwargs)
        stats["step"] = step
        log.write(json.dumps(stats) + "\n"); log.flush()
        if step % 10 == 0:
            print(stats)
        if step % 100 == 0 or step == args.steps:
            model.save_pretrained(args.out); proc.save_pretrained(args.out)
    print("saved ->", args.out)


if __name__ == "__main__":
    main()
