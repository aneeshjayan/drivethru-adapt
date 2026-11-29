"""Self-service model adaptation: one command from a customer's menu to a gated, registered adapter.

  python scripts/pipeline/adapt.py --menu configs/menu.json --store SG-0001 [--skip_train]

Steps
  1. menu.json -> synthetic orders (text) -> TTS + drive-thru acoustics (audio)       [scripts/data/synth_audio.py]
  2. LoRA fine-tune ASR on that audio                                                  [train_asr_lora.py]
  3. LoRA SFT the extractor on clean + noisy-grounded transcripts                      [train_extractor_sft.py]
  4. Evaluate baseline vs candidate on held-out voices x SNR buckets                   [run_asr_eval.py]
  5. Promotion gate (no slice regressions) -> append-only registry; rollback = prior entry
The same loop runs again when results/finetune_queue.txt fills up with real failed turns.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from dta.adapt.gate import gate, register


def run(cmd: list[str]):
    print("\n$", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--menu", default="configs/menu.json")
    ap.add_argument("--store", default="SG-0001")
    ap.add_argument("--base_asr", default="openai/whisper-small")
    ap.add_argument("--n_audio", type=int, default=2000)
    ap.add_argument("--skip_train", action="store_true", help="reuse existing data/checkpoints")
    args = ap.parse_args()
    py = sys.executable
    adapter = f"checkpoints/{args.store}/whisper-lora"

    if not args.skip_train:
        run([py, "scripts/data/synth_audio.py", "--menu", args.menu, "--n", str(args.n_audio)])
        run([py, "scripts/train/train_asr_lora.py", "--base", args.base_asr, "--out", adapter])
        run([py, "scripts/train/train_extractor_sft.py", "--menu", args.menu])
    run([py, "scripts/eval/run_asr_eval.py", "--model", args.base_asr, "--keyterms", "--tag", "baseline"])
    run([py, "scripts/eval/run_asr_eval.py", "--model", args.base_asr, "--adapter", adapter, "--keyterms", "--tag", "candidate"])

    cur = json.loads((ROOT / "results/asr_eval_baseline.json").read_text())
    cand = json.loads((ROOT / "results/asr_eval_candidate.json").read_text())
    d = gate(cur, cand)
    entry = register(ROOT / "results/registry.json", args.store, adapter, d, cand)
    print("\nPROMOTED" if d.promote else "\nREJECTED", "->", entry["reasons"])


if __name__ == "__main__":
    main()
