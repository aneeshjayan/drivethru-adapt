"""Real-ASR evaluation on the drive-thru audio test set, scored end to end.

  python scripts/eval/run_asr_eval.py --asr whisper --model openai/whisper-small
  python scripts/eval/run_asr_eval.py --asr whisper --model openai/whisper-small --adapter checkpoints/whisper-drivethru-lora
  python scripts/eval/run_asr_eval.py --asr whisper --model openai/whisper-small --keyterms     # decode-time biasing
  python scripts/eval/run_asr_eval.py --asr nemo --model nvidia/parakeet-tdt-0.6b-v2
  python scripts/eval/run_asr_eval.py --asr whisper --model openai/whisper-small --extractor llm  # fine-tuned SLM via vLLM

Produces the money chart data: SNR bucket x {WER, menu-entity error, order exact match, containment}.
Comparing rows = the ablation: base vs keyterm-biased vs LoRA, with/without grounding, rule vs SLM extractor.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from dta.agent.ordering import OrderingAgent
from dta.eval.metrics import Scoreboard, field_accuracy, item_prf, menu_entity_error_rate, wer
from dta.nlu.extractor import LLMExtractor, RuleExtractor
from dta.core.menu import Menu
from dta.asr.backends import NemoASR, WhisperASR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr", choices=["whisper", "nemo"], default="whisper")
    ap.add_argument("--model", default="openai/whisper-small")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--keyterms", action="store_true", help="bias decoding with menu vocabulary")
    ap.add_argument("--extractor", choices=["rule", "llm"], default="rule")
    ap.add_argument("--no_grounding", action="store_true")
    ap.add_argument("--manifest", default="data/audio/manifest_test.jsonl")
    ap.add_argument("--menu", default="configs/menu.json")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import soundfile as sf
    menu = Menu.load(args.menu)
    prompt = ("Drive-thru order. Menu: " + ", ".join(it.name for it in menu.items.values())) if args.keyterms else None
    asr = WhisperASR(args.model, args.adapter, prompt) if args.asr == "whisper" else NemoASR(args.model)
    ex = LLMExtractor(menu) if args.extractor == "llm" else RuleExtractor(menu)
    sb = Scoreboard()
    rows = [json.loads(l) for l in open(args.manifest)]
    for i, r in enumerate(rows):
        t0 = time.perf_counter()
        hyp = asr(r["audio"]) if args.asr == "nemo" else asr(*sf.read(r["audio"]))
        asr_ms = (time.perf_counter() - t0) * 1000
        agent = OrderingAgent(menu, ex, grounding=not args.no_grounding)
        res = agent.handle(hyp, asr_latency_ms=asr_ms)
        turn = [e for e in res.events if e["kind"] == "turn"][0]
        pred = agent.order.canonical()
        sb.add(snr=f"{r['snr_db']}dB", tags=r["tags"] or ["plain"], wer=wer(r["text"], hyp),
               meer=menu_entity_error_rate(r["text"], turn["grounded_text"], menu),
               exact=float(pred == r["gold_order"]), f1=item_prf(r["gold_order"], pred)[2],
               qty_acc=field_accuracy(r["gold_order"], pred, "qty"),
               mod_acc=field_accuracy(r["gold_order"], pred, "modifiers"),
               contained=float(pred == r["gold_order"] and not res.handoff),
               latency_ms=asr_ms + turn["nlu_latency_ms"])
        if i % 50 == 0:
            print(i, "/", len(rows), "|", hyp)
    tag = args.tag or f"{Path(args.model).name}{'+lora' if args.adapter else ''}{'+kt' if args.keyterms else ''}_{args.extractor}{'_nog' if args.no_grounding else ''}"
    out = {"config": vars(args), "by_snr": sb.summary("snr"), "by_tag": sb.summary("tags")}
    Path("results").mkdir(exist_ok=True)
    Path("results", f"asr_eval_{tag}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out["by_snr"], indent=2))


if __name__ == "__main__":
    main()
