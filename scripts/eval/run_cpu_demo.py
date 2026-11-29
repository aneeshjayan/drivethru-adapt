"""CPU-only end-to-end run: everything except the neural models.

  1. Generate synthetic orders from the menu.
  2. Simulate noisy-ASR transcripts at 20/10/5/0 dB SNR (dta.asr_sim; swap for real ASR output).
  3. Run the ordering agent with and without menu grounding; score every stage.
  4. Roll up operational analytics from the agent's event stream.
  5. Sanity-check the on-site front-end (AEC, beamforming, VAD) on synthetic signals.

Usage:  python scripts/eval/run_cpu_demo.py --n 400
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


from dta.audio import augment as audio_aug, frontend
from dta.agent.ordering import OrderingAgent
from dta.eval.analytics import finetune_queue, rollup
from dta.asr.simulate import corrupt
from dta.nlu.datagen import generate
from dta.eval.metrics import Scoreboard, field_accuracy, item_prf, menu_entity_error_rate, wer
from dta.nlu.extractor import RuleExtractor
from dta.core.menu import Menu
from dta.agent.pos import MockPOS

SNRS = [20, 10, 5, 0]


def run_nlu(menu, data, grounding: bool, seed: int):
    rng = random.Random(seed)
    sb, events = Scoreboard(), []
    ex = RuleExtractor(menu)
    pos = MockPOS()
    for s in data:
        for snr in SNRS:
            hyp = corrupt(s["text"], snr, rng)
            agent = OrderingAgent(menu, ex, pos=pos, lane=1 + (hash(s["id"]) % 2),
                                  event_sink=events.append, grounding=grounding)
            res = agent.handle(hyp)
            agent.finish()
            pred = agent.order.canonical()
            _, _, f1 = item_prf(s["gold_order"], pred)
            grounded = res.events[-1]["grounded_text"] if not res.handoff else res.events[-2]["grounded_text"]
            sb.add(snr=f"{snr}dB", tags=s["tags"] or ["plain"],
                   wer=wer(s["text"], hyp), meer=menu_entity_error_rate(s["text"], grounded, menu),
                   exact=float(pred == s["gold_order"]), f1=f1,
                   qty_acc=field_accuracy(s["gold_order"], pred, "qty"),
                   mod_acc=field_accuracy(s["gold_order"], pred, "modifiers"),
                   contained=float(pred == s["gold_order"] and not res.handoff),
                   latency_ms=[e for e in res.events if e["kind"] == "turn"][0]["nlu_latency_ms"])
    return sb, events


def frontend_checks(seed=0):
    rng = np.random.default_rng(seed)
    sr = audio_aug.SR
    t = np.arange(sr * 2) / sr
    # speech proxy: harmonic tone with syllable-rate amplitude modulation
    speech = sum(np.sin(2 * np.pi * 140 * k * t) / k for k in range(1, 6)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2
    out = {}
    noisy = audio_aug.mix_at_snr(speech, audio_aug.engine_idle(len(speech), sr, rng), 5)
    out["mix_target_snr_db"] = 5
    out["mix_measured_snr_db"] = round(audio_aug.snr_db(speech, noisy), 2)
    # AEC: agent TTS (far end) leaks into mic through a short echo path
    far = rng.standard_normal(sr) * 0.5
    echo = np.convolve(far, np.r_[0, 0, 0.6, 0.3, -0.1, np.zeros(20), 0.05])[: sr]
    near = 0.2 * speech[:sr]
    cleaned = frontend.nlms_aec(near + echo, far, taps=64)
    tail = slice(sr // 2, sr)  # after convergence
    erle = 10 * np.log10(np.mean(echo[tail] ** 2) / np.mean((cleaned[tail] - near[tail]) ** 2))
    out["aec_echo_return_loss_enhancement_db"] = round(float(erle), 1)
    # beamforming: 4 mics, car at an angle -> per-mic delays, independent noise per mic
    delays = [0, 3, 6, 9]
    chans = np.stack([np.roll(speech, d) + 0.8 * rng.standard_normal(len(speech)) for d in delays])
    bf = frontend.delay_and_sum(chans, max_shift=16)
    out["beamform_single_mic_snr_db"] = round(audio_aug.snr_db(speech, chans[0]), 2)
    out["beamform_4mic_snr_db"] = round(audio_aug.snr_db(speech, bf), 2)
    # VAD: 1s silence(engine) + 1.5s speech + 1s engine
    eng = 0.05 * audio_aug.engine_idle(int(3.5 * sr), sr, rng)
    sig = eng.copy()
    sig[sr: sr + int(1.5 * sr)] += speech[: int(1.5 * sr)]
    spans = frontend.energy_vad(sig, sr)
    out["vad_spans_s"] = [(round(a / sr, 2), round(b / sr, 2)) for a, b in spans]
    out["vad_truth_s"] = [(1.0, 2.5)]
    return out


def table(summary: dict, title: str) -> str:
    cols = ["n", "wer", "meer", "order_exact_match", "item_f1", "containment", "latency_p95_ms"]
    lines = [f"\n### {title}", "| bucket | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for k, v in summary.items():
        lines.append(f"| {k} | " + " | ".join("" if v[c] is None else str(v[c]) for c in cols) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--menu", default="configs/menu.json")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    menu = Menu.load(args.menu)
    data = generate(menu, args.n, seed=7)
    Path(args.out).mkdir(exist_ok=True)

    report, md = {}, ["# DriveThru-Adapt CPU run",
                      "_ASR errors are SIMULATED (dta/asr_sim.py). Use scripts/run_asr_eval.py for real models on audio._"]
    for grounding in (False, True):
        sb, events = run_nlu(menu, data, grounding, seed=11)
        name = "with_grounding" if grounding else "no_grounding"
        report[name] = {"by_snr": sb.summary("snr"), "by_tag": sb.summary("tags")}
        md.append(table(report[name]["by_snr"], f"{name} - by SNR"))
        md.append(table(report[name]["by_tag"], f"{name} - by behaviour"))
        if grounding:
            report["analytics"] = rollup(events)
            Path(args.out, "events.jsonl").write_text("\n".join(json.dumps(e) for e in events))
            Path(args.out, "finetune_queue.txt").write_text("\n".join(finetune_queue(events, 200)))
    report["frontend"] = frontend_checks()
    md.append("\n### Operational analytics (with grounding)\n```json\n" + json.dumps(report["analytics"], indent=2) + "\n```")
    md.append("\n### On-site front-end checks\n```json\n" + json.dumps(report["frontend"], indent=2) + "\n```")
    Path(args.out, "report.json").write_text(json.dumps(report, indent=2))
    Path(args.out, "report.md").write_text("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
