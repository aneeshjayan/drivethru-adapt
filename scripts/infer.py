"""Inference CLI: drive-thru audio -> transcript, order, reply, per-stage latency.

  python scripts/infer.py --audio data/samples/s00001/09_EVERYTHING_0dB.wav
  python scripts/infer.py --audio order_4ch.wav --far agent_prompt.wav          # 4-mic post + echo reference
  python scripts/infer.py --audio x.wav --set frontend.denoise.type=deepfilternet --set frontend.denoise.oa_alpha=0.4
  python scripts/infer.py --audio a.wav b.wav c.wav --json                         # several files, JSON lines
  python scripts/infer.py --print-config --set asr.type=whisper                    # show the resolved config

Layers and parameters: configs/pipeline.yaml (defaults and valid values: dta/pipeline/config.py).
"""
from __future__ import annotations

import argparse
import json
import sys

import yaml

from dta.pipeline.config import load_config


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--audio", nargs="*", default=[], help="wav file(s); multichannel = mic array")
    ap.add_argument("--far", default=None, help="far-end (agent TTS) wav, enables AEC")
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a config value")
    ap.add_argument("--json", action="store_true", help="one JSON object per file")
    ap.add_argument("--print-config", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.print_config:
        print(yaml.safe_dump(cfg, sort_keys=False))
        return
    if not args.audio:
        ap.error("--audio is required")

    from dta.pipeline.inference import DriveThruPipeline
    pipe = DriveThruPipeline(cfg)
    for path in args.audio:
        r = pipe.run_file(path, far_path=args.far)
        if args.json:
            print(json.dumps({"file": path, **r.to_dict()}))
            continue
        print(f"\n== {path}  ({r.audio_sec:.1f} s audio, RTF {r.rtf:.3f})")
        print(f"heard    : {r.transcript}")
        if r.grounded_text != r.transcript:
            print(f"grounded : {r.grounded_text}")
        print(f"order    : {json.dumps(r.order)}")
        print(f"total    : ${r.order_detail.get('total', 0):.2f}")
        print(f"reply    : {r.reply}" + ("   [HANDOFF]" if r.handoff else ""))
        print("latency  : " + "  ".join(f"{k[:-3]} {v:.0f} ms" for k, v in r.timings_ms.items()))
    sys.stdout.flush()


if __name__ == "__main__":
    main()
