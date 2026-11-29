"""Talk to the drive-thru agent from the terminal (needs the services: python scripts/run_services.py).

  python scripts/chat.py                  # type, or press Enter on an empty line to talk (Enter again to send)
  python scripts/chat.py --no-audio       # text only, nothing played or recorded
  python scripts/chat.py --url http://127.0.0.1:8000

While the agent talks you can already type or press Enter: it stops talking (barge-in).
Commands: /new  start a new order    /order  show the order    /quit  exit
"""
from __future__ import annotations

import argparse
import base64
import json
import threading
import time

import httpx
import numpy as np

SR = 16000
C = {"dim": "\033[2m", "bold": "\033[1m", "cyan": "\033[36m", "green": "\033[32m", "yellow": "\033[33m",
     "magenta": "\033[35m", "red": "\033[31m", "reset": "\033[0m"}


def c(color: str, text: str) -> str:
    return f"{C[color]}{text}{C['reset']}"


class Speaker:
    """Plays /v1/tts/stream clause by clause in a background thread; stop() cuts it off (barge-in)."""

    def __init__(self, http: httpx.Client, enabled: bool):
        self.h, self.enabled, self.gen, self.first_ms = http, enabled, 0, None
        if enabled:
            import sounddevice as sd
            self.sd = sd

    def say(self, text: str) -> threading.Thread | None:
        if not self.enabled or not text:
            return None
        self.stop()
        self.gen += 1
        t = threading.Thread(target=self._run, args=(text, self.gen), daemon=True)
        t.start()
        return t

    def _run(self, text: str, gen: int):
        t0 = time.perf_counter()
        self.first_ms = None
        try:
            with self.h.stream("POST", "/v1/tts/stream", json={"text": text}) as r:
                for line in r.iter_lines():
                    if gen != self.gen or not line.strip():
                        return
                    audio = np.frombuffer(base64.b64decode(json.loads(line)["audio_b64"]), dtype=np.float32)
                    if self.first_ms is None:
                        self.first_ms = (time.perf_counter() - t0) * 1000
                    self.sd.play(audio, SR)
                    self.sd.wait()
        except Exception as e:                              # audio problems must not kill the conversation
            print(c("red", f"\n[audio: {e}]"))

    def stop(self):
        if self.enabled:
            self.gen += 1
            self.sd.stop()


def record(gain: float) -> np.ndarray:
    """Push-to-talk: records until Enter is pressed."""
    import sounddevice as sd
    chunks, peak = [], [0.0]

    def cb(indata, frames, t, status):
        chunks.append(indata[:, 0].copy())
        peak[0] = max(peak[0], float(np.abs(indata).max()))

    with sd.InputStream(samplerate=SR, channels=1, dtype="float32", callback=cb):
        input(c("red", "  ● recording… press Enter to send "))
    audio = np.concatenate(chunks) * gain if chunks else np.zeros(0, np.float32)
    if peak[0] < 0.003:
        print(c("yellow", "  (very quiet: is the mic muted? try --gain 4)"))
    return audio.astype(np.float32)


def show_order(o: dict):
    if not o["lines"]:
        print(c("dim", "  order: (empty)"))
        return
    for ln in o["lines"]:
        mods = f" ({', '.join(ln['modifiers'])})" if ln["modifiers"] else ""
        print(f"  {c('yellow', str(ln['qty']) + '×')} {(ln['size'] + ' ') if ln['size'] else ''}{ln['name']}{mods}")
    status = c("green", "  ✓ sent to the kitchen") if o["done"] else ""
    print(f"  {c('bold', 'total $%.2f' % o['total'])}{status}")
    for q in o["missing"]:
        print(c("yellow", f"  still to ask: {q}"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--no-audio", action="store_true", help="text only: no TTS playback, no microphone")
    ap.add_argument("--gain", type=float, default=1.0, help="microphone gain if it's quiet")
    args = ap.parse_args()

    import os
    import re
    if os.name == "nt":
        os.system("")                                       # turn on ANSI colours in classic Windows consoles
    h = httpx.Client(base_url=args.url, timeout=60)
    try:
        health = h.get("/health").json()
    except httpx.HTTPError:
        raise SystemExit(f"agent-server not reachable at {args.url}. Start it: python scripts/run_services.py")
    cfg = h.get("/v1/config").json()
    p = cfg["prompt"]
    audio_ok = not args.no_audio and health.get("tts")
    spk = Speaker(h, bool(audio_ok))
    brand = re.sub(r"\s*\([^)]*\)", "", cfg["brand"]).strip()
    print(c("bold", f"\n{brand} drive-thru agent") +
          c("dim", f"  · prompt {p['name']} {p['version']} ({p.get('format', '')}) · LLM {health['llm']} · policy {cfg['policy']}"))
    print(c("dim", "Type what you'd say" + (", or press Enter on an empty line to talk" if audio_ok and health.get("asr") else "")
            + ". /new /order /quit\n"))

    sid = None

    def new_order():
        nonlocal sid
        spk.stop()
        sid = h.post("/v1/sessions").json()["session_id"]
        welcome = p["phrases"].get("welcome", "What can I get for you?")
        print(f"{c('cyan', 'agent>')} {welcome}")
        spk.say(welcome)

    new_order()
    while True:
        try:
            line = input(c("green", "you> ")).strip()
        except (EOFError, KeyboardInterrupt):
            break
        spk.stop()                                          # talking over the agent stops it
        asr_ms = None
        if line in ("/quit", "/exit"):
            break
        if line == "/new":
            new_order()
            continue
        if line == "/order":
            show_order(h.get(f"/v1/sessions/{sid}/order").json())
            continue
        if not line:
            if not (audio_ok and health.get("asr")):
                continue
            audio = record(args.gain)
            if len(audio) < SR * 0.3:
                continue
            t0 = time.perf_counter()
            a = h.post("/v1/asr", content=audio.tobytes(), headers={"content-type": "application/octet-stream"}).json()
            asr_ms = (time.perf_counter() - t0) * 1000
            line = a["text"].strip()
            if not line:
                print(c("yellow", "  (no speech recognised, try again)"))
                continue
            print(f"{c('green', 'heard>')} {line}  {c('dim', f'[speech to text {asr_ms:.0f} ms]')}")

        result, t0 = {}, time.perf_counter()

        def do_turn():
            result["r"] = h.post("/v1/turn", json={"session_id": sid, "text": line}).json()

        th = threading.Thread(target=do_turn)
        th.start()
        th.join()
        rt = (time.perf_counter() - t0) * 1000
        r = result["r"]
        if r.get("processing"):                             # the model asked for a hold line
            print(f"{c('cyan', 'agent>')} {c('dim', r['processing'])}")
            spk.say(r["processing"])
        print(f"{c('cyan', 'agent>')} {r['reply']}")
        src = {"rules": c("green", "rules"), "llm": c("magenta", "LLM"), "none": c("dim", "no action")}[r["source"]]
        calls = "; ".join(f"{x['name']}({', '.join(f'{k}={v}' for k, v in x['arguments'].items() if v not in (None, '', []))})"
                          for x in r["tool_calls"]) or "-"
        print(c("dim", f"  [{src}{C['dim']}] {calls}"))
        if r["issues"]:
            print(c("yellow", "  issues: " + "; ".join(i["detail"] for i in r["issues"])))
        show_order(r["order"])
        for p in r.get("pending") or []:                    # staged: goes into the cart when you say yes
            mods = f" ({', '.join(p['modifiers'])})" if p.get("modifiers") else ""
            print(c("magenta", f"  waiting for your yes: {p.get('quantity', 1)}× {(p.get('size') or '') + ' ' if p.get('size') else ''}"
                               f"{p['item']}{mods}"))
        t = r["timings"]
        parts = [f"turn {rt:.0f} ms"] + ([f"LLM {t['llm_ms'] / 1000:.1f} s"] if "llm_ms" in t else []) + \
                ([f"speech to text {asr_ms:.0f} ms"] if asr_ms else [])
        spk.say(r["reply"])
        print(c("dim", "  " + " · ".join(parts)) + "\n")
        if r.get("handoff"):
            print(c("yellow", "  (handed off to a team member: /new to start again)"))
    spk.stop()
    print(c("dim", "bye"))


if __name__ == "__main__":
    main()
