"""Talk to the drive-thru agent live: laptop mic in, speakers/headphones out, same VoiceAgent as the simulator.

  python scripts/live_agent.py --mic-check                 # 5 s level meter: is the mic hearing you?
  python scripts/live_agent.py                             # headphones (no echo cancelling), mono mic
  python scripts/live_agent.py --mics 4                    # use the laptop's 4-mic array + streaming MVDR
  python scripts/live_agent.py --speakers                  # laptop speakers: echo cancelling + barge-in guard on
  python scripts/live_agent.py --save session.wav          # also save mic + agent audio when you stop (Ctrl+C)

Order something from configs/menu.json ("two small waffle fries and a firebird sandwich"), pause to think
("...and uh"), correct yourself ("actually make the fries a large"), finish ("that's it"), or talk over the agent.
Headphones are the most reliable: with laptop speakers the agent's own voice leaks into the mic and the echo
canceller has to remove it (filter extended to 256 ms here to cover the sound card's playback delay).
"""
from __future__ import annotations

import argparse
import queue
import sys
import threading
import time

import numpy as np

from dta.pipeline.config import load_config

SR, CHUNK = 16000, 2560


def mic_check(dev, mics, seconds=5.0):
    import sounddevice as sd
    print(f"Mic check on device {dev} ({mics} ch): speak normally...", flush=True)
    with sd.InputStream(device=dev, samplerate=SR, channels=mics, dtype="float32") as s:
        t_end = time.time() + seconds
        while time.time() < t_end:
            x, _ = s.read(SR // 4)
            db = 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-9)
            bar = "#" * int(max(0, db + 80) / 2)
            print(f"\r {db:6.1f} dBFS |{bar:<40}|", end="", flush=True)
    print("\nSpeech usually reads -45 to -20 dBFS. Near -90 means the mic is muted or the wrong device.")


def build_agent(args, cfg):
    from dta.asr.backends import ParakeetASR
    from dta.pipeline.stages import ModelCache
    from dta.realtime.agent import VoiceAgent
    from dta.realtime.tts import StreamingTTS

    class LiveVoiceAgent(VoiceAgent):
        """VoiceAgent on a wall clock: replies are never scheduled in the past (model calls block the loop),
        playback is read by the audio callback thread under a lock, and barge-in cuts at the live position."""

        def __post_init__(self):
            self.lock = threading.RLock()
            self.clock = lambda: 0.0
            super().__post_init__()

        def far_at(self, t0, n):
            with self.lock:
                return super().far_at(t0, n)

        def _schedule(self, clauses, t_compute, kind, turn, not_before=0.0):
            with self.lock:
                k = len(self.items)
                first, end = super()._schedule(clauses, t_compute, kind, turn, not_before)
                now = self.clock() + 0.06
                if first is not None and first < now:
                    d = now - first
                    for it in self.items[k:]:
                        it.start += d
                    first, end = first + d, end + d
                return first, end

        def _barge_in(self, t):
            with self.lock:
                super()._barge_in(max(t, self.clock()))

    if args.remote:                    # edge client: models + LLM + tools live in the services
        from dta.services.clients import AgentClient, RemoteASR, RemoteOrderAgent, RemoteTTS
        client = AgentClient(args.remote)
        print(f"using agent-server at {args.remote}: {client.h.get('/health').json()}", flush=True)
        ph = client.h.get("/v1/config").json()["prompt"]["phrases"]   # welcome / ack from the prompt-server
        return LiveVoiceAgent(cfg, args.mics, RemoteASR(client), RemoteTTS(client), ModelCache(),
                              order_agent_factory=lambda: RemoteOrderAgent(client),
                              greeting=ph.get("welcome", "Welcome! What can I get for you?"), ack=ph.get("ack", "Okay."))
    print("loading Parakeet (GPU), Kokoro TTS, Silero VAD, front-end models...", flush=True)
    asr = ParakeetASR(cfg["asr"]["model"], providers=cfg["asr"]["providers"], batch_size=1)
    asr.transcribe([np.zeros(SR, np.float32)])
    tts = StreamingTTS(voice="af_heart")
    return LiveVoiceAgent(cfg, args.mics, asr, tts, ModelCache())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in-device", type=int, default=None, help="input device id (python -m sounddevice)")
    ap.add_argument("--out-device", type=int, default=None)
    ap.add_argument("--mics", type=int, default=1, help="1 = mono; 4 = laptop mic array + streaming MVDR")
    ap.add_argument("--speakers", action="store_true", help="laptop speakers: turn echo cancelling on")
    ap.add_argument("--gain", type=float, default=1.0, help="input gain if the mic is quiet")
    ap.add_argument("--volume", type=float, default=0.8)
    ap.add_argument("--mic-check", action="store_true")
    ap.add_argument("--save", default=None, help="write mic (L) + agent (R) audio here on exit")
    ap.add_argument("--remote", default=None, metavar="URL",
                    help="use the agent-server (scripts/run_services.py) instead of loading models locally")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    import sounddevice as sd
    dev_in = args.in_device if args.in_device is not None else sd.default.device[0]
    dev_out = args.out_device if args.out_device is not None else sd.default.device[1]
    if args.mic_check:
        mic_check(dev_in, args.mics)
        return

    over = ["frontend.denoise.type=none"]
    over += (["frontend.aec.type=pbfdaf", "frontend.aec.partitions=16", "frontend.aec.res=true"] if args.speakers
             else ["frontend.aec.type=none"])
    cfg = load_config("configs/pipeline.yaml", over + args.set)
    agent = build_agent(args, cfg)

    q: queue.Queue = queue.Queue()
    out_n = [0]
    rec_mic, rec_out = [], []

    def callback(indata, outdata, frames, t_info, status):
        y = agent.far_at(out_n[0] / SR, frames).astype(np.float32) * args.volume
        q.put((indata.copy(), y.copy()))          # mic paired with the samples that actually went to the speakers
        outdata[:, 0] = y
        out_n[0] += frames
        if args.save:
            rec_out.append(y.copy())

    agent.clock = lambda: out_n[0] / SR
    stream = sd.Stream(device=(dev_in, dev_out), samplerate=SR, channels=(args.mics, 1), dtype="float32",
                       blocksize=512, latency="low", callback=callback)
    mode = "speakers + echo cancelling" if args.speakers else "headphones (no echo cancelling)"
    print(f"\nLIVE  mic={dev_in} ({args.mics} ch)  out={dev_out}  mode={mode}.  Ctrl+C to stop.\n", flush=True)

    buf = np.zeros((args.mics, 0), np.float32)
    far_buf = np.zeros(0, np.float32)
    n_in, seen_log, seen_turns, lag_warned = 0, 0, 0, False
    agent.start(0.5)
    try:
        with stream:
            while True:
                mic, played = q.get()
                buf = np.concatenate([buf, mic.T * args.gain], axis=1)
                far_buf = np.concatenate([far_buf, played])
                while buf.shape[1] >= CHUNK and len(far_buf) >= CHUNK:
                    chunk, buf = buf[:, :CHUNK], buf[:, CHUNK:]
                    played_chunk, far_buf = far_buf[:CHUNK], far_buf[CHUNK:]
                    if args.save:
                        rec_mic.append(chunk[0].copy())
                    agent.step(chunk.astype(np.float64), n_in / SR, far=played_chunk.astype(np.float64))
                    n_in += CHUNK
                for e in agent.log[seen_log:]:
                    if e["event"] == "self_echo":
                        print(f"   (ignored the agent's own voice: {e['text']})", flush=True)
                    elif e["event"] == "phrase_text" and e["text"].strip():
                        print(f"   (heard: {e['text']}   [{e['stt_ms']:.0f} ms STT])", flush=True)
                    elif e["event"] == "barge_in_stop":
                        print("   [you talked over the agent: it stopped]", flush=True)
                seen_log = len(agent.log)
                for r in agent.turns[seen_turns:]:
                    if r.get("empty"):
                        continue
                    phr_end = max((e["t"] for e in agent.log if e["event"] == "phrase_end" and e["t"] <= r["t_eot"]),
                                  default=r["t_eot"])
                    speech_end = phr_end - agent.turn_cfg.phrase_ms / 1000
                    v2v = (r["first_audio_at"] - speech_end) * 1000
                    print(f"YOU   : {r['text']}", flush=True)
                    print(f"AGENT : {r['reply']}", flush=True)
                    print(f"        voice-to-voice ~{v2v:.0f} ms (end-of-turn wait {(r['t_eot'] - speech_end) * 1000:.0f} ms,"
                          f" {'reply prepared early' if r['speculative'] else 'reply made at commit'}"
                          f"{', said Okay first' if r['ack_at'] is not None else ''})\n", flush=True)
                seen_turns = len(agent.turns)
                backlog = q.qsize() * 512 / SR
                if backlog > 1.0 and not lag_warned:
                    print(f"   (processing is {backlog:.1f} s behind live audio; a model call blocked the loop)", flush=True)
                    lag_warned = True
                elif backlog < 0.2:
                    lag_warned = False
    except KeyboardInterrupt:
        pass
    order = agent.order_agent.order
    print("\nFINAL ORDER:", order.readback() if order.lines else "(empty)")
    if args.save and rec_mic:
        import soundfile as sf
        m, o = np.concatenate(rec_mic), np.concatenate(rec_out)
        L = min(len(m), len(o))
        sf.write(args.save, np.stack([m[:L], o[:L]], axis=1), SR)
        print("saved", args.save)
    sys.stdout.flush()


if __name__ == "__main__":
    main()
