"""Full-duplex lane simulator: multi-turn drive-thru conversations through the streaming voice agent.

  python scripts/simulate_lane.py --n 10                 # baseline (fixed 700 ms timeout) vs semantic+speculative
  python scripts/simulate_lane.py --n 2 --modes semantic # quick look

World (SYNTHETIC): 4-mic post in an image-source room, engine at -60 deg, wind, babble (SNR --snr at mic 0).
The agent's own TTS plays from the speaker post 25 cm from the mics and leaks back as echo (SER --ser), so
echo cancelling, barge-in and turn-taking all run against the agent's real output.
Customer behaviour per conversation: an order (half with a menu-board pause: "... and uh <1.2-1.6 s> ..."),
then either "that's it", a size correction followed by "that's it", or a barge-in ("that's everything") during
the agent's readback. Ground truth: order, speech intervals, pauses.

Latency is in audio time with every model call's compute time measured on this machine (one lane, sequential).
Writes results/realtime_lane.md, results/realtime_lane.json and data/realtime/*.wav (L: mic 0, R: front-end out).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent / "eval"))
import frontend_compare as fc  # noqa: E402  (scene + speech helpers)

from dta.asr.backends import ParakeetASR  # noqa: E402
from dta.core.menu import Menu  # noqa: E402
from dta.core.order import Action, Order  # noqa: E402
from dta.nlu.datagen import generate  # noqa: E402
from dta.pipeline.config import load_config  # noqa: E402
from dta.pipeline.stages import ModelCache  # noqa: E402
from dta.realtime.agent import VoiceAgent  # noqa: E402
from dta.realtime.tts import StreamingTTS  # noqa: E402
from dta.realtime.turn import TurnConfig  # noqa: E402

SR, CHUNK = 16000, 2560
CUST_VOICES = ["am_michael", "af_nicole", "am_fenrir", "bf_emma"]
MODES = {
    "baseline": TurnConfig(base_ms=700, eager=9.9, semantic=False),     # fixed timeout, no speculation
    "semantic": TurnConfig(),                                           # hazard + text cues + eager speculation
}


# ------------------------------------------------------------------ scenarios
def build_conversations(menu: Menu, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    convs = []
    for i, s in enumerate(generate(menu, n, seed=seed)):
        voice = CUST_VOICES[i % len(CUST_VOICES)]
        text = s["text"]
        parts, pauses = [text], []
        k = text.find(" and ")
        if rng.random() < 0.5 and 10 < k < len(text) - 10:            # menu-board pause mid-order
            parts = [text[:k] + " and uh", text[k + 5:]]
            pauses = [rng.uniform(1.2, 1.6)]
        order = Order(menu)
        for a in s["actions"]:
            order.apply(Action(**a))
        sized = [ln for ln in order.lines if len(menu.items[ln.item_id].sizes) > 1]
        r = rng.random()
        turns = [{"parts": parts, "pauses": pauses, "barge": False, "kind": "order"}]
        if r < 0.3 and sized:
            ln = sized[0]
            new = next(z for z in menu.items[ln.item_id].sizes if z != ln.size)
            order.apply(Action("set_size", ln.name, size=new))
            turns.append({"parts": [f"actually can you make the {ln.name.lower()} a {new}"], "pauses": [],
                          "barge": False, "kind": "correction"})
            turns.append({"parts": ["no that's it, thanks"], "pauses": [], "barge": False, "kind": "close"})
        elif r < 0.6:
            turns.append({"parts": ["yeah that's everything"], "pauses": [], "barge": True, "kind": "barge_close"})
        else:
            turns.append({"parts": [rng.choice(["no that's it, thanks", "that's all", "nope, that's everything"])],
                          "pauses": [], "barge": False, "kind": "close"})
        convs.append({"id": f"conv{i:02d}", "voice": voice, "turns": turns, "gold": order.canonical(),
                      "tags": s["tags"] + (["menu_board_pause"] if pauses else [])})
    return convs


def voiced_span(a: np.ndarray, rel_db: float = -35.0) -> tuple[float, float]:
    """First/last 10 ms frame within `rel_db` of the peak: TTS clips carry silent padding that must not count
    as speech when measuring latency from the end of speech."""
    f = 160
    e = np.array([np.sqrt(np.mean(a[i:i + f] ** 2)) for i in range(0, len(a) - f + 1, f)])
    on = np.where(20 * np.log10(e / (e.max() + 1e-12) + 1e-12) > rel_db)[0]
    return (on[0] * f / SR, (on[-1] + 1) * f / SR) if len(on) else (0.0, len(a) / SR)


def render_turn(turn, speech, cid, j):
    """-> (dry audio, [(start, end) VOICED intervals relative to turn start])."""
    segs, out, t = [], [], 0.0
    for k, p in enumerate(turn["parts"]):
        a = speech[f"{cid}_t{j}_p{k}"]
        out.append(a)
        v0, v1 = voiced_span(a)
        segs.append((t + v0, t + v1))
        t += len(a) / SR
        if k < len(turn["pauses"]):
            gap = np.zeros(int(turn["pauses"][k] * SR), np.float32)
            out.append(gap)
            t += len(gap) / SR
    return np.concatenate(out), segs


# ------------------------------------------------------------------ one conversation
def run_conversation(conv, speech, cfg, mode, asr, tts, models, snr, ser, seed, t_max=75.0):
    rng = np.random.default_rng(seed)
    rirs = fc.room_rirs(rng, {"customer": (10, 1.0, 1.1), "engine": (-60, 2.0, 0.5), "speaker": (180, 0.25, 1.3)})
    N = int(t_max * SR)
    dry = [render_turn(t, speech, conv["id"], j) for j, t in enumerate(conv["turns"])]
    ref = fc.hp(fc.spatialise(dry[0][0], rirs["customer"], len(dry[0][0])))
    p_s = fc.speech_power(ref[0])
    noise = fc.ambient(rng, N, rirs)
    noise *= np.sqrt(p_s / np.mean(noise[0] ** 2) / 10 ** (snr / 10))
    probe = fc.hp(fc.spatialise(fc.speaker_post(speech["agent0"]), rirs["speaker"], len(speech["agent0"])))
    g_echo = np.sqrt(p_s * 10 ** (-ser / 10) / fc.speech_power(probe[0]))
    cust = np.zeros((4, N + CHUNK))
    echo_cache: dict = {}

    agent = VoiceAgent(cfg, 4, asr, tts, models, turn_cfg=MODES[mode])
    agent.start(0.2)
    truth, nxt, t, k = [], 0, 0.0, 0
    raw_out = []
    while k + CHUNK <= N:
        if nxt < len(dry) and (not truth or t > truth[-1]["end"] + 0.3):
            go = False
            answers = [r for r in agent.turns if not r.get("empty") and truth and r["t_eot"] > truth[-1]["start"]]
            prev_replies = [it for it in agent.items if it.kind == "reply" and answers and it.turn == answers[-1]["turn"]]
            if nxt == 0:
                go = t >= agent.busy_until() + 0.6
            elif answers:
                if conv["turns"][nxt]["barge"] and prev_replies:
                    st, en = min(i.start for i in prev_replies), max(i.end for i in prev_replies)
                    go = t >= st + 0.4 * (en - st)
                else:
                    go = t >= agent.busy_until() + 0.7
            elif truth and t > truth[-1]["end"] + 8.0:            # agent never took the turn: move on
                go = True
            if go:
                a, segs = dry[nxt]
                img = fc.hp(fc.spatialise(a, rirs["customer"], len(a)))
                L = min(img.shape[1], cust.shape[1] - k)
                cust[:, k:k + L] += img[:, :L]
                truth.append({"turn": nxt, "kind": conv["turns"][nxt]["kind"], "start": t,
                              "end": t + segs[-1][1], "speech": [(t + a0, t + b0) for a0, b0 in segs]})
                nxt += 1
        echo = np.zeros((4, CHUNK))
        for it in agent.items:
            key = (id(it), len(it.audio))
            if key not in echo_cache:
                e = fc.hp(fc.spatialise(fc.speaker_post(it.audio), rirs["speaker"], len(it.audio) + 2000))
                echo_cache[key] = g_echo * e
            e = echo_cache[key]
            a0 = int(round(it.start * SR)) - k
            lo, hi = max(0, a0), min(CHUNK, a0 + e.shape[1])
            if lo < hi:
                echo[:, lo:hi] += e[:, lo - a0: hi - a0]
        mic = cust[:, k:k + CHUNK] + noise[:, k:k + CHUNK] + echo
        raw_out.append(mic[0])
        agent.step(mic, t)
        k += CHUNK
        t = k / SR
        if nxt == len(dry) and t > truth[-1]["end"] + 3.0 and t > agent.busy_until() + 1.0:
            break
    return agent, truth, np.concatenate(raw_out), np.concatenate(agent.out)


# ------------------------------------------------------------------ scoring
def score(conv, agent, truth, mode):
    real = [r for r in agent.turns if not r.get("empty")]
    rows = []
    for tr in truth:
        nxt_start = next((x["start"] for x in truth if x["turn"] == tr["turn"] + 1), 1e9)
        commits = [r for r in real if tr["start"] < r["t_eot"] < nxt_start]
        broken = [r for r in commits if r["t_eot"] < tr["end"] - 0.15]
        final = [r for r in commits if r["t_eot"] >= tr["end"] - 0.15]
        row = {"conv": conv["id"], "mode": mode, "turn": tr["turn"], "kind": tr["kind"], "broken": len(broken) > 0,
               "has_pause": len(tr["speech"]) > 1, "answered": bool(final)}
        if final:
            r = final[0]
            row.update({"eot_ms": (r["t_eot"] - tr["end"]) * 1000,
                        "voice_to_voice_ms": (r["first_audio_at"] - tr["end"]) * 1000,
                        "to_reply_ms": (r["reply_at"] - tr["end"]) * 1000,
                        "stt_wait_ms": r["stt_wait_ms"], "agent_ms": r["agent_ms"], "tts_first_ms": r["tts_first_ms"],
                        "tts_first_cached": r["tts_first_cached"], "speculative": r["speculative"],
                        "ack": r["ack_at"] is not None, "heard": r["text"], "reply": r["reply"]})
        rows.append(row)
    starts = [x["start"] for x in truth]
    stops = [e["t"] for e in agent.log if e["event"] == "barge_in_stop"]
    true_barge = [x for x in truth if x["kind"] == "barge_close"]
    barge_lat = [min([s for s in stops if s >= b["start"]], default=None) for b in true_barge]
    # a stop is false if the customer wasn't speaking in the ~1 s before it (detection takes ~0.3-0.8 s)
    spans = [sp for x in truth for sp in x["speech"]]
    false_barge = [s for s in stops if not any(a - 0.1 <= s <= b + 1.0 for a, b in spans)]
    del starts
    order = agent.order_agent.order.canonical()
    return rows, {"conv": conv["id"], "mode": mode, "order_exact": float(order == conv["gold"]),
                  "barge_stop_ms": [(s - b["start"]) * 1000 if s is not None else None
                                    for s, b in zip(barge_lat, true_barge)],
                  "false_barge_in": len(false_barge), "gold": conv["gold"], "order": order}


def pct(v, q):
    v = [x for x in v if x is not None]
    return float(np.percentile(v, q)) if v else None


def report(all_rows, convs_out, timing, n, snr, ser):
    L = ["# Streaming voice agent: full-duplex lane simulation (SYNTHETIC audio)", "",
         f"{n} conversations per mode, 4-mic post, SNR {snr:g} dB, agent echo SER {ser:g} dB. One lane; every "
         "model call timed on this laptop (RTX 3000 GPU: Parakeet STT, DeepFilterNet mask; CPU: Kokoro TTS, "
         "Silero VAD). Latencies are from the end of the customer's speech.", "",
         "| mode | turns answered | broken turns | order exact | voice-to-voice p50 / p95 (ms) | to substantive reply p50 / p95 | end-of-turn wait p50 | speculative used | ack used | false barge-in | barge-in stop p50 (ms) |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for mode in MODES:
        rs = [r for r in all_rows if r["mode"] == mode]
        cs = [c for c in convs_out if c["mode"] == mode]
        if not rs:
            continue
        ans = [r for r in rs if r["answered"]]
        v2v = [r["voice_to_voice_ms"] for r in ans]
        rep = [r["to_reply_ms"] for r in ans]
        eot = [r["eot_ms"] for r in ans]
        bs = [x for c in cs for x in c["barge_stop_ms"] if x is not None]
        L.append(f"| {mode} | {len(ans)}/{len(rs)} | {sum(r['broken'] for r in rs)} | "
                 f"{100 * np.mean([c['order_exact'] for c in cs]):.0f}% | {pct(v2v, 50):.0f} / {pct(v2v, 95):.0f} | "
                 f"{pct(rep, 50):.0f} / {pct(rep, 95):.0f} | {pct(eot, 50):.0f} | "
                 f"{100 * np.mean([r['speculative'] for r in ans]):.0f}% | {100 * np.mean([r['ack'] for r in ans]):.0f}% | "
                 f"{sum(c['false_barge_in'] for c in cs)} | {pct(bs, 50) if bs else float('nan'):.0f} |")
    L += ["", "## Where the time goes (median per answered turn, ms)", "",
          "| mode | end-of-turn wait | STT still running after commit | agent | TTS first clause (uncached) | voice-to-voice |",
          "|---|---|---|---|---|---|"]
    for mode in MODES:
        ans = [r for r in all_rows if r["mode"] == mode and r["answered"]]
        if not ans:
            continue
        unc = [r["tts_first_ms"] for r in ans if not r["tts_first_cached"]]
        L.append(f"| {mode} | {pct([r['eot_ms'] for r in ans], 50):.0f} | {pct([r['stt_wait_ms'] for r in ans], 50):.0f} | "
                 f"{pct([r['agent_ms'] for r in ans], 50):.1f} | {pct(unc, 50) if unc else float('nan'):.0f} | "
                 f"{pct([r['voice_to_voice_ms'] for r in ans], 50):.0f} |")
    L += ["", "## Per-chunk streaming cost (160 ms chunks)", "",
          f"front-end (AEC + streaming MVDR with DFN mask): median {pct(timing['frontend_ms'], 50):.0f} ms, "
          f"p95 {pct(timing['frontend_ms'], 95):.0f} ms; VAD: median {pct(timing['vad_ms'], 50):.1f} ms. "
          "Both must stay under 160 ms per chunk for real time.", "",
          "## Turns with a menu-board pause", ""]
    for mode in MODES:
        rs = [r for r in all_rows if r["mode"] == mode and r["has_pause"]]
        if rs:
            L.append(f"- {mode}: {sum(r['broken'] for r in rs)} of {len(rs)} cut off mid-order")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--modes", nargs="+", default=list(MODES))
    ap.add_argument("--snr", type=float, default=5.0)
    ap.add_argument("--ser", type=float, default=-6.0)
    ap.add_argument("--config", default="configs/pipeline.yaml")
    ap.add_argument("--set", action="append", default=[])
    ap.add_argument("--seed", type=int, default=21)
    args = ap.parse_args()
    cfg = load_config(args.config, args.set)
    menu = Menu.load(cfg["menu"])
    convs = build_conversations(menu, args.n, args.seed)
    req = [(f"{c['id']}_t{j}_p{k}", p, c["voice"]) for c in convs for j, t in enumerate(c["turns"])
           for k, p in enumerate(t["parts"])] + [("agent0", fc.AGENT_PROMPTS[0], fc.AGENT_VOICE)]
    print(f"synthesising {len(req)} customer phrases (cached)...", flush=True)
    speech = fc.synth_speech(req)
    asr = ParakeetASR(cfg["asr"]["model"], providers=cfg["asr"]["providers"], batch_size=1)
    asr.transcribe([np.zeros(16000, np.float32)])                     # warm-up
    tts = StreamingTTS(voice=fc.AGENT_VOICE)
    models = ModelCache()
    out_dir = Path("data/realtime")
    out_dir.mkdir(parents=True, exist_ok=True)
    all_rows, convs_out, timing = [], [], {"frontend_ms": [], "vad_ms": []}
    for mode in args.modes:
        for i, conv in enumerate(convs):
            t0 = time.time()
            agent, truth, raw, fe = run_conversation(conv, speech, cfg, mode, asr, tts, models, args.snr, args.ser,
                                                     seed=1000 + i)
            rows, c = score(conv, agent, truth, mode)
            all_rows += rows
            convs_out.append(c | {"turns_log": agent.turns, "truth": truth})
            for k in timing:
                timing[k] += agent.timing[k]
            L = min(len(raw), len(fe))
            sf.write(out_dir / f"{conv['id']}_{mode}.wav",
                     np.stack([raw[:L], fe[:L]], axis=1).astype(np.float32) / (np.abs(raw[:L]).max() + 1e-9) * 0.9, SR)
            v2v = ", ".join("%.0f" % r["voice_to_voice_ms"] for r in rows if r["answered"])
            ok = "OK " if c["order_exact"] else "BAD"
            print(f"[{mode}] {conv['id']}: order {ok} | v2v {v2v} ms | broken {sum(r['broken'] for r in rows)}"
                  f" | {len(raw) / SR:.0f}s audio in {time.time() - t0:.0f}s", flush=True)
            Path("results/realtime_lane.json").write_text(json.dumps(
                {"args": vars(args), "rows": all_rows, "convs": convs_out}, indent=1, default=str))
    md = report(all_rows, convs_out, timing, args.n, args.snr, args.ser)
    Path("results/realtime_lane.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
