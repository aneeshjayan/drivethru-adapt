"""Front-end comparison, scored by what the ASR does with the output (not by SNR/PESQ).

  python scripts/eval/frontend_compare.py                                   # 20 orders x SNR 10/0/-5 + echo
  python scripts/eval/frontend_compare.py --n 8 --scenarios noise           # quick look
  python scripts/eval/frontend_compare.py --set asr.type=whisper --set asr.model=openai/whisper-small
  python scripts/eval/frontend_compare.py --samples 4                       # listenable clips only

Methods are configs: configs/frontend_compare.yaml lists `frontend:` overrides on top of the all-off defaults in
dta/pipeline/config.py, built by the SAME dta/pipeline/stages.py code the inference layer uses. ASR and agent come
from --config (configs/pipeline.yaml) + --set overrides.

Resumable: each method is enhanced, transcribed and scored, then appended to
results/frontend_compare_<asr>_utts.jsonl and the report is rewritten. Re-running skips finished methods.

Scenarios (all synthetic: Kokoro TTS speech + image-source room simulation, labelled as such):
  noise : 4-mic post, customer at +10 deg / 1 m, idling engine at -60 deg / 2 m (directional, through the
          room), plus per-mic wind and babble. SNR at mic 0 swept over --snrs.
  echo  : the agent's TTS prompt plays from the speaker post 25 cm from the mics (through a small,
          slightly clipping speaker) and the customer barges in mid-prompt. Signal-to-echo -6 dB, SNR 10 dB.

Scoring: WER and MEER on the raw transcript; order exact match + item precision through the real OrderingAgent;
SI-SDR; Iwamoto noise/artifact decomposition (single-channel methods); ERLE (echo); real-time factor.
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml
from scipy.signal import butter, fftconvolve, sosfilt

from dta.audio import aec, augment, enhance
from dta.eval.metrics import item_prf, menu_entity_error_rate, wer
from dta.nlu.datagen import generate
from dta.pipeline.config import load_config
from dta.pipeline.inference import DriveThruPipeline
from dta.pipeline.stages import FrontEnd

SR = 16000
OUT = Path("data/frontend_cmp")
VOICES = ["af_nicole", "am_fenrir"]                 # held-out test voices (same as synth_audio.py)
AGENT_VOICE = "af_heart"
AGENT_PROMPTS = [
    "Welcome to Sunset Grill! Would you like to try our new Firebird Sandwich today?",
    "Can I make that a combo with Waffle Fries and a drink for two dollars more?",
    "Our Double Mesa Melt is on special this week. What can I get started for you?",
    "Would you like to add Onion Rings to that order for just a dollar?",
]


# ---------------------------------------------------------------- speech
def synth_speech(texts: list[tuple[str, str, str]]) -> dict[str, np.ndarray]:
    """[(key, text, voice)] -> {key: 16 kHz float32}; cached as wav under data/frontend_cmp/speech."""
    import soundfile as sf
    from scipy.signal import resample_poly
    d = OUT / "speech"
    d.mkdir(parents=True, exist_ok=True)
    out, todo = {}, []
    for key, text, voice in texts:
        p = d / f"{key}.wav"
        if p.exists():
            out[key] = sf.read(p)[0].astype(np.float32)
        else:
            todo.append((key, text, voice))
    if todo:
        from kokoro import KPipeline
        # CPU on purpose: 82M params is fast enough, and on a shared GPU (Whisper run in parallel) it stalled
        pipe = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", device="cpu")
        for key, text, voice in todo:
            a = np.concatenate([np.asarray(c, dtype=np.float32) for _, _, c in pipe(text, voice=voice)])
            a = resample_poly(a, 2, 3).astype(np.float32)
            sf.write(d / f"{key}.wav", a, SR)
            out[key] = a
    return out


# ---------------------------------------------------------------- acoustics
def _pos(center, deg, r, z):
    return [center[0] + r * np.sin(np.deg2rad(deg)), center[1] + r * np.cos(np.deg2rad(deg)), z]


def room_rirs(rng, sources: dict[str, tuple[float, float, float]], mics: int = 4, spacing: float = 0.05):
    """Image-source RIRs for a drive-thru lane under a canopy. Returns {source: (mics, L) RIR}."""
    import pyroomacoustics as pra
    open_air = pra.Material(0.92)
    room = pra.ShoeBox([12, 8, 4], fs=SR, max_order=3, air_absorption=False,
                       materials={"floor": pra.Material(0.05), "ceiling": pra.Material(0.45),
                                  "east": open_air, "west": open_air, "north": open_air, "south": open_air})
    c = np.array([6.0, 4.0, 1.2])
    names = list(sources)
    for k in names:
        deg, r, z = sources[k]
        room.add_source(_pos(c, deg + rng.uniform(-4, 4), r * rng.uniform(0.9, 1.1), z))
    room.add_microphone_array(np.array([[c[0] + (m - (mics - 1) / 2) * spacing, c[1], c[2]] for m in range(mics)]).T)
    room.compute_rir()
    out = {}
    for si, k in enumerate(names):
        L = max(len(room.rir[m][si]) for m in range(mics))
        out[k] = np.stack([np.pad(room.rir[m][si], (0, L - len(room.rir[m][si]))) for m in range(mics)])
    return out


def spatialise(sig: np.ndarray, rir: np.ndarray, n: int) -> np.ndarray:
    return np.stack([fftconvolve(sig, h)[:n] for h in rir])


_HP = butter(4, 100, btype="high", fs=SR, output="sos")      # MEMS mic + wind high-pass


def hp(x):
    return sosfilt(_HP, x, axis=-1)


def active_frames(clean0: np.ndarray, frame: int = 480) -> np.ndarray:
    e = np.array([np.sqrt(np.mean(clean0[i:i + frame] ** 2)) for i in range(0, len(clean0) - frame + 1, frame)])
    return e > 0.05 * e.max()


def speech_power(clean0):
    a = np.repeat(active_frames(clean0), 480)
    return float(np.mean(clean0[: len(a)][a] ** 2))


def scale_to(noise, clean0, ratio_db):
    """Scale multichannel `noise` so that clean-speech power / noise power at mic 0 = ratio_db."""
    return noise * np.sqrt(speech_power(clean0) / (np.mean(noise[0] ** 2) + 1e-12) / 10 ** (ratio_db / 10))


def ambient_parts(rng, n, rirs, mics=4) -> dict[str, np.ndarray]:
    """Each noise source separately, at its share of the mix (engine 1.0, wind 0.7, babble 0.5 by RMS)."""
    eng = spatialise(augment.engine_idle(n + 4000, SR, rng)[:n], rirs["engine"], n)
    wind = np.stack([augment.wind(n, SR, rng) for _ in range(mics)])
    bab = np.stack([augment.babble(n, SR, rng) for _ in range(mics)])
    rms = lambda x: np.sqrt(np.mean(x[0] ** 2)) + 1e-12
    return {"engine": hp(eng / rms(eng)), "wind": hp(0.7 * wind / rms(wind)), "babble": hp(0.5 * bab / rms(bab))}


def ambient(rng, n, rirs, mics=4):
    return sum(ambient_parts(rng, n, rirs, mics).values())


def noise_scene(speech, snr, seed):
    rng = np.random.default_rng(seed)
    lead = int(0.6 * SR)
    sig = np.concatenate([np.zeros(lead), speech, np.zeros(int(0.5 * SR))])
    n = len(sig)
    rirs = room_rirs(rng, {"customer": (10, 1.0, 1.1), "engine": (-60, 2.0, 0.5)})
    S = hp(spatialise(sig, rirs["customer"], n))
    N = scale_to(ambient(rng, n, rirs), S[0], snr)
    return {"S": S, "N": N, "X": S + N}


def speaker_post(x):
    """Small outdoor speaker: band-limited and soft-clipping amplifier (the part a linear AEC can't model)."""
    y = sosfilt(butter(2, [250, 6500], btype="band", fs=SR, output="sos"), x)
    y = y / (np.abs(y).max() + 1e-9)
    return np.tanh(2.0 * y) / np.tanh(2.0)


def echo_scene(speech, prompt, seed, ser=-6.0, snr=10.0):
    rng = np.random.default_rng(seed)
    onset = int(0.45 * len(prompt))                      # customer barges in ~halfway through the prompt
    n = max(len(prompt), onset + len(speech)) + int(0.4 * SR)
    far = np.zeros(n); far[: len(prompt)] = prompt
    cust = np.zeros(n); cust[onset: onset + len(speech)] = speech
    rirs = room_rirs(rng, {"customer": (10, 1.0, 1.1), "engine": (-60, 2.0, 0.5), "speaker": (180, 0.25, 1.3)})
    S = hp(spatialise(cust, rirs["customer"], n))
    Ech = scale_to(hp(spatialise(speaker_post(far), rirs["speaker"], n)), S[0], ser)
    N = scale_to(ambient(rng, n, rirs), S[0], snr)
    return {"S": S, "N": N + Ech, "X": S + N + Ech, "far": far, "onset": onset}


# ---------------------------------------------------------------- evaluation (method-major, resumable)
def load_methods(path) -> dict[str, list[tuple[str, dict]]]:
    spec = yaml.safe_load(Path(path).read_text())
    return {scn: [(m["name"], m.get("frontend") or {}) for m in items] for scn, items in spec.items()}


def score(scn, mname, item, y, hyp, agent, menu, single, rtf) -> dict:
    sc, s = item["scene"], item["sample"]
    agent.handle(hyp)
    pred = agent.order.canonical()
    r = {"scenario": scn, "cond": item["cond"], "method": mname, "id": s["id"], "hyp": hyp, "ref": s["text"],
         "wer": wer(s["text"], hyp), "meer": menu_entity_error_rate(s["text"], hyp, menu),
         "exact": float(pred == s["gold_order"]), "item_precision": item_prf(s["gold_order"], pred)[0],
         "si_sdr": enhance.si_sdr(sc["S"][0], y), "rtf": rtf}
    if single:
        r.update(enhance.decompose(sc["S"][0], sc["N"][0], y))
    if "far" in sc:
        r["erle_db"] = aec.erle_db(sc["X"][0], y, slice(int(0.3 * SR), sc["onset"]))   # agent-only region
    return r


def run_method(scn, mname, fover, scenes, pipe, examples_dir):
    import soundfile as sf
    fcfg = load_config(None, {"frontend": fover})["frontend"]          # all-off defaults + this method
    fe = FrontEnd(fcfg, pipe.models)
    single = fcfg["spatial"]["type"] == "none"
    ys, rtfs = [], []
    for j, item in enumerate(scenes):
        sc = item["scene"]
        y, t = fe(sc["X"], far=sc.get("far"), clean_ref=sc["S"][0])
        ys.append(y)
        rtfs.append(sum(t.values()) / 1000 / (sc["X"].shape[1] / SR))
        if j < 2:
            safe = "".join(c if c.isalnum() or c in "+-." else "_" for c in mname)
            sf.write(examples_dir / f"{scn}_{item['cond']}_{j}_{safe}.wav",
                     (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32), SR)
    hyps = pipe.asr.transcribe(ys)
    return [score(scn, mname, it, y, h, pipe.new_agent(), pipe.menu, single, rt)
            for it, y, h, rt in zip(scenes, ys, hyps, rtfs)]


# ---------------------------------------------------------------- report
FIELDS = ("wer", "meer", "exact", "item_precision", "si_sdr", "snr", "sar", "erle_db", "rtf")


def summarise(rows):
    g = defaultdict(list)
    for r in rows:
        g[(r["scenario"], r["method"], r["cond"])].append(r)
    return {"|".join(k): {f: (round(float(np.mean([r[f] for r in rs if r.get(f) is not None])), 4)
                              if any(r.get(f) is not None for r in rs) else None) for f in FIELDS} | {"n": len(rs)}
            for k, rs in g.items()}


def md_tables(summary, conds_by_scn, order_by_scn, asr_label):
    lines = ["# Front-end comparison (SYNTHETIC: Kokoro TTS speech + image-source room simulation)", "",
             f"ASR = {asr_label}, no prompt / no fine-tuning. MEER on the raw transcript; order exact match via "
             "OrderingAgent (grounding + rule extractor). SNR/SAR = Iwamoto decomposition (single-channel methods "
             "only; linear beamformers add no artifacts by construction). RTF = front-end time / audio length on "
             "this machine (neural models on GPU).", ""]
    for scn, conds in conds_by_scn.items():
        methods = [m for m in order_by_scn[scn] if any(k.startswith(f"{scn}|{m}|") for k in summary)]
        for metric, label in (("wer", "WER (lower is better)"), ("meer", "MEER: menu terms missed (lower is better)"),
                              ("exact", "Order exact match (higher is better)")):
            lines += [f"## {scn}: {label}", "", "| method | " + " | ".join(conds) + " | mean |",
                      "|---|" + "---|" * (len(conds) + 1)]
            for m in methods:
                vals = [summary.get(f"{scn}|{m}|{c}", {}).get(metric) for c in conds]
                ok = [v for v in vals if v is not None]
                lines.append(f"| {m} | " + " | ".join("-" if v is None else f"{v:.3f}" for v in vals)
                             + (f" | {np.mean(ok):.3f} |" if ok else " | - |"))
            lines.append("")
        lines += [f"## {scn}: signal metrics (mean over conditions)", "",
                  "| method | SI-SDR dB | residual-noise SNR dB | SAR dB | item precision | ERLE dB | RTF |",
                  "|---|---|---|---|---|---|---|"]
        for m in methods:
            def mean(f):
                v = [summary[f"{scn}|{m}|{c}"][f] for c in conds
                     if summary.get(f"{scn}|{m}|{c}", {}).get(f) is not None]
                if not v:
                    return "-"
                if f == "sar" and np.mean(v) > 60:
                    return "none (>60)"
                return f"{np.mean(v):.3f}" if f == "rtf" else f"{np.mean(v):.2f}"
            lines.append(f"| {m} | {mean('si_sdr')} | {mean('snr')} | {mean('sar')} | {mean('item_precision')} "
                         f"| {mean('erle_db')} | {mean('rtf')} |")
        lines.append("")
    return "\n".join(lines)


SAMPLE_VOICE = "am_michael"                         # male customer voice for the listening set
PASSENGER_VOICE = "af_bella"
PASSENGER_LINES = [                                  # no menu words: the gold order stays unambiguous
    "Hey, can you turn the radio down a little?",
    "Mom, can we go to the park after this?",
    "Did you remember to grab your wallet from the counter?",
    "Ugh, this line is taking forever today.",
]
PREVIEW_VOICES = ["am_michael", "am_adam", "am_eric", "am_liam", "bm_george", "bm_lewis"]
PREVIEW_TEXT = "Hi, can I get two Crispy Tenders and a large Waffle Fries, please?"


def sample_speech_requests(samples):
    return ([(f"{s['id']}__{SAMPLE_VOICE}", s["text"], SAMPLE_VOICE) for s in samples]
            + [(f"passenger{i}", t, PASSENGER_VOICE) for i, t in enumerate(PASSENGER_LINES)]
            + [(f"agent{i}", t, AGENT_VOICE) for i, t in enumerate(AGENT_PROMPTS)]
            + [(f"preview__{v}", PREVIEW_TEXT, v) for v in PREVIEW_VOICES])


def write_samples(samples, speech, snrs, out=Path("data/samples")):
    """Listening set (mic 0, what one post mic hears). No models, no ASR."""
    import soundfile as sf
    out.mkdir(parents=True, exist_ok=True)
    norm = lambda y: (y / (np.abs(y).max() + 1e-9) * 0.9).astype(np.float32)
    pv = out / "_voice_preview"
    pv.mkdir(exist_ok=True)
    for v in PREVIEW_VOICES:
        sf.write(pv / f"{v}.wav", norm(speech[f"preview__{v}"]), SR)
    index = ["# Listening samples (SYNTHETIC: Kokoro TTS + simulated drive-thru acoustics, mic 0)", "",
             f"Customer voice: {SAMPLE_VOICE} (male). Passenger: {PASSENGER_VOICE}. Agent: {AGENT_VOICE}. "
             "Other male voices to compare: _voice_preview/.", "",
             "SNR = customer speech power / noise power at the mic. 10 dB = noisy but easy; 0 dB = noise as loud "
             "as the voice; -5 dB = noise louder than the voice. Horn level is set by its average power, so "
             "individual honks are much louder than the number suggests.", ""]
    for i, s in enumerate(samples):
        d = out / s["id"]
        if d.exists():
            for f in d.glob("*.wav"):
                f.unlink()
        d.mkdir(exist_ok=True)
        rng = np.random.default_rng(1000 + i)
        cust = speech[f"{s['id']}__{SAMPLE_VOICE}"]
        pline = speech[f"passenger{i % len(PASSENGER_LINES)}"]
        st = int(0.6 * SR + 0.35 * len(cust))                      # passenger cuts in a third of the way through
        n = max(int(0.6 * SR) + len(cust) + int(0.5 * SR), st + len(pline) + int(0.3 * SR))
        sig = np.zeros(n)
        sig[int(0.6 * SR): int(0.6 * SR) + len(cust)] = cust
        rirs = room_rirs(rng, {"customer": (10, 1.0, 1.1), "engine": (-60, 2.0, 0.5),
                               "passenger": (22, 1.9, 1.1), "horn": (-110, 3.2, 1.0)})
        S = hp(spatialise(sig, rirs["customer"], n))
        parts = ambient_parts(rng, n, rirs)
        horn = hp(spatialise(augment.car_horn(n, SR, rng), rirs["horn"], n))
        pas = np.zeros(n)
        pas[st: st + len(pline)] = pline
        P = hp(spatialise(pas, rirs["passenger"], n))
        c0 = S[0]
        mix = sum(parts.values())
        files = {"00_clean_dry.wav": sig, "01_clean_in_room.wav": c0,
                 "02_engine_only_5dB.wav": c0 + scale_to(parts["engine"], c0, 5)[0],
                 "03_wind_only_5dB.wav": c0 + scale_to(parts["wind"], c0, 5)[0],
                 "04_wind_strong_gusts_0dB.wav": c0 + scale_to(parts["wind"], c0, 0)[0],
                 "05_babble_only_5dB.wav": c0 + scale_to(parts["babble"], c0, 5)[0],
                 "06_horn_honks_10dB.wav": c0 + scale_to(horn, c0, 10)[0],
                 "07_passenger_talks_over_0dB.wav": c0 + scale_to(P, c0, 0)[0]}
        for snr in snrs:
            files[f"08_engine+wind+babble_{snr:g}dB.wav"] = c0 + scale_to(mix, c0, snr)[0]
        for snr in (5, 0):
            files[f"09_EVERYTHING_{snr}dB.wav"] = (c0 + scale_to(mix, c0, snr)[0] + scale_to(horn, c0, snr + 5)[0]
                                                   + scale_to(P, c0, 0)[0])
        ec = echo_scene(cust, speech[f"agent{i % len(AGENT_PROMPTS)}"], seed=2000 + i)
        files["10_agent_prompt_only.wav"] = ec["far"]
        files["11_agent_echo_customer_bargein.wav"] = ec["X"][0]
        for fn, y in files.items():
            sf.write(d / fn, norm(y), SR)
        index += [f"## {s['id']}", f"Customer says: \"{s['text']}\"",
                  f"Passenger says (07, 09): \"{PASSENGER_LINES[i % len(PASSENGER_LINES)]}\"",
                  f"Agent says (10, 11): \"{AGENT_PROMPTS[i % len(AGENT_PROMPTS)]}\"",
                  f"Gold order: {json.dumps(s['gold_order'])}", ""]
    (out / "README.md").write_text("\n".join(index), encoding="utf-8")
    print(f"wrote {len(samples)} sample sets to {out}/ (see {out}/README.md)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=0,
                    help="only write N listenable sample sets to data/samples/ (no models, no ASR) and exit")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--snrs", type=float, nargs="+", default=[10, 0, -5])
    ap.add_argument("--scenarios", nargs="+", default=["noise", "echo"])
    ap.add_argument("--methods", default="configs/frontend_compare.yaml")
    ap.add_argument("--config", default="configs/pipeline.yaml", help="ASR + agent settings (frontend is ignored)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    from dta.core.menu import Menu
    menu = Menu.load(cfg["menu"])
    samples = generate(menu, args.n, seed=11)
    speech = synth_speech([(s["id"], s["text"], VOICES[i % 2]) for i, s in enumerate(samples)]
                          + [(f"agent{i}", t, AGENT_VOICE) for i, t in enumerate(AGENT_PROMPTS)])
    if args.samples:
        sub = samples[: args.samples]
        write_samples(sub, speech | synth_speech(sample_speech_requests(sub)), args.snrs)
        return

    methods = load_methods(args.methods)
    for scn in args.scenarios:                                        # fail fast on a bad method config
        for _, fover in methods[scn]:
            load_config(None, {"frontend": fover})
    tag = cfg["asr"]["type"] if cfg["asr"]["type"] == "parakeet" else Path(cfg["asr"]["model"]).name
    asr_label = f"{cfg['asr']['type']} ({cfg['asr']['model']})"
    utts = Path(f"results/frontend_compare_{tag}_utts.jsonl")
    Path("results").mkdir(exist_ok=True)
    rows = [json.loads(l) for l in utts.read_text(encoding="utf-8").splitlines()] if utts.exists() else []
    ex = OUT / "examples" / tag
    ex.mkdir(parents=True, exist_ok=True)

    scenes_by = {}
    if "noise" in args.scenarios:
        scenes_by["noise"] = [{"cond": f"{snr:g}dB", "sample": s,
                               "scene": noise_scene(speech[s["id"]], snr, seed=i * 101 + int(snr) + 50)}
                              for snr in args.snrs for i, s in enumerate(samples)]
    if "echo" in args.scenarios:
        scenes_by["echo"] = [{"cond": "SER-6dB_SNR10dB", "sample": s,
                              "scene": echo_scene(speech[s["id"]], speech[f"agent{i % len(AGENT_PROMPTS)}"],
                                                  seed=i * 7 + 3)} for i, s in enumerate(samples)]
    conds = {scn: list(dict.fromkeys(it["cond"] for it in sc)) for scn, sc in scenes_by.items()}
    order = {scn: [n for n, _ in methods[scn]] for scn in scenes_by}
    print(f"built {sum(len(v) for v in scenes_by.values())} scenes; ASR = {asr_label}", flush=True)

    pipe = DriveThruPipeline(cfg)                                     # loads the ASR once
    wanted = {(scn, n, it["cond"], it["sample"]["id"]) for scn, sc in scenes_by.items() for n in order[scn] for it in sc}

    def report():
        cur = [r for r in rows if (r["scenario"], r["method"], r["cond"], r["id"]) in wanted]
        summ = summarise(cur)
        Path(f"results/frontend_compare_{tag}.json").write_text(json.dumps(
            {"config": vars(args), "asr": cfg["asr"], "summary": summ}, indent=1))
        Path(f"results/frontend_compare_{tag}.md").write_text(md_tables(summ, conds, order, asr_label),
                                                               encoding="utf-8")

    for scn, scenes in scenes_by.items():
        for name, fover in methods[scn]:
            keys = {(scn, name, it["cond"], it["sample"]["id"]) for it in scenes}
            have = {(r["scenario"], r["method"], r["cond"], r["id"]) for r in rows}
            if keys <= have:
                print(f"[{scn}] skip (done): {name}", flush=True)
                continue
            new = run_method(scn, name, fover, scenes, pipe, ex)
            rows = [r for r in rows if (r["scenario"], r["method"], r["cond"], r["id"]) not in keys] + new
            with open(utts, "a", encoding="utf-8") as f:
                for r in new:
                    f.write(json.dumps(r) + "\n")
            report()
            print(f"[{scn}] {name}: WER {np.mean([r['wer'] for r in new]):.3f}  MEER "
                  f"{np.mean([r['meer'] for r in new]):.3f}  exact {np.mean([r['exact'] for r in new]):.3f}",
                  flush=True)
    report()
    print(f"report: results/frontend_compare_{tag}.md", flush=True)


if __name__ == "__main__":
    main()
