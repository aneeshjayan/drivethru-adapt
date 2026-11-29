# DriveThru-Adapt

> **Building on this repo with Claude Code? Start with [`CLAUDE.md`](CLAUDE.md)** — full spec, research, current state and task list.

**Open-source voice ordering for noisy drive-thrus: an adaptable ASR, a domain-aware agent, a speech-to-speech arm made safe for orders, and an eval harness that scores every stage.**

Built around the six focus areas of Deepgram's Applied AI team. Everything is open-weight and self-hostable.

---

## The problem, compressed
Drive-thru voice AI rarely fails because the LLM is too dumb. It fails because:
1. **The audio is hostile.** Idling engines, wind, a speaker box leaking the agent's own voice back into the mic, and band-limited hardware.
2. **The words that matter are the words ASR knows least.** Brand item names ("horchata shake", "elote cup") aren't in general training data. Overall WER can look fine while order accuracy collapses.
3. **Generative models improvise.** One stated wrong price or confirmed off-menu item means a remake, a refund and a lost customer.
4. **Every customer is different** (menu, POS, hardware), so adaptation has to be self-service and safe without a human in the loop.

So the design principle is: **models propose, deterministic systems dispose, and every layer is measured separately.**

---

## Architecture

```mermaid
flowchart LR
  subgraph Edge["On-site edge box (hardware integration)"]
    MIC[Mic array / order-point mic] --> AEC[Echo cancellation<br/>removes agent's own TTS]
    AEC --> BF[Beamforming<br/>GCC-PHAT delay-and-sum]
    BF --> VAD[Endpointing<br/>Silero VAD / adaptive energy]
  end
  VAD --> ASR[Streaming ASR<br/>Parakeet-TDT / Whisper + per-store LoRA<br/>+ menu keyterm biasing]
  ASR --> GR[Menu grounding<br/>phonetic + fuzzy snap to menu]
  GR --> EX[Extractor<br/>fine-tuned Qwen2.5-1.5B LoRA → JSON actions<br/>rule fallback]
  EX --> OS[(Order state machine<br/>menu = only source of items & prices)]
  OS --> POS[POS adapter<br/>idempotent submit, stock check]
  OS --> TTS[Deterministic TTS for readback/total<br/>Kokoro / CosyVoice2]
  VAD -. full-duplex arm .-> S2S[S2S model<br/>PersonaPlex-7B / Nemotron VoiceChat / Moshi]
  S2S -- tool calls --> OS
  OS -- order state in role prompt --> S2S
  S2S --> AUD[Spoken-output audit<br/>prices / off-menu / unordered items]
  OS --> EV[[Event stream]]
  EV --> AN[Real-time analytics<br/>containment, misheard terms, handoffs]
  EV --> Q[Fine-tune queue]
  Q --> AD[Self-service adapt loop<br/>synth data → LoRA → gate → registry]
  AD --> ASR
  AD --> EX
```

### Two paths, one source of truth
| | Cascaded path (production default) | S2S arm (full duplex) |
|---|---|---|
| Strength | Controllable, cheap to adapt per store, every stage measurable | Natural turn-taking, barge-in, back-channels, lower perceived latency |
| Risk | More hops = more latency | Improvises: can say prices or confirm items that aren't real |
| Order state | Extractor actions → state machine | Tool-channel calls (VoiceChat) or ASR sidecar → **same** state machine |
| Money moments | Deterministic TTS | **Still deterministic TTS**: the S2S model is told not to state prices |
| Safety metric | Order exact match | Order exact match **+ audit violations per 100 turns** |

The point isn't to pick one. It's to run both through the **same harness** and let the numbers decide per customer.

---

## Open-source model choices (Nov 2026)

| Layer | Primary | Alternatives | Why |
|---|---|---|---|
| ASR (stream) | NVIDIA Parakeet-TDT-0.6B v2 (CC-BY-4.0) | Qwen3-ASR-1.7B, Canary-Qwen-2.5B, Whisper-small/turbo | Parakeet is small and very fast; Qwen3-ASR leads open accuracy |
| ASR fine-tune | Whisper-small + LoRA (this repo) | Parakeet via NeMo | LoRA adapters are a few MB → one per store |
| Extractor | Qwen2.5-1.5B-Instruct + LoRA, served by vLLM | Qwen2.5-3B, Llama-3.2-3B | Small enough for sub-100ms JSON on an L4 |
| TTS | Kokoro-82M (Apache-2.0) | CosyVoice2-0.5B (streaming ~150ms), Fish Speech | Kokoro is tiny and fast; CosyVoice2 for voice cloning |
| S2S | NVIDIA PersonaPlex-7B (MIT weights, full duplex, persona prompts) | NemotronLabs VoiceChat-11B (tool calls; research license), Kyutai Moshi | PersonaPlex for conversation dynamics, VoiceChat for tool calling |
| VAD / denoise | Silero VAD, DeepFilterNet | WebRTC APM (AEC) | Standard, permissive, CPU-friendly |

Baseline to beat with your own product: **Deepgram Nova-3 with keyterm prompting**, run on the same test set.

---

## How it maps to the six focus areas

| Focus area | What's built | Where |
|---|---|---|
| Robust ASR in noisy outdoor environments | Drive-thru acoustic simulator (engine, wind, babble, car horns, reverb), image-source 4-mic scenes, front-end comparison scored by ASR (beamformers, DeepFilterNet, Conv-TasNet, Observation Adding), menu grounding, Whisper LoRA | `dta/audio/augment.py`, `dta/audio/enhance.py`, `scripts/eval/frontend_compare.py`, `dta/asr/grounding.py` |
| Self-service fine-tuning & model adaptation | Menu → synthetic orders → TTS → noisy audio → LoRA (ASR + extractor) → **promotion gate** that blocks any slice regression → append-only adapter registry with rollback | `dta/nlu/datagen.py`, `scripts/data/synth_audio.py`, `scripts/pipeline/adapt.py`, `dta/adapt/gate.py` |
| Domain-aware voice agents (drive-thru & phone) | Order state machine, corrections/cancellations (also across turns), size slot-filling, off-menu handling, out-of-stock, two-strike crew handoff | `dta/core/order.py`, `dta/nlu/extractor.py`, `dta/agent/ordering.py` |
| Agent scoring & evaluation | WER **and** Menu-Entity Error Rate, order exact match, item F1, qty/modifier accuracy, containment, latency p50/p95, sliced by SNR and behaviour; artifact vs residual-noise decomposition (SAR); S2S spoken-output audit | `dta/eval/metrics.py`, `dta/audio/enhance.py`, `dta/agent/s2s.py` |
| Real-time operational analytics | Per-turn event stream → rollups: no-handoff rate, misheard terms, rejection & handoff reasons, by-lane stats, fine-tune queue | `dta/eval/analytics.py` |
| On-site hardware integration | Echo cancellation (NLMS and Speex/AEC3-style partitioned-block FDAF + residual suppressor), GEV/MVDR beamforming with neural masks, endpointing, POS adapter with idempotent submit | `dta/audio/aec.py`, `dta/audio/beamform.py`, `dta/audio/frontend.py`, `dta/agent/pos.py` |

---

## Results so far (CPU run, `python scripts/eval/run_cpu_demo.py --n 400`)

> ⚠️ **ASR errors here are simulated** (`dta/asr/simulate.py`: SNR-scaled deletions/insertions + phonetic corruption of menu terms). This validates everything downstream of ASR. Real-model numbers come from `run_asr_eval.py` on GPU.

**Menu grounding, same simulated transcripts (1,600 scored turns)**

| SNR | Menu-entity error, no grounding → grounding | Order exact match, no grounding → grounding |
|---|---|---|
| 20 dB | 7.7% → **3.8%** | 69.5% → **83.5%** |
| 10 dB | 17.7% → **9.3%** | 42.5% → **61.5%** |
| 5 dB | 30.2% → **13.6%** | 22.8% → **48.5%** |
| 0 dB | 49.6% → **23.4%** | 10.0% → **30.0%** |

Grounding roughly halves entity errors at every noise level and adds ~1–2 ms of latency. **WER doesn't change** (the transcript is the same), which is exactly why WER is the wrong headline metric for ordering.

**On-site front-end checks (synthetic signals)**: AEC echo-return-loss enhancement **16.3 dB**; 4-mic beamforming **+5.6 dB SNR** over a single mic; VAD endpoints within 20 ms of truth through engine noise.

**Two bugs the eval caught during the build** (both fixed, both have regression tests):
- The first grounder "corrected" `a medium` → `medium`, silently deleting quantities. Exact match got *worse* at 20 dB.
- It also snapped `piece` (from "6 piece") to `4 piece`. Fixed with a truncation guard; 20 dB exact match went from 70% to 85%.

**One measurement trap, documented**: the live system's "containment" read **100%** while true order accuracy was far lower, because a wrong order with no handoff still looks contained. It's renamed `no_handoff_rate` in analytics with a note to calibrate it against the eval harness and POS remake logs.

---

## Results: audio front-ends scored by order accuracy (real models, synthetic audio)

`python scripts/eval/frontend_compare.py --n 30 --snrs 10 5 0 -5` · ASR = NVIDIA Parakeet-TDT-0.6B-v2, no prompt or fine-tuning · 30 orders per noise level, identical scenes for every method · full tables: [`results/frontend_compare_parakeet.md`](results/frontend_compare_parakeet.md).
> ⚠️ **Synthetic audio**: Kokoro TTS voices in an image-source room (4-mic post, engine at −60°, wind, babble). Not real lanes.

| Front end | Exact orders, mean | at −5 dB | WER | Menu terms missed | Artifacts (SAR) |
|---|---|---|---|---|---|
| **MVDR, DeepFilterNet mask (4 mic)** | **80.8%** | **60.0%** | **16.0%** | **22.9%** | none (linear) |
| MVDR, oracle-VAD mask | 77.5% | 46.7% | 16.1% | 23.6% | none |
| MVDR → DeepFilterNet → OA 0.4 | 73.3% | 60.0% | 16.7% | 25.2% | – |
| Delay-and-sum | 69.2% | 36.7% | 18.2% | 26.0% | none |
| GEV, DeepFilterNet mask | 66.7% | 33.3% | 20.5% | 29.5% | none |
| *Raw mic 0* | *63.3%* | *26.7%* | *24.6%* | *31.6%* | – |
| Conv-TasNet + OA 0.4 | 63.3% | 26.7% | 27.3% | 33.9% | 14.9 dB |
| DeepFilterNet + OA 0.4 | 61.7% | 36.7% | 24.8% | 33.8% | 14.0 dB |
| DeepFilterNet, 12 dB attenuation cap | 60.0% | 33.3% | 24.6% | 34.0% | 13.0 dB |
| DeepFilterNet + OA 0.2 | 54.2% | 23.3% | 26.8% | 35.8% | 10.5 dB |
| Conv-TasNet | 45.0% | 10.0% | 38.2% | 43.9% | 8.7 dB |
| DeepFilterNet | 40.8% | 0.0% | 37.9% | 46.4% | 7.9 dB |

**Takeaways.** (1) Neural denoisers applied to the audio *hurt* the recognizer even though they score best on SI-SDR; artifacts, not residual noise, are the cause (DeepFilterNet: 17.5 dB residual-noise SNR but 7.9 dB SAR). (2) Observation Adding or an attenuation cap brings them back to roughly raw-mic level, not above it. (3) The winner uses the network only as a time-frequency **mask** for a distortionless MVDR beamformer, so nothing nonlinear reaches the ASR; it even beats an oracle frame-level VAD mask, because the DFN mask resolves frequency.

**Echo (agent TTS leaking from the speaker post, customer barges in, SER −6 dB):** exact orders 3% with no AEC → 20% NLMS → 10% PBFDAF → **53% PBFDAF + residual echo suppressor** → 60% with DFN + OA 0.4 on top (3 fixed, 1 broken out of 30: not significant). A denoiser alone leaves it at 3%: the agent's voice is speech. The suppressor's main value is stopping the agent's upsell from landing on the order (item precision 0.63 → 0.74).

---

## Streaming voice agent (full duplex), end to end

`python scripts/simulate_lane.py --n 10` runs multi-turn conversations through the **streaming** agent in the simulated 4-mic lane. The agent's own TTS plays from the speaker post and leaks back into the mics, so echo cancelling, barge-in and turn-taking all run against its real output. Code: [`dta/realtime/`](dta/realtime/).

```
4 mics ─► streaming AEC (PBFDAF + suppressor, ref = what the agent is playing)
       ─► streaming MVDR (recursive covariance, DeepFilterNet mask)      160 ms chunks, ~60 ms compute each
       ─► Silero VAD (32 ms) ─► turn detector: hazard over silence, rate set by the words so far
             phrase_end  → Parakeet transcribes the phrase while the customer is still deciding
             eager_eot   → reply prepared speculatively (agent on a copy of the order + TTS)
             eot         → commit; cached "Okay." if the reply isn't ready within 350 ms
             barge-in    → ≥5 of the last 12 VAD frames above 0.5 while the agent talks → playback stops
       ─► order agent (grounding, extractor, state machine) ─► Kokoro TTS clause by clause (GPU), phrase cache
```

Results, 10 conversations × 2 modes, SNR 5 dB, agent echo −6 dB, one lane on a laptop RTX 3000 (**synthetic audio**):

| | fixed 700 ms timeout | hazard + language cues + speculation |
|---|---|---|
| Orders exactly right | 60% | **70%** |
| Customer turns answered | 13 / 23 | **16 / 23** |
| End-of-turn wait, p50 | 939 ms | **789 ms** |
| First agent audio (voice-to-voice), p50 / p95 | 939 / 1038 ms | 955 / 1263 ms |
| **Substantive reply, p50** | 2314 ms | **1347 ms** |
| STT still running after the turn ends, p50 | 0 ms | 0 ms |
| TTS first clause (uncached), p50 | 510 ms | 439 ms |
| False barge-ins (agent cut itself off) | 7 | 8 |

**Where the time goes:** the end-of-turn wait is the largest piece; phrase-wise transcription hides STT entirely; the agent takes about 1 ms; TTS is the slowest model (Kokoro about 0.28× real time on this GPU), hidden by speculation and the cached acknowledgement. **Weak points, measured:** false barge-ins (residual echo still trips the detector about once per conversation), long orders confirmed mid-way at natural pauses (the agent yields when the customer keeps talking), and ASR errors that break language cues ("and uh" heard as "icing up"). Not covered: LLM extractor (vLLM is Linux-only), speech-to-speech arm, live mic/WebRTC transport, multi-lane load.

---

## Microservices

```
 edge: mic → streaming front-end → VAD / turn      scripts/live_agent.py --remote http://127.0.0.1:8000
              │ phrase audio, turn text, reply text
              ▼
 agent-server :8000   loads Parakeet (CPU), Kokoro TTS + Qwen2.5-1.5B (GPU); runs the agent turn
   /v1/asr  /v1/tts  /v1/turn  /v1/sessions[/fork]
        │ prompt                       │ tool calls
        ▼                              ▼
 prompt-server :8001                 tool-server :8002
 versioned prompts (configs/prompts) menu · order sessions (state machine) · POS submit (idempotent)
 rendered with the menu, NO prices   reservations · tool schemas · fork/adopt for speculative replies
```
`python scripts/run_services.py` starts all three (`--llm none` for rules only, `--llm Qwen/Qwen2.5-0.5B-Instruct` for a smaller model). API docs at `http://127.0.0.1:<port>/docs`. Code: [`dta/services/`](dta/services/).

**Agent console (React UI):** open `http://127.0.0.1:8000` after `run_services.py`. Hold the mic button (or Space) or type; the reply streams back clause by clause (`/v1/tts/stream`) while the **Order**, **Tool calls & latency**, **Prompt & phrases** and **Menu** panels update alongside. Code: [`web/`](web/), React + htm from a CDN, no build step.

**Prompts and phrases live in [`configs/prompts/drive_thru.yaml`](configs/prompts/drive_thru.yaml)**, served by the prompt-server as **Jinja2 templates** rendered in a sandbox: the agent prompt (loops over `menu`, conditions on `tools`; no prices in its context) plus the spoken phrases (welcome, ack, processing, not understood, off-menu, closing, handoff, reservation), versioned together. Templates that fail to compile or render, use an undefined variable, or try to reach Python internals are rejected on save. Edit them in the console's Prompt tab or `POST /v1/prompts`. A new version must keep the required rules, and phrases may not contain prices: totals enter only through `{readback}` from the tool-server. The agent-server re-reads the active version every 30 s, immediately after a save, and pre-synthesises the phrases so the welcome and processing phrases play with no TTS delay.

**Menu RAG (rag-server :8003, console tab "Menu RAG"):** upload a menu (PDF, TXT/MD, CSV, or JSON in the `configs/menu.json` schema). It is parsed into items, categories, per-size prices, options with up-charges and aliases (unreadable lines become warnings, not guesses), chunked (item-aware, line groups or fixed size; chunk size and overlap adjustable) and indexed with BM25, MiniLM embeddings, or a hybrid with an adjustable weight. Every re-index recomputes recall@1/3/5 and MRR on queries generated from the menu (exact, misheard and partial), so the console shows what each setting does. Publish a parsed menu and the tool-server, agent prompt, extractor and welcome phrase switch to it; restore goes back to the default. With "use retrieved chunks" on, LLM turns get the top-k chunks (prices stripped). Sample menus: `data/menus/harbor_taco_menu.{txt,pdf}`. On both menus together: item-aware + hybrid R@1 0.924 / MRR 0.953; fixed 150-char chunks + BM25 R@1 0.773.

**Safety by construction:** the LLM only proposes tool calls; the tool-server validates every call against the menu; the reply is composed from the tool-server's order state, so no model writes a price or confirms a fake item. The LLM never sees prices (stripped from the prompt and the order summary). A new prompt version is rejected unless it keeps the required rules.

**Measured on this laptop (RTX 3000 Mobile, 6 GB):** rule-path turns 10–17 ms round trip; Qwen2.5-1.5B through HF `generate` runs at about 6 tokens/s, so an LLM turn takes 7–11 s (correct `make_reservation` and `check_availability` calls). All three models on the GPU spilled to system RAM (a turn took over 30 s), so Parakeet runs on CPU (0.3–0.55 s per phrase). Hence the default policy **`rules_first`**: the rule extractor handles what it can parse in about 1 ms, and the LLM only handles the rest (reservations, off-menu questions, odd phrasing). With vLLM and prefix caching on a datacenter GPU, `--policy llm_first` becomes viable.

**Known gap:** the console streams TTS per clause (first audio about 0.5 s instead of about 2 s for a full readback), but the terminal voice client (`live_agent.py`) still synthesises the whole reply before scheduling it. Next step: use `/v1/tts/stream` there too, and run the speculative reply in a background thread.

---

## Inference layer (config-driven)

One entry point runs the whole cascade: **AEC → spatial (beamformer) → denoise + Observation Adding → ASR → menu grounding → extractor → order state machine**, and reports latency per stage.

```bash
python scripts/infer.py --audio order.wav                       # mono or multichannel wav (mic array)
python scripts/infer.py --audio order_4ch.wav --far prompt.wav  # with the agent's TTS as echo reference
python scripts/infer.py --audio order.wav --set frontend.denoise.type=deepfilternet --set frontend.denoise.oa_alpha=0.4
python scripts/infer.py --print-config                          # every layer and parameter, resolved
```
```python
from dta.pipeline.inference import DriveThruPipeline
pipe = DriveThruPipeline.from_config("configs/pipeline.yaml")
r = pipe.run_file("order.wav")              # r.transcript, r.order, r.order_detail["total"], r.reply, r.timings_ms
sess = pipe.session(); sess.turn(audio1); sess.turn(audio2)      # multi-turn: corrections edit the same order
```

**Every layer and parameter is editable** in [`configs/pipeline.yaml`](configs/pipeline.yaml) or with `--set key=value`; defaults and valid values live in [`dta/pipeline/config.py`](dta/pipeline/config.py), and an unknown key is an error rather than a silent default.

| Layer | `type` options | Main parameters |
|---|---|---|
| `frontend.aec` | `none`, `nlms`, `pbfdaf` | `taps`, `mu`, `block`, `partitions`, `far_floor`, `res`, `res_over`, `res_floor_db` |
| `frontend.spatial` | `none`, `das`, `gev`, `mvdr` | `mask` (`dfn`, `energy_vad`, `oracle_vad`), `ref_mic`, `n_fft`, `hop` |
| `frontend.denoise` | `none`, `deepfilternet`, `convtasnet`, `bsrnn`* | `oa_alpha`, `atten_lim_db`, `post_filter` |
| `asr` | `parakeet` (NVIDIA Parakeet-TDT-0.6B-v2, ONNX), `whisper` | `model`, `quantization`, `batch_size`, `keyterms`, `adapter` |
| `agent` | extractor `rule`, `llm` | `grounding`, `llm_url`, `max_failures` |

\* BSRNN's only open checkpoint does not work with current ESPnet; see `dta/audio/neural_se.py`.

The evaluation harness builds every compared method from the same layer code: [`configs/frontend_compare.yaml`](configs/frontend_compare.yaml) is just a list of `frontend:` configs, so what is measured is exactly what can be deployed.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q tests                      # 66 tests, CPU
python scripts/eval/run_cpu_demo.py --n 400    # simulated-ASR end-to-end report
```

GPU path (tested on a 6 GB Quadro RTX 3000, Windows, Python 3.11):
```bash
pip install -r requirements-gpu.txt "onnx-asr[hub]" "onnxruntime-gpu==1.22.0" deepfilternet pyroomacoustics asteroid
python scripts/eval/frontend_compare.py --samples 4          # listenable clips in data/samples/
python scripts/eval/frontend_compare.py --n 30 --snrs 10 5 0 -5   # front-end comparison, resumable
python scripts/infer.py --audio data/samples/s00001/09_EVERYTHING_0dB.wav
```
`onnxruntime-gpu` 1.22 is pinned because newer builds expect CUDA 13 while PyTorch cu126 ships CUDA 12 libraries.

Training and serving scripts (`scripts/train/*`, `run_asr_eval.py`, `scripts/pipeline/adapt.py`) are written but **have not been run yet**.

---

## Honest limitations
- **Synthetic data ≠ real drive-thru audio.** TTS voices are too clean and too consistent; real customers mumble, talk to passengers, and order for the car. Held-out test voices help but don't close the gap. The first thing to do with a real pilot is replace the test set with real, labeled calls.
- **The rule extractor scores ~100% on clean synthetic text** because rules and templates share phrasing. That's a floor and a fallback, not evidence. The fine-tuned SLM has to prove itself on paraphrased and real orders.
- **The S2S backends are interfaces**, not wired servers. PersonaPlex's streaming protocol lives in its repo and should be wired from there. The audit and tool-call validation are implemented and tested.
- **Nemotron VoiceChat is research-licensed**: fine for evaluation, check terms before deployment.

## What I'd do next with real data
1. Replace simulated ASR with Parakeet / Whisper-LoRA / Nova-3 on real pilot audio, and publish the SNR × entity-error chart.
2. Feed `finetune_queue.txt` (real failed turns) into the next LoRA round, and show the gate accept or reject it.
3. Run the S2S arm vs cascaded on the same calls: order accuracy, audit violations per 100 turns, and perceived latency.
4. Calibrate `no_handoff_rate` against POS remake/void logs so the ops dashboard reports true containment.
