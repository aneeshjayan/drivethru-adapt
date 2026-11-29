# DriveThru-Adapt — Build Spec for Claude Code

> **Read this file first.** It is the single source of truth for what this project is, what already exists,
> what the research says, and what to build next. Work through **§9 Build Tasks** in order. Every task has
> acceptance criteria; a task is done only when they pass. Run `python -m pytest -q` after every change.

---

## 0. TL;DR

Build an **open-source, outdoor-noise-robust, conversational (Flux-style), low-latency voice ordering agent**
for drive-thru / phone ordering, and **measure every stage**.

- **Architecture:** cascaded streaming pipeline (front-end → streaming STT with fused end-of-turn → small LLM →
  deterministic order state machine → streaming TTS), orchestrated with **Pipecat**, with a speech-to-speech
  (S2S) **fast path** as an optional add-on (RelayS2S-style).
- **Core principle:** *models propose, deterministic systems dispose.* Item names and prices come only from the
  menu table. No model (LLM, S2S, TTS) may invent an item or state a price.
- **Second principle:** *outdoor noise breaks turn-taking before it breaks transcription.* Train/evaluate
  end-of-turn detection under noise, not just ASR.
- **Third principle:** *linear processing first, nonlinear carefully.* Beamforming (linear) is safe for ASR;
  single-channel neural denoisers create artifacts that can hurt ASR → use Observation Adding.
- **Headline deliverables:** (1) a noise-robustness table (SNR × menu-entity error / order exact match /
  end-of-turn accuracy), (2) an inference table (voice-to-voice p50/p95 latency at 1/8/32 concurrent lanes).

Context: this is a portfolio project to discuss with Deepgram's Applied AI team (Adam Proschek, hiring manager;
co-founder of OfOne, a drive-thru voice AI company acquired by Deepgram in Jan 2026 to anchor "Deepgram for
Restaurants"). Deadline: hiring-manager call Fri Nov 13, 2026, 12:00 PM MST. **Stop building Thursday night.**

---

## 1. Problem statement

Drive-thru voice AI fails in production for four reasons:

1. **Hostile audio:** idling engines (narrowband harmonic, directional), wind (non-stationary, low-frequency,
   can clip/deform the mic membrane), traffic, staff chatter, passengers, and the agent's own TTS leaking from
   the speaker post back into the mic (echo). Band-limited, cheap outdoor hardware.
2. **The words that matter are the words ASR knows least:** brand item names ("horchata shake", "elote cup").
   Overall WER can look fine while order accuracy collapses → track **Menu-Entity Error Rate (MEER)**.
3. **Turn-taking breaks in noise:** customers pause to read the menu board; steady noise lowers end-of-turn
   accuracy; transients (doors, dogs) trigger false barge-in.
4. **Generative models improvise:** a stated wrong price or a confirmed off-menu item = remake/refund.

Plus: every store has a different menu, POS and hardware → adaptation must be **self-service and gated**.

---

## 2. What Deepgram does (public information only)

> Deepgram has **not** published architecture papers or open weights for Nova-3, Flux or Aura-2. Everything
> below is from official posts, patents, interviews and job postings. **Do not present guesses as facts.**

### Company / team context
- Applied AI team (the target role): zero-to-one voice AI problems with enterprise customers and partners.
  Listed focus areas: **robust ASR in noisy outdoor environments, self-service fine-tuning and model adaptation,
  domain-aware voice agents for drive-thru and phone ordering, agent scoring and evaluation, real-time operational
  analytics, on-site hardware integration.** Stack: mainly **Kotlin and Python**, TypeScript front end.
- Operating principles: compress before you communicate (bottom line first); resist entropy; solve the category;
  work at the frontier. AI-first: interviews ask you to walk through a workflow you built and where you drew the
  line between AI and your own judgment.
- **OfOne acquisition (Jan 13, 2026):** announced with Deepgram's $130M Series C ($1.3B valuation). OfOne built
  voice AI for drive-thru ordering; reported >95% containment for national QSR brands; tech now anchors
  "Deepgram for Restaurants". Adam Proschek co-founded/led OfOne (MSU BS CS '13).

### Models
- **Nova-3 (STT, Feb 2025):** described as a "latent space architecture" that encodes speech into an efficient
  representation; a single unified multilingual model; **keyterm prompting** (up to ~100 key phrases, no
  retraining) implemented as a *trained contextual mechanism enabling in-context learning at inference*
  (not LM post-processing). Benchmarked on 2,703 files / 81.69 h across 9 domains **including drive-thru ordering**.
  CEO cited restaurants (background noise) as a target environment.
- **Flux (conversational STT, Oct 2025):** "conversational speech recognition" — **transcription + end-of-turn
  detection fused in one model**, using acoustic and semantic context rather than silence; ~260 ms end-of-turn;
  native barge-in; **eager end-of-turn** events for speculative response generation; end-of-turn exposed as a
  confidence with a tunable `eot_threshold`. CEO: a ground-up bi-directional streaming rewrite. First milestone
  of Deepgram's "Neuroplex" architecture. **Flux Multilingual** (Apr 2026, 10 languages, mid-call switching).
  Third-party (Twilio) noise test: Flux passed all four noise conditions on defaults.
- **Flux TTS (Aug 2026):** conversation-aware TTS that retains conversational state between turns.
- **Aura-2 (TTS, Apr 2025):** enterprise TTS, sub-200 ms TTFB, domain-specific pronunciation; runs on the
  **Deepgram Enterprise Runtime (DER)**, the shared runtime for all their models. Architecture undisclosed.
- **Voice Agent API** (STT + LLM orchestration + TTS), GA June 2025.

### Clues about how they build
- **Patent US 12380880 (2025):** end-to-end ASR built by fusing a first ASR model with a transformer (transformer
  input = a learned layer of the first model), trained as one model, with teacher-student training that
  truncates parts and freezes layers.
- **VP Research (Andrew Seagraves) interview:** built Whisper-like encoder-decoder transformers by late 2021;
  two-stage pretraining → post-training; "getting the data right is the biggest competitive advantage";
  architecture matters less than you'd think; ~0.5 s buffer greatly improves accuracy, 200 ms hurts.
- **Research job postings:** "Latent Space Models", next-gen **neural audio codecs** (extreme low bitrate);
  reading list includes Rectified Flow Transformers, **FSQ**, "Transformers are SSMs".

### How this project maps to Deepgram concepts
| Deepgram concept | This repo's analogue |
|---|---|
| Nova-3 keyterm prompting | `dta/asr/grounding.py` (menu grounding) + Whisper prompt biasing; planned deep-biasing adapter |
| Flux fused end-of-turn | Task T4: end-of-turn head / Smart Turn + hazard-based commit |
| Automated model adaptation | `dta/adapt/gate.py` + `scripts/pipeline/adapt.py` (promotion gate, registry, rollback) |
| "Data is the secret sauce" | `dta/nlu/datagen.py` + `dta/audio/augment.py` (synthetic) — **known limitation: not real audio** |

---

## 3. Research findings to build on

### 3.1 Outdoor noise / signal isolation
- **GEV (Max-SNR) beamformer = spatio-spectral decomposition (SSD, from EEG) for microphones.** Both solve
  `C_signal w = λ C_noise w`. SSD (Nikulin et al., NeuroImage 2011) splits signal/noise by frequency band; GEV
  splits by a time-frequency **mask**. Neural-mask GEV: Heymann, Drude, Haeb-Umbach (ICASSP 2016; code
  github.com/fgnt/nn-gev). Jointly trained with ASR: BEAMNET (ICASSP 2017). MVDR (Souden) is the alternative.
- **Enhancement artifacts hurt ASR:** "How Bad Are Artifacts?" (Iwamoto et al., Interspeech 2022,
  arXiv:2201.06685) — artifacts (not residual noise) are the main cause of ASR degradation; **Observation Adding
  (OA)**: `y = (1-α)·enhanced + α·noisy` monotonically improves signal-to-artifact ratio and improves ASR.
  Beamformer output is linear → treated as natural signal. Follow-up: intelligibility-guided OA
  (arXiv:2602.20967) picks α per utterance.
- **Wind:** diffusion stochastic regeneration with a non-additive membrane/clipping model (Lemercier et al.,
  arXiv:2306.12867); low-complexity WindNetLite (arXiv:2507.01821); **DeWinder** (CMU, Interspeech 2024,
  arXiv:2409.06137) fuses an ultrasonic airflow sensor — plausible on a fixed drive-thru post.
- **Blind separation:** AuxIVA (Ono, WASPAA 2011; `pyroomacoustics.bss.auxiva`); FastMNMF / α-AR-FastMNMF
  (Fontaine et al., Interspeech 2021, works as an ASR front-end); **H-GTCRN** = IVA coarse estimate + tiny
  dual-channel GTCRN for low SNR (Interspeech 2025).
- **Dereverberation:** WPE (`pip install nara_wpe`) for canopy reflections.
- **Echo (essential for barge-in / full duplex):** Microsoft AEC Challenge (github.com/microsoft/AEC-Challenge,
  scores Word Accuracy); DeepVQE (joint AEC + NS + dereverb); production pattern = linear adaptive filter + neural
  residual-echo suppressor.
- **Generative SE (use with caution for ASR — can hallucinate phonemes):** SGMSE+ (github.com/sp-uhh/sgmse),
  SELM (arXiv:2312.09747), GenSE (ICLR 2025, arXiv:2502.02942).
- **Single-channel separation / extraction:** Conv-TasNet (arXiv:1809.07454), SpeakerBeam, VoiceFilter
  (arXiv:1810.04826). Idea: use the customer's first utterance as enrollment to suppress passengers.
- **Untested idea (EEG-inspired):** an idling engine is a *peaky* harmonic source — run SSD-style GED to find the
  engine component and project it out (speech is broadband, ~4 Hz syllable-modulated, so it survives).

**Repos:** DeepFilterNet (Rikorose/DeepFilterNet, RTF 0.19 on one CPU core), GTCRN (Xiaobin-Rong/gtcrn, ~24K
params), NBSS/SpatialNet (Audio-WestlakeU/NBSS, multichannel, moving speakers), ClearerVoice-Studio
(modelscope), ESPnet-SE++ (enhancement ↔ ASR integration), Asteroid, SpeechBrain, pyroomacoustics,
microsoft/DNS-Challenge (noise + RIR data; warns synthetic results degrade on real recordings).

### 3.2 Turn-taking under noise
- Cekura Turn Bench: realtime models' end-of-turn accuracy drops in heavy noise (one model 97% → 55% at
  pink noise 10 dB below voice); steady noise lowers end-of-turn, transients cause false barge-in.
- Voice Activity Projection (VAP; Ekstedt & Skantze 2022; real-time: arXiv:2401.04868) predicts the next ~2 s of
  voice activity; background noise severely hurts it unless trained with noise; noise-robust on-device VAP was
  field-tested in a shopping mall (2025).
- **Decagon "Bayesian VAD":** replace "single silent frame + fixed timeout" with a **cumulative hazard over
  silence evidence**; reported +43% turn-boundary precision, −42% broken turns.
- Open baseline: **Daily Smart Turn v3.x** (noise-robustness improvements; integrates with Pipecat).

### 3.3 Streaming STT architecture
- **Cache-aware streaming FastConformer** (NVIDIA, arXiv:2312.17279; NeMo): caches encoder activations
  (no overlapping chunks), consistent train/infer context, multi-latency training; production "Nemotron Speech
  ASR" supports runtime latency modes **80 / 160 / 560 / 1120 ms**. Hybrid CTC/RNNT decoders.
- **Transducer (TDT/RNN-T) over attention decoders:** monotonic alignment → no hallucinated sentences in
  silence/noise; native streaming; TDT skips blank frames → fast.
- **Two-pass:** streaming pass for partials/barge-in; full-context rescoring at endpoint.
- **Biasing:** TurboBias (NVIDIA, arXiv:2508.07014, GPU phrase-boosting tree, works for CTC/RNNT/AED, in NeMo);
  streaming CTC word-spotting biasing (arXiv:2605.18222); deep-biasing adapter (cross-attention over menu list).
- **Kyutai Delayed Streams Modeling** (arXiv:2509.08753; github.com/kyutai-labs/delayed-streams-modeling):
  decoder-only over aligned text/audio streams; delay text → ASR, delay audio → TTS; built-in "user is done"
  probability; 400 streams/H100; 0.5 s delay (1B) — a strong comparison point.
- **RL for ASR:** GRPO for ASR (Amazon, arXiv:2509.01939: up to 18.4% rel. WER, fewer hallucinations, better
  domain adaptation, rule-based rewards); MWER training (arXiv:1712.01818); GRPO for LLM-TTS with ASR rewards
  (arXiv:2509.18798).
- **N-best LLM correction:** HyPoradise (NeurIPS 2023, arXiv:2309.15701).

### 3.4 Streaming TTS
- **CosyVoice 2** (arXiv:2412.10117; FunAudioLLM/CosyVoice): LLM (Qwen2.5-0.5B) → FSQ speech tokens →
  **chunk-aware causal flow matching** → HiFi-GAN; streaming is ~lossless vs offline.
- **Kyutai DSM-TTS:** starts speaking while the LLM is still streaming text.
- **Kokoro-82M** (Apache-2.0): tiny, non-autoregressive, sentence-at-a-time; fine for short replies/fixed phrases.
- Idea: verify **intelligibility of the agent's own voice through the outdoor speaker** by passing TTS output
  through `dta/audio/augment.py` and back into our ASR.

### 3.5 S2S vs cascaded vs hybrid
- Open full-duplex S2S: **NVIDIA PersonaPlex-7B** (MIT weights, full duplex, persona prompts, built on Moshi),
  **NemotronLabs VoiceChat ~11B** (first open full-duplex model with tool calling; **research-only license**),
  **Kyutai Moshi**. Open S2S still trails proprietary models on reasoning.
- MTR-DuplexBench (arXiv:2511.10262): end-to-end full-duplex less meaningful than cascaded; cascaded hurt by latency.
- IWSDS 2026: E2E ~200–300 ms but context drift in task-oriented dialogue; modular 2–5 s but coherent.
- **RelayS2S** (arXiv:2603.23346): fast duplex S2S drafts a short prefix → TTS immediately; slow cascaded path
  produces the substance; P90 onset 81 ms vs 1,091 ms cascaded, 99% of cascaded quality.
- **Decision:** cascaded for order accuracy + S2S/canned fast path for instant acknowledgement. Never let S2S
  state prices; audit anything it says (`dta/agent/s2s.py: audit_spoken`).

---

## 4. Target architecture

```
STORE EDGE (CPU / Jetson)                                   GPU (regional/cloud)
─────────────────────────────────────────────               ─────────────────────────────────
mics ─► AEC (NLMS + neural residual) ─► WPE (opt)
     ─► GEV/MVDR beamformer (recursive covariance)
     ─► light denoiser (DeepFilterNet/GTCRN) + Observation Adding   [A/B in harness]
     ─► Smart Turn / end-of-turn head (ONNX, CPU)  ── audio ──►  Streaming ASR: cache-aware FastConformer-TDT
     ─► Pipecat agent (barge-in, orchestration)                   + menu phrase boosting (Triton seq. batcher / NeMo WS)
         │   ◄── transcripts + EOT events ───────────────────     
         │   FAST PATH: canned / tiny ack ("Got it—") → Kokoro
         │   SLOW PATH: ──────────────────────────────────────►  vLLM: Qwen2.5-1.5B/3B (+LoRA extractor),
         │                                                        prefix caching on menu system prompt
         │   ◄── JSON actions ─── validated by dta/core/order.py
         │   readback/total = deterministic text ────────────►  Streaming TTS: CosyVoice 2 / Kokoro
         └── events ─► dta/eval/analytics.py ─► finetune queue ─► dta/adapt (LoRA → gate → registry)
```

### Latency budget (targets to MEASURE, not published numbers)
| Stage | Target |
|---|---|
| Front-end (AEC + beamform + OA) | 10–30 ms |
| ASR chunk | 80–160 ms |
| End-of-turn commit after speech ends | 200–300 ms |
| Fast-path acknowledgement audio | < 300 ms after EOT |
| LLM TTFT (prefix-cached) | 100–200 ms |
| TTS time-to-first-audio | 100–200 ms |
| **Voice-to-voice to substantive audio** | **≈ 500–800 ms p50** |

---

## 5. Open-source model choices

| Layer | Primary | Alternatives / comparisons |
|---|---|---|
| Orchestration | Pipecat | — |
| STT (streaming) | NVIDIA cache-aware FastConformer (Nemotron Speech ASR / Parakeet streaming, NeMo) | Parakeet-TDT-0.6B-v2, Qwen3-ASR, Canary, Kyutai STT, Whisper-small/turbo (+LoRA, experiment only) |
| End-of-turn | Smart Turn v3 + hazard commit | VAP; own EOT head on the ASR encoder |
| LLM | Qwen2.5-1.5B/3B-Instruct on vLLM (+ LoRA/GRPO extractor) | Llama-3.2-3B |
| TTS | Kokoro-82M → CosyVoice 2 | Kyutai DSM-TTS, Orpheus-3B (vLLM), Fish Speech |
| S2S (experiment) | PersonaPlex-7B | Nemotron VoiceChat (research license), Moshi |
| Front-end | in-repo GEV/MVDR/AEC | DeepFilterNet, GTCRN, nara_wpe, pyroomacoustics AuxIVA |
| Data | in-repo datagen + augment | DNS-Challenge noise/RIR, MUSAN, DEMAND, WHAM! |
| Baseline to beat | Deepgram Nova-3 (+ keyterms) and Flux, same test set (if API credits) | — |

**Serving facts that matter:**
- Inference type decides the optimisation: autoregressive (Whisper decoder, CosyVoice LLM, Orpheus, S2S) →
  vLLM-style continuous batching / paged KV / speculative decoding; non-autoregressive (Parakeet encoder,
  Kokoro) → dynamic batching + TensorRT/ONNX + FP16.
- **Streaming ASR is stateful** (per-stream encoder cache) → Triton **sequence batcher** with correlation IDs,
  or NVIDIA Riva, or a simple NeMo WebSocket server as fallback.
- vLLM **automatic prefix caching** for the constant menu system prompt.
- Measure **time-to-first-audio** for TTS, not total synthesis time.

---

## 6. Current repo state (as of Nov 12, 2026)

Install: `pip install -e .[dev]` (CPU) — GPU extras: `pip install -e .[gpu]` or `requirements-gpu.txt`.

```
configs/menu.json                 fictional "Sunset Grill" menu (12 items, sizes, modifiers, upcharges)
dta/core/menu.py                  Menu/MenuItem; keyterms(); price_line()
dta/core/order.py                 Action, Order state machine, validate/apply, missing_slots, canonical, readback
dta/audio/augment.py              engine/wind/babble synth, RIR, mix_at_snr, speaker-box channel, drive_thru()
dta/audio/frontend.py             NLMS AEC, GCC-PHAT delay-and-sum, energy VAD, silero loader
dta/audio/beamform.py             GEV (+phase fix, BAN) and Souden MVDR, STFT utils, VAD masks   [NEW]
dta/asr/grounding.py              MenuGrounder: phonetic+fuzzy snap to menu terms (with guards)
dta/asr/simulate.py               SNR-scaled simulated ASR errors (CPU testing ONLY)
dta/asr/backends.py               WhisperASR (LoRA, prompt biasing), NemoASR
dta/nlu/datagen.py                synthetic orders (fillers, corrections, cancellations, off-menu) + SFT records
dta/nlu/extractor.py              RuleExtractor (baseline/fallback), LLMExtractor (vLLM, falls back on error)
dta/agent/ordering.py             OrderingAgent: grounding→extract→validate→reply; 2-strike handoff; events
dta/agent/pos.py                  POSAdapter, MockPOS, idempotency keys, stock checks
dta/agent/s2s.py                  S2S hybrid design, backend interfaces (STUBS), tool-call→Action, audit_spoken
dta/eval/metrics.py               WER, MEER, item P/R/F1, field accuracy, Scoreboard (by SNR / tag)
dta/eval/analytics.py             rollups (no_handoff_rate, misheard terms, reasons, by lane), finetune queue
dta/rl/rewards.py                 asr_reward (entity-weighted), extractor_reward (outcome-based), reply_reward, TRL wrappers
dta/rl/grpo_asr.py                explicit GRPO loop for Whisper (group advantages, masks, clipped PG + k3 KL)
dta/adapt/gate.py                 promotion gate (no slice regression), append-only registry, active_adapter
scripts/data/synth_audio.py       Kokoro TTS + drive-thru acoustics → manifests (held-out test voices)
scripts/train/train_asr_lora.py   Whisper LoRA SFT
scripts/train/train_extractor_sft.py  Qwen LoRA SFT on clean + noisy-grounded transcripts
scripts/train/grpo_asr.py         GRPO stage 2 for Whisper (SFT adapter → reference)
scripts/train/grpo_extractor.py   TRL GRPO for the extractor (reward = real order state machine)
scripts/eval/run_cpu_demo.py      CPU end-to-end (simulated ASR) + analytics + front-end checks
scripts/eval/run_asr_eval.py      real ASR eval on audio manifests (Whisper/NeMo, keyterms, adapter, rule/llm)
scripts/eval/beamformer_demo.py   GEV vs MVDR vs delay-and-sum on 4-mic scene with directional engine   [NEW]
scripts/pipeline/adapt.py         self-service loop: synth → train → eval → gate → registry
tests/test_core.py, tests/test_rl.py   25 tests, all passing on CPU

# added Nov 12, 2026
dta/pipeline/config.py            layer/parameter config: DEFAULTS + YAML + --set overrides, unknown keys = error
dta/pipeline/stages.py            FrontEnd (aec -> spatial -> denoise+OA), ModelCache, build_asr
dta/pipeline/inference.py         DriveThruPipeline: run/run_file/run_batch/session -> transcript, order, reply, timings
configs/pipeline.yaml             deployable default config;  configs/frontend_compare.yaml = compared methods as configs
scripts/infer.py                  inference CLI (--audio, --far, --set k=v, --print-config, --json)
dta/audio/aec.py                  PBFDAF (Speex MDF / AEC3-style) + residual echo suppressor + ERLE
dta/audio/enhance.py              Observation Adding, SI-SDR, Iwamoto noise/artifact decomposition (SAR)
dta/audio/neural_se.py            DeepFilterNet3, Conv-TasNet (Asteroid) loaders; BSRNN excluded (checkpoint broken)
dta/asr/backends.py               + ParakeetASR (Parakeet-TDT-0.6B-v2 via onnx-asr, GPU, no NeMo) + batched transcribe()
scripts/eval/frontend_compare.py  front-end comparison scored by ASR; resumable; --samples writes listening clips
tests/test_enhance_aec.py, tests/test_pipeline.py   -> 38 tests total
dta/realtime/streaming_frontend.py  chunked AEC (PBFDAF class) + streaming MVDR (recursive covariance, DFN mask)
dta/realtime/turn.py              end-of-turn: hazard over silence + semantic cues; phrase_end/eager_eot/eot events (T4)
dta/realtime/tts.py               TTS text front-end (prices/qty to words), clause-wise Kokoro, phrase cache
dta/realtime/agent.py             full-duplex VoiceAgent: per-chunk step, phrase-wise STT, speculative reply, ack, barge-in
scripts/simulate_lane.py          multi-turn lane simulator (agent echo looped back), baseline vs semantic, latency report
tests/test_realtime.py            -> 46 tests total
```
Microservices (added Nov 12 night): dta/services/{tool_server,prompt_server,agent_server,clients}.py,
configs/prompts/drive_thru.yaml, scripts/run_services.py, live_agent.py --remote, tests/test_services.py (57 tests total).
LLM = Qwen2.5-1.5B via HF generate: ~6 tok/s on the laptop GPU -> 7-11 s per LLM turn -> policy rules_first;
ASR on CPU (all-GPU spilled VRAM). Open gap: TTS not streamed per clause in live mode; speculation not threaded.
Lane results (results/realtime_lane.md): substantive reply p50 1347 ms vs 2314 ms fixed-timeout; order exact 70% vs 60%;
end-of-turn wait dominates latency; STT fully hidden by phrase-wise decoding; ~8 false barge-ins per 10 conversations.
Env (Windows): `.venv` = Python 3.11 via uv; torch 2.7.1+cu126; **onnxruntime-gpu pinned to 1.22.0** (1.31 wants CUDA 13).
Kokoro runs on CPU on purpose (it stalled sharing the GPU).

### Verified results (CPU, synthetic)
Menu grounding, simulated ASR errors, 400 orders × 4 SNRs:

| SNR | MEER no-grounding → grounding | Order exact match no-grounding → grounding |
|---|---|---|
| 20 dB | 7.7% → 3.8% | 69.5% → 83.5% |
| 10 dB | 17.7% → 9.3% | 42.5% → 61.5% |
| 5 dB | 30.2% → 13.6% | 22.8% → 48.5% |
| 0 dB | 49.6% → 23.4% | 10.0% → 30.0% |

Beamforming (4 mics, 5 cm spacing, speech at +10°, engine at −60°, plus uncorrelated wind), output SNR:

| Engine SIR in | Mic 0 | Delay-and-sum | GEV (VAD masks) | MVDR (VAD masks) | GEV (oracle) | MVDR (oracle) |
|---|---|---|---|---|---|---|
| +5 dB | 1.8 | 2.7 | 9.9 | 11.1 | 11.2 | 12.9 |
| 0 dB | −2.5 | −2.1 | 7.8 | 9.6 | 10.7 | 12.3 |
| −5 dB | −7.2 | −7.1 | 4.4 | 6.8 | 9.7 | 11.1 |
| −10 dB | −12.1 | −12.0 | 1.0 | 2.1 | 8.2 | 10.4 |

Front-end checks: NLMS AEC ERLE 16.3 dB; 4-mic delay-and-sum +5.6 dB on uncorrelated noise; VAD endpoints within
20 ms of truth in engine noise.

### Bugs the harness caught (keep the regression tests)
1. Grounder deleted quantities (`a medium` → `medium`). 2. Grounder snapped `piece` (from "6 piece") → `4 piece`.
3. Analytics "containment" read 100% while orders were wrong → renamed `no_handoff_rate` (needs calibration
against eval + POS remake logs). 4. Extractor read "4 piece" as quantity 4.

### Known gaps / honesty notes
- **All audio is synthetic.** TTS voices + simulated noise ≠ real customers. First thing with real data: replace
  the test set.
- `RuleExtractor` ≈100% on clean synthetic text is **in-distribution** (shared templates) — a floor, not evidence.
- **GPU scripts compiled but never executed** (model downloads blocked in the build environment). Expect small
  library-version fixes (transformers/TRL/NeMo APIs).
- `grpo_asr.py` core loop not yet smoke-tested (torch is installable; tiny random Whisper test pending — T1).
- S2S backends are interface stubs; PersonaPlex wire protocol must be taken from its repo, not guessed.
- GEV currently estimates covariance per utterance → must become recursive/online for streaming (T5).
- README still describes the pre-restructure layout in places → update (T10).

---

## 7. Conventions

- Python ≥ 3.10, package `dta`, absolute imports (`from dta.core.order import Order`). No `sys.path` hacks.
- Every new module gets a test in `tests/`. CPU-testable logic must not import torch at module import time.
- Order state is the source of truth; nothing writes prices except `Menu.price_line`.
- Every metric is reported **per SNR bucket and per behaviour tag** via `Scoreboard`.
- Simulated results must be labelled "simulated" in any README/report table.
- Keep the edge-side code (front-end, turn detection) streaming: frame-in/frame-out, bounded memory.
- Prefer small, verified steps; don't add frameworks the task doesn't need ("resist entropy").

---

## 8. Metrics (definitions)

- **WER**, **MEER** (fraction of menu terms in reference missing from hypothesis), **order exact match**,
  item P/R/F1 (precision weighted — adding an unordered item is worse than missing one), qty/modifier accuracy.
- **Containment (true)** = order exact AND no handoff. **no_handoff_rate** = what production can observe.
- **End-of-turn:** F1 of turn-end detection, commit latency after true end, broken-turn rate, false barge-in rate.
- **Latency:** per stage + voice-to-voice (customer silence → first agent audio), p50/p95, at 1/8/32 lanes.
- **S2S:** audit violations per 100 turns (stated prices, off-menu mentions, unordered confirmations).

---

## 9. Build tasks (do in order; stop at Thursday night)

### T1 — Smoke-test the GRPO ASR loop on CPU  *(30 min)*
Create `tests/test_grpo_smoke.py`: build a tiny random `WhisperForConditionalGeneration` from `WhisperConfig`
(no download), fake features, a dummy reward, run one `grpo_step`. Skip if torch missing.
**Accept:** finite loss/KL, `frac_zero_adv_groups` computed, test passes or skips cleanly.

### T2 — GPU box bring-up  *(1 h)*
On a rented L4/A10/H100: `pip install -e .[gpu]`, NeMo, Pipecat, vLLM. Run `scripts/data/synth_audio.py --n 2000`.
**Accept:** manifests exist; 5 clips per SNR listened to / spot-checked.

### T3 — Real ASR baselines  *(1–2 h)*
`run_asr_eval.py` for: Whisper-small, Whisper + `--keyterms`, NeMo streaming FastConformer / Parakeet-TDT,
(optional) Deepgram Nova-3 + keyterms via API on the same manifest.
**Accept:** `results/asr_eval_*.json` per model with by-SNR WER, MEER, exact match, latency.

### T4 — End-of-turn layer  *(2 h)*
Add `dta/turn/` with: (a) Smart Turn wrapper (ONNX/CPU), (b) hazard-based commit rule over per-frame
P(speech-ended) with configurable threshold, (c) eval: synthesize orders with mid-order pauses ("…and uh,
[1.2 s pause] a large horchata") + noise; label true turn ends.
**Accept:** end-of-turn F1, commit latency, broken-turn rate, false barge-in rate by SNR, for silence-timeout vs
Smart Turn vs Smart Turn+hazard. Tests for the hazard rule.

### T5 — Streaming front-end  *(2 h)*
Make GEV/MVDR online: recursive (exponentially weighted) covariance, per-frame weights; add Observation Adding
(`y = (1-α)·enh + α·noisy`, α grid-searched per SNR in the harness); optional DeepFilterNet stage behind a flag.
**Accept:** online GEV within ~1 dB of batch GEV on `beamformer_demo.py`; OA α sweep table showing effect on
MEER/exact match (not just SNR).

### T6 — Pipecat pipeline  *(2–3 h)*
`app/pipeline.py`: transport (local mic/WebRTC or file replay) → front-end → STT service (NeMo streaming) →
turn detection → `OrderingAgent` (grounding + extractor + order state) → TTS (Kokoro). Fast path: canned
acknowledgement on eager end-of-turn. File-replay mode for deterministic eval.
**Accept:** a drive-thru order from a `.wav` produces a correct order JSON + spoken readback; per-stage timestamps logged.

### T7 — Serving layer + load test  *(2 h)*
`deploy/docker-compose.yml` with `asr` (NeMo WS or Triton sequence batcher), `llm` (vLLM, prefix caching, AWQ/FP8),
`tts`, `agent`. `scripts/eval/load_test.py` drives N concurrent replayed lanes (1/8/32).
**Accept:** table of per-stage and voice-to-voice p50/p95 per concurrency; TTFT with prefix caching on vs off.

### T8 — Full ablation table  *(1 h)*
Rows: base ASR → +keyterms → +LoRA → +grounding → +LLM extractor → +front-end(OA) ; columns by SNR.
**Accept:** `results/ablation.md` generated by a script, labelled synthetic.

### T9 — Optional (only if ahead)
Whisper LoRA + GRPO (`train_asr_lora.py` → `grpo_asr.py`); extractor SFT → GRPO; CosyVoice 2 streaming TTS;
PersonaPlex comparison with `audit_spoken`; TTS-intelligibility-through-speaker test; SSD engine-nulling experiment;
first-utterance speaker enrollment.

### T10 — Docs  *(30 min, mandatory)*
Update `README.md` to the current layout and real results; keep "Honest limitations"; add the two headline tables.

---

## 10. Interview framing (for the human, not for code)

- One-liner: "Outdoor noise breaks turn-taking before transcription, so I fused end-of-turn detection into a
  streaming transducer and trained both on drive-thru noise; a linear beamforming front-end and a menu-grounded
  order state machine wrap it, and every stage is measured by SNR. S2S is a fast path; order accuracy comes from
  the cascaded path."
- "GEV beamforming is SSD for microphones" (ECE/EEG background → hardware focus area).
- AI vs judgment: AI generated data and scaffolding; the human chose MEER over WER, the noise conditions, the
  promotion gate, Observation Adding, and the rule that S2S never states prices.
- Ask, don't assert, about Deepgram internals (keyterm mechanism, Flux EOT tuning for menu-board pauses, real vs
  synthetic drive-thru data after OfOne).
- Gaps to own: synthetic audio; acoustic ASR experience; Kotlin.

---

## 11. References (all public)

Deepgram: deepgram.com/blog/introducing-nova-3-speech-to-text-api · deepgram.com/learn/introducing-flux-multilingual ·
developers.deepgram.com/docs/models-overview · deepgram.com/learn/introducing-aura-2-enterprise-text-to-speech ·
businesswire.com (Series C + OfOne, 2026-01-13) · patents.justia.com/assignee/deepgram-inc ·
agora.io blog "From Dark Matter to Voice AI" · coval.dev Flux CEO interview ·
twilio.com "How to Handle Background Noise When Using Conversation Relay".

Papers: SSD (Nikulin 2011) · nn-GEV (Heymann 2016) · BEAMNET (2017) · How Bad Are Artifacts (2201.06685) ·
IG-OA (2602.20967) · Wind SGMSE regeneration (2306.12867) · WindNetLite (2507.01821) · DeWinder (2409.06137) ·
AuxIVA (Ono 2011) · α-AR-FastMNMF (2021) · H-GTCRN (2505.19597) · Conv-TasNet (1809.07454) · VoiceFilter
(1810.04826) · SpeakerBeam (JSTSP 2019) · SGMSE+ (TASLP 2023) · SELM (2312.09747) · GenSE (2502.02942) ·
AEC Challenge (2309.12553) · cache-aware FastConformer (2312.17279) · TDT (2304.06795) · Fast Conformer
(2305.05084) · TurboBias (2508.07014) · streaming CTC-WS biasing (2605.18222) · Whisper (2212.04356) ·
SpecAugment (1904.08779) · DSM (2509.08753) · VAP real-time (2401.04868) · GRPO-ASR (2509.01939) ·
DeepSeekMath/GRPO (2402.03300) · MWER (1712.01818) · GRPO-TTS (2509.18798) · HyPoradise (2309.15701) ·
CosyVoice 2 (2412.10117) · MTR-DuplexBench (2511.10262) · RelayS2S (2603.23346) · Noise-robust overview
(Li et al., TASLP 2014) · Deep robust ASR overview (1705.10874).

Repos: NVIDIA/NeMo · pipecat-ai/pipecat · pipecat-ai/smart-turn · Rikorose/DeepFilterNet · Xiaobin-Rong/gtcrn ·
Audio-WestlakeU/NBSS · fgnt/nn-gev · fgnt/nara_wpe · LCAV/pyroomacoustics · modelscope/ClearerVoice-Studio ·
espnet/espnet · asteroid-team/asteroid · speechbrain/speechbrain · microsoft/DNS-Challenge ·
microsoft/AEC-Challenge · sp-uhh/sgmse · kyutai-labs/delayed-streams-modeling · FunAudioLLM/CosyVoice ·
NVIDIA/personaplex · vllm-project/vllm · huggingface/trl.

> Verify arXiv IDs and repo paths before citing externally; a few were recalled rather than looked up
> (Whisper, SpecAugment, MWER, Conformer/Fast Conformer, TDT, pipecat-ai/smart-turn repo path).
