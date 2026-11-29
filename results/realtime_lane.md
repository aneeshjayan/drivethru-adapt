# Streaming voice agent: full-duplex lane simulation (SYNTHETIC audio)

10 conversations per mode, 4-mic post, SNR 5 dB, agent echo SER -6 dB. One lane; every model call timed on this laptop (RTX 3000 GPU: Parakeet STT, DeepFilterNet mask; CPU: Kokoro TTS, Silero VAD). Latencies are from the end of the customer's speech.

| mode | turns answered | broken turns | order exact | voice-to-voice p50 / p95 (ms) | to substantive reply p50 / p95 | end-of-turn wait p50 | speculative used | ack used | false barge-in | barge-in stop p50 (ms) |
|---|---|---|---|---|---|---|---|---|---|---|
| baseline | 13/23 | 11 | 60% | 939 / 1038 | 2314 / 2413 | 939 | 0% | 100% | 7 | 544 |
| semantic | 16/23 | 11 | 70% | 955 / 1263 | 1347 / 2520 | 789 | 94% | 44% | 8 | 629 |

## Where the time goes (median per answered turn, ms)

| mode | end-of-turn wait | STT still running after commit | agent | TTS first clause (uncached) | voice-to-voice |
|---|---|---|---|---|---|
| baseline | 939 | 0 | 1.2 | 510 | 939 |
| semantic | 789 | 0 | 0.9 | 439 | 955 |

## Per-chunk streaming cost (160 ms chunks)

front-end (AEC + streaming MVDR with DFN mask): median 62 ms, p95 103 ms; VAD: median 3.5 ms. Both must stay under 160 ms per chunk for real time.

## Turns with a menu-board pause

- baseline: 1 of 1 cut off mid-order
- semantic: 1 of 1 cut off mid-order