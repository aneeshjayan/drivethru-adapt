# Front-end comparison (SYNTHETIC: Kokoro TTS speech + image-source room simulation)

ASR = parakeet (nemo-parakeet-tdt-0.6b-v2), no prompt / no fine-tuning. MEER on the raw transcript; order exact match via OrderingAgent (grounding + rule extractor). SNR/SAR = Iwamoto decomposition (single-channel methods only; linear beamformers add no artifacts by construction). RTF = front-end time / audio length on this machine (neural models on GPU).

## noise: WER (lower is better)

| method | 10dB | 5dB | 0dB | -5dB | mean |
|---|---|---|---|---|---|
| raw (mic 0) | 0.126 | 0.162 | 0.222 | 0.474 | 0.246 |
| delay-and-sum (4 mic) | 0.135 | 0.151 | 0.161 | 0.283 | 0.182 |
| MVDR, oracle-VAD mask | 0.132 | 0.133 | 0.136 | 0.243 | 0.161 |
| GEV, DFN mask | 0.128 | 0.135 | 0.168 | 0.390 | 0.205 |
| MVDR, DFN mask | 0.121 | 0.147 | 0.141 | 0.232 | 0.160 |
| DeepFilterNet | 0.155 | 0.218 | 0.405 | 0.740 | 0.379 |
| DeepFilterNet + OA 0.2 | 0.151 | 0.151 | 0.251 | 0.518 | 0.268 |
| DeepFilterNet + OA 0.4 | 0.149 | 0.150 | 0.220 | 0.473 | 0.248 |
| DeepFilterNet, atten limit 12 dB | 0.155 | 0.146 | 0.219 | 0.465 | 0.246 |
| Conv-TasNet | 0.146 | 0.205 | 0.444 | 0.733 | 0.382 |
| Conv-TasNet + OA 0.4 | 0.129 | 0.153 | 0.249 | 0.560 | 0.273 |
| MVDR(DFN mask) -> DFN -> OA 0.4 | 0.125 | 0.150 | 0.141 | 0.254 | 0.167 |

## noise: MEER: menu terms missed (lower is better)

| method | 10dB | 5dB | 0dB | -5dB | mean |
|---|---|---|---|---|---|
| raw (mic 0) | 0.203 | 0.218 | 0.299 | 0.542 | 0.316 |
| delay-and-sum (4 mic) | 0.203 | 0.202 | 0.241 | 0.395 | 0.260 |
| MVDR, oracle-VAD mask | 0.209 | 0.188 | 0.212 | 0.336 | 0.236 |
| GEV, DFN mask | 0.210 | 0.249 | 0.239 | 0.481 | 0.295 |
| MVDR, DFN mask | 0.209 | 0.202 | 0.196 | 0.309 | 0.229 |
| DeepFilterNet | 0.233 | 0.339 | 0.504 | 0.779 | 0.464 |
| DeepFilterNet + OA 0.2 | 0.233 | 0.238 | 0.378 | 0.584 | 0.358 |
| DeepFilterNet + OA 0.4 | 0.224 | 0.218 | 0.330 | 0.579 | 0.338 |
| DeepFilterNet, atten limit 12 dB | 0.220 | 0.223 | 0.346 | 0.571 | 0.340 |
| Conv-TasNet | 0.204 | 0.299 | 0.504 | 0.751 | 0.439 |
| Conv-TasNet + OA 0.4 | 0.197 | 0.222 | 0.318 | 0.620 | 0.339 |
| MVDR(DFN mask) -> DFN -> OA 0.4 | 0.220 | 0.238 | 0.207 | 0.344 | 0.252 |

## noise: Order exact match (higher is better)

| method | 10dB | 5dB | 0dB | -5dB | mean |
|---|---|---|---|---|---|
| raw (mic 0) | 0.900 | 0.833 | 0.533 | 0.267 | 0.633 |
| delay-and-sum (4 mic) | 0.900 | 0.867 | 0.633 | 0.367 | 0.692 |
| MVDR, oracle-VAD mask | 0.933 | 0.900 | 0.800 | 0.467 | 0.775 |
| GEV, DFN mask | 0.900 | 0.767 | 0.667 | 0.333 | 0.667 |
| MVDR, DFN mask | 0.933 | 0.900 | 0.800 | 0.600 | 0.808 |
| DeepFilterNet | 0.800 | 0.567 | 0.267 | 0.000 | 0.408 |
| DeepFilterNet + OA 0.2 | 0.867 | 0.733 | 0.333 | 0.233 | 0.542 |
| DeepFilterNet + OA 0.4 | 0.867 | 0.767 | 0.467 | 0.367 | 0.617 |
| DeepFilterNet, atten limit 12 dB | 0.867 | 0.767 | 0.433 | 0.333 | 0.600 |
| Conv-TasNet | 0.833 | 0.633 | 0.233 | 0.100 | 0.450 |
| Conv-TasNet + OA 0.4 | 0.900 | 0.867 | 0.500 | 0.267 | 0.633 |
| MVDR(DFN mask) -> DFN -> OA 0.4 | 0.900 | 0.767 | 0.667 | 0.600 | 0.733 |

## noise: signal metrics (mean over conditions)

| method | SI-SDR dB | residual-noise SNR dB | SAR dB | item precision | ERLE dB | RTF |
|---|---|---|---|---|---|---|
| raw (mic 0) | -0.22 | -0.22 | none (>60) | 0.83 | - | 0.000 |
| delay-and-sum (4 mic) | 3.35 | - | - | 0.91 | - | 0.013 |
| MVDR, oracle-VAD mask | 5.00 | - | - | 0.93 | - | 0.023 |
| GEV, DFN mask | -0.95 | - | - | 0.89 | - | 0.070 |
| MVDR, DFN mask | 5.06 | - | - | 0.93 | - | 0.081 |
| DeepFilterNet | 6.53 | 17.47 | 7.90 | 0.68 | - | 0.042 |
| DeepFilterNet + OA 0.2 | 6.24 | 9.76 | 10.54 | 0.78 | - | 0.042 |
| DeepFilterNet + OA 0.4 | 4.72 | 5.85 | 13.98 | 0.82 | - | 0.043 |
| DeepFilterNet, atten limit 12 dB | 5.21 | 6.90 | 13.00 | 0.81 | - | 0.044 |
| Conv-TasNet | 7.24 | 17.14 | 8.73 | 0.67 | - | 0.091 |
| Conv-TasNet + OA 0.4 | 4.87 | 5.78 | 14.87 | 0.80 | - | 0.091 |
| MVDR(DFN mask) -> DFN -> OA 0.4 | 8.24 | - | - | 0.92 | - | 0.098 |

## echo: WER (lower is better)

| method | SER-6dB_SNR10dB | mean |
|---|---|---|
| raw (mic 0) | 1.064 | 1.064 |
| NLMS (1024 taps) | 0.713 | 0.713 |
| PBFDAF (MDF-style) | 0.779 | 0.779 |
| PBFDAF + RES | 0.495 | 0.495 |
| DeepFilterNet only (no AEC) | 1.008 | 1.008 |
| PBFDAF + RES + DFN + OA 0.4 | 0.371 | 0.371 |

## echo: MEER: menu terms missed (lower is better)

| method | SER-6dB_SNR10dB | mean |
|---|---|---|
| raw (mic 0) | 0.767 | 0.767 |
| NLMS (1024 taps) | 0.354 | 0.354 |
| PBFDAF (MDF-style) | 0.437 | 0.437 |
| PBFDAF + RES | 0.405 | 0.405 |
| DeepFilterNet only (no AEC) | 0.546 | 0.546 |
| PBFDAF + RES + DFN + OA 0.4 | 0.341 | 0.341 |

## echo: Order exact match (higher is better)

| method | SER-6dB_SNR10dB | mean |
|---|---|---|
| raw (mic 0) | 0.033 | 0.033 |
| NLMS (1024 taps) | 0.200 | 0.200 |
| PBFDAF (MDF-style) | 0.100 | 0.100 |
| PBFDAF + RES | 0.533 | 0.533 |
| DeepFilterNet only (no AEC) | 0.033 | 0.033 |
| PBFDAF + RES + DFN + OA 0.4 | 0.600 | 0.600 |

## echo: signal metrics (mean over conditions)

| method | SI-SDR dB | residual-noise SNR dB | SAR dB | item precision | ERLE dB | RTF |
|---|---|---|---|---|---|---|
| raw (mic 0) | -9.49 | -9.48 | none (>60) | 0.25 | 0.00 | 0.000 |
| NLMS (1024 taps) | 0.49 | 7.90 | 2.40 | 0.63 | 13.40 | 0.345 |
| PBFDAF (MDF-style) | -0.08 | 4.90 | 2.87 | 0.54 | 8.59 | 0.008 |
| PBFDAF + RES | 3.36 | 11.18 | 4.58 | 0.74 | 15.12 | 0.013 |
| DeepFilterNet only (no AEC) | -12.12 | -11.76 | 13.36 | 0.36 | 1.04 | 0.038 |
| PBFDAF + RES + DFN + OA 0.4 | 4.83 | 13.19 | 6.12 | 0.79 | 17.73 | 0.048 |
