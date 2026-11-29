# DriveThru-Adapt CPU run
_ASR errors are SIMULATED (dta/asr_sim.py). Use scripts/run_asr_eval.py for real models on audio._

### no_grounding - by SNR
| bucket | n | wer | meer | order_exact_match | item_f1 | containment | latency_p95_ms |
|---|---|---|---|---|---|---|---|
| 0dB | 50 | 0.2758 | 0.4754 | 0.12 | 0.483 | 0.12 | 0.22 |
| 10dB | 50 | 0.096 | 0.1463 | 0.44 | 0.7932 | 0.44 | 0.32 |
| 20dB | 50 | 0.038 | 0.0622 | 0.72 | 0.9571 | 0.72 | 0.43 |
| 5dB | 50 | 0.1903 | 0.3194 | 0.14 | 0.6299 | 0.14 | 0.27 |

### no_grounding - by behaviour
| bucket | n | wer | meer | order_exact_match | item_f1 | containment | latency_p95_ms |
|---|---|---|---|---|---|---|---|
| cancellation | 28 | 0.152 | 0.2395 | 0.1786 | 0.669 | 0.1786 | 0.42 |
| correction | 92 | 0.1464 | 0.2002 | 0.3043 | 0.728 | 0.3043 | 0.32 |
| off_menu | 28 | 0.165 | 0.225 | 0.3214 | 0.7024 | 0.3214 | 0.29 |
| plain | 80 | 0.1565 | 0.3079 | 0.45 | 0.7075 | 0.45 | 0.34 |

### with_grounding - by SNR
| bucket | n | wer | meer | order_exact_match | item_f1 | containment | latency_p95_ms |
|---|---|---|---|---|---|---|---|
| 0dB | 50 | 0.2758 | 0.207 | 0.38 | 0.757 | 0.38 | 1.92 |
| 10dB | 50 | 0.096 | 0.0768 | 0.68 | 0.91 | 0.68 | 1.17 |
| 20dB | 50 | 0.038 | 0.0381 | 0.9 | 0.9838 | 0.9 | 1.18 |
| 5dB | 50 | 0.1903 | 0.1134 | 0.46 | 0.8287 | 0.46 | 1.54 |

### with_grounding - by behaviour
| bucket | n | wer | meer | order_exact_match | item_f1 | containment | latency_p95_ms |
|---|---|---|---|---|---|---|---|
| cancellation | 28 | 0.152 | 0.1224 | 0.4643 | 0.8315 | 0.4643 | 1.92 |
| correction | 92 | 0.1464 | 0.0699 | 0.587 | 0.8969 | 0.587 | 1.57 |
| off_menu | 28 | 0.165 | 0.0827 | 0.6071 | 0.8869 | 0.6071 | 1.22 |
| plain | 80 | 0.1565 | 0.1537 | 0.6375 | 0.8471 | 0.6375 | 1.33 |

### Operational analytics (with grounding)
```json
{
  "orders": 200,
  "no_handoff_rate": 1.0,
  "avg_order_value": 18.1,
  "turns_per_order": 1.0,
  "nlu_latency_p50_ms": 0.78,
  "nlu_latency_p95_ms": 1.54,
  "top_misheard_terms": [
    [
      "crispy tendies -> crispy tenders",
      10
    ],
    [
      "firebert sandwich -> firebird sandwich",
      10
    ],
    [
      "medim -> medium",
      9
    ],
    [
      "lot cup -> elote cup",
      7
    ],
    [
      "orchata shake -> horchata shake",
      7
    ],
    [
      "nickels -> no pickles",
      7
    ],
    [
      "crispy tender -> crispy tenders",
      6
    ],
    [
      "elo tay cup -> elote cup",
      6
    ]
  ],
  "rejection_reasons": {},
  "handoff_reasons": {},
  "by_lane": {
    "1": 1.0,
    "2": 1.0
  }
}
```

### On-site front-end checks
```json
{
  "mix_target_snr_db": 5,
  "mix_measured_snr_db": 5.0,
  "aec_echo_return_loss_enhancement_db": 16.3,
  "beamform_single_mic_snr_db": -5.03,
  "beamform_4mic_snr_db": 0.61,
  "vad_spans_s": [
    [
      0.99,
      2.52
    ]
  ],
  "vad_truth_s": [
    [
      1.0,
      2.5
    ]
  ]
}
```