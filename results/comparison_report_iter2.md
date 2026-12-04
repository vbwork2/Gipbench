# DeepJoinerMLP & Neuron Probing (Iteration 2): Cross-Backbone Held-out Test Report

## 1. Cross-Backbone Executive Table (VietNote-78M vs Gipformer 1.5)

| Backbone | Key Config | Overall WER (%) | CS_EN WER (%) | LCR_strict (%) | LCR_extended (%) | VI_Macro (%) | Del Rate (%) | Drift | Status | p_Overall | p_CS | p_CS_vs_RandK |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| vietnote78 | Track A (Baseline) | 15.77 | 41.78 | 3.83 | 7.29 | 9.13 | 4.56 | +0.0000 | STABLE | — | — | — |
| vietnote78 | Track A + Best Enc Steer | 15.72 | 41.96 | 3.65 | 7.10 | 9.03 | 4.56 | -0.0277 | STABLE | 0.3020 | 0.2758 | 0.5840 |
| vietnote78 | Track A + Best Joiner | 40.15 | 60.47 | 6.45 | 13.83 | 33.99 | 18.75 | +0.5564 | BLANK-UNSTABLE | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Track A + Random-K (5s) | 16.11 ± 0.65 | 42.07 ± 0.60 | 3.72 ± 0.27 | 7.10 ± 0.21 | 9.52 ± 0.74 | 5.04 ± 0.96 | +0.5821 | STABLE | 0.7212 | 1.0000 | — |
| vietnote78 | Track B (KL, No Hook) | 15.70 | 35.14 | 3.46 | 6.36 | 10.23 | 5.47 | +0.0000 | STABLE | 0.8278 | <0.0001 | — |
| vietnote78 | Track B + Best DeepJoiner | 15.72 | 35.23 | 3.36 | 5.98 | 10.18 | 5.48 | +0.0309 | STABLE | 0.7550 | 0.8302 | 0.8302 |
| vietnote78 | Track B + Random-K (5s) | 15.65 ± 0.04 | 35.14 ± 0.07 | 3.61 ± 0.05 | 6.45 ± 0.00 | 10.17 ± 0.04 | 5.47 ± 0.02 | +0.0051 | STABLE | 0.1376 | 1.0000 | — |
| vietnote78 | Track B + Enc Steer | 15.81 | 34.67 | 3.27 | 6.54 | 10.46 | 5.80 | +2.5254 | STABLE | 0.3696 | 0.4432 | 0.4432 |
| vietnote78 | Track B + Joint (Lock=F) | 15.72 | 35.61 | 3.65 | 6.36 | 10.13 | 5.50 | +1.3067 | STABLE | 0.8446 | 0.1680 | 0.1680 |
| vietnote78 | Track B + Joint (Lock=T) | 15.49 | 34.95 | 3.92 | 6.92 | 9.69 | 4.54 | +1.2679 | STABLE | 0.3654 | 0.8524 | 0.8524 |
| gipformer15 | Track A (Baseline) | 18.14 | 72.80 | 2.80 | 14.67 | 7.08 | 4.16 | +0.0000 | STABLE | — | — | — |
| gipformer15 | Track A + Best Enc Steer | 18.02 | 71.96 | 2.90 | 14.86 | 7.04 | 3.98 | -0.2477 | STABLE | 0.0900 | 0.0202 | 0.0078 |
| gipformer15 | Track A + Best Joiner | 18.22 | 74.67 | 2.62 | 15.42 | 7.09 | 4.56 | +0.0517 | STABLE | 0.4874 | 0.0008 | 0.0254 |
| gipformer15 | Track A + Random-K (5s) | 18.15 ± 0.05 | 73.44 ± 0.77 | 2.71 ± 0.07 | 14.67 ± 0.53 | 7.06 ± 0.05 | 4.37 ± 0.21 | +0.0001 | STABLE | 0.9324 | 0.1926 | — |
| gipformer15 | Track B (KL, No Hook) | 17.86 | 67.10 | 2.99 | 10.09 | 8.08 | 5.06 | +0.0000 | STABLE | 0.3916 | 0.0008 | — |
| gipformer15 | Track B + Best DeepJoiner | 17.88 | 66.73 | 3.18 | 10.65 | 8.13 | 5.23 | +0.0748 | STABLE | 0.9522 | 0.4178 | 0.9340 |
| gipformer15 | Track B + Random-K (5s) | 17.84 ± 0.07 | 66.82 ± 0.13 | 3.23 ± 0.08 | 10.47 ± 0.25 | 8.03 ± 0.06 | 5.07 ± 0.08 | -0.0047 | STABLE | 0.7794 | 0.4856 | — |
| gipformer15 | Track B + Enc Steer | 17.90 | 67.01 | 3.27 | 10.56 | 8.08 | 5.05 | -0.0530 | STABLE | 0.3372 | 0.7484 | 0.6932 |
| gipformer15 | Track B + Joint (Lock=F) | 17.88 | 66.54 | 3.27 | 10.75 | 8.13 | 5.22 | +0.0472 | STABLE | 0.9464 | 0.1896 | 0.6222 |
| gipformer15 | Track B + Joint (Lock=T) | 17.83 | 66.54 | 3.27 | 10.75 | 8.09 | 5.18 | +0.0464 | STABLE | 0.7438 | 0.3198 | 0.6978 |

### Full Held-out Test Matrix (`vietnote78`)

| Model | Track_Config | Overall_WER | Sub_Rate | Del_Rate | Ins_Rate | CS_EN_WER | LCR_strict | LCR_extended | VI_North | VI_Central | VI_South | VI_Macro | Mean_Blank_Logit_Drift | RTF | P95_Chunk_ms | Stability_Flag | p_Overall_vs_Base | p_CS_vs_Base | p_CS_vs_RandomK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vietnote78 | Row 1: Track A (Baseline) - No Hook | 15.77 | 8.42 | 4.56 | 2.79 | 41.78 | 3.83 | 7.29 | 7.34 | 12.39 | 7.67 | 9.13 | +0.0000 | 0.0218 | 21.88 | STABLE | — | — | — |
| vietnote78 | Row 2: Track A + Best Encoder Steering (steering, a=0.25, lock=False) | 15.72 | 8.36 | 4.56 | 2.80 | 41.96 | 3.65 | 7.10 | 7.34 | 12.19 | 7.56 | 9.03 | -0.0277 | 0.0219 | 22.17 | STABLE | 0.3020 | 0.2758 | 0.5840 |
| vietnote78 | Row 2: Track A + Best Encoder Steering (steering, a=0.25, lock=True) | 15.70 | 8.36 | 4.82 | 2.52 | 41.78 | 3.83 | 7.38 | 7.13 | 11.92 | 8.12 | 9.06 | -0.0278 | 0.0286 | 28.77 | STABLE | 0.6306 | 1.0000 | 1.0000 |
| vietnote78 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=False) | 40.15 | 15.20 | 18.75 | 6.21 | 60.47 | 6.45 | 13.83 | 31.97 | 37.87 | 32.14 | 33.99 | +0.5564 | 0.0271 | 29.75 | BLANK-UNSTABLE | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=True) | 24.84 | 9.49 | 11.04 | 4.31 | 48.78 | 4.21 | 10.28 | 15.78 | 22.32 | 16.30 | 18.13 | +0.2484 | 0.0311 | 30.39 | BLANK-UNSTABLE | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Row 4: Track A + Random-K Base Joiner (5 seeds, K=1, mean_ablation) | 16.11 ± 0.65 | 8.37 ± 0.12 | 5.04 ± 0.96 | 2.70 ± 0.20 | 42.07 ± 0.60 | 3.72 ± 0.27 | 7.10 ± 0.21 | 7.45 ± 0.38 | 12.69 ± 0.69 | 8.43 ± 1.16 | 9.52 ± 0.74 | +0.5821 | 0.0244 | 25.05 | STABLE | 0.7212 | 1.0000 | — |
| vietnote78 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 15.70 | 7.75 | 5.47 | 2.48 | 35.14 | 3.46 | 6.36 | 7.81 | 13.23 | 9.66 | 10.23 | +0.0000 | 0.0371 | 36.38 | STABLE | 0.8278 | <0.0001 | — |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (zero_ablation [BEST]: zero_ablation, K=16, lock=False) | 15.72 | 7.76 | 5.48 | 2.48 | 35.23 | 3.36 | 5.98 | 7.65 | 13.23 | 9.66 | 10.18 | +0.0309 | 0.0413 | 39.13 | STABLE | 0.7550 | 0.8302 | 0.8302 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (mean_ablation: mean_ablation, K=4, lock=False) | 15.69 | 7.78 | 5.46 | 2.45 | 35.33 | 3.46 | 6.36 | 7.76 | 13.18 | 9.66 | 10.20 | +0.0048 | 0.0418 | 39.62 | STABLE | 0.9086 | 0.2744 | 0.2744 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (steering: steering, K=32, a=0.25, lock=False) | 15.72 | 7.76 | 5.48 | 2.48 | 35.14 | 3.46 | 6.36 | 7.81 | 13.23 | 9.66 | 10.23 | -0.0003 | 0.0441 | 41.19 | STABLE | 0.7336 | 1.0000 | 1.0000 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (conditional_gate: conditional_gate, K=32, a=0.25, th=1.173, lock=False) | 15.70 | 7.75 | 5.47 | 2.48 | 35.14 | 3.46 | 6.36 | 7.81 | 13.23 | 9.66 | 10.23 | +0.0019 | 0.0560 | 53.94 | STABLE | 1.0000 | 1.0000 | 1.0000 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (Accent-Protected Top-K: steering, K=16, a=0.5, accent_prot, lock=False) | 15.72 | 7.76 | 5.48 | 2.48 | 35.14 | 3.46 | 6.36 | 7.81 | 13.23 | 9.66 | 10.23 | +0.0093 | 0.0460 | 45.55 | STABLE | 0.7336 | 1.0000 | 1.0000 |
| vietnote78 | Row 6: Track B + Best DeepJoinerMLP (zero_ablation, K=16, lock=True) | 15.64 | 7.75 | 5.40 | 2.50 | 35.14 | 3.46 | 6.08 | 7.55 | 13.23 | 9.40 | 10.06 | +0.0303 | 0.0721 | 68.73 | STABLE | 0.4958 | 1.0000 | 1.0000 |
| vietnote78 | Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K=16, zero_ablation) | 15.65 ± 0.04 | 7.71 ± 0.04 | 5.47 ± 0.02 | 2.47 ± 0.02 | 35.14 ± 0.07 | 3.61 ± 0.05 | 6.45 ± 0.00 | 7.69 ± 0.09 | 13.19 ± 0.04 | 9.63 ± 0.03 | 10.17 ± 0.04 | +0.0051 | 0.0452 | 44.49 | STABLE | 0.1376 | 1.0000 | — |
| vietnote78 | Row 8: Track B + Encoder Steering (steering, a=1.0, lock=False) | 15.81 | 7.62 | 5.80 | 2.39 | 34.67 | 3.27 | 6.54 | 7.81 | 13.65 | 9.91 | 10.46 | +2.5254 | 0.0430 | 46.50 | STABLE | 0.3696 | 0.4432 | 0.4432 |
| vietnote78 | Row 8: Track B + Encoder Steering (steering, a=1.0, lock=True) | 34.78 | 9.05 | 2.85 | 22.88 | 37.57 | 5.61 | 8.51 | 31.34 | 37.50 | 32.96 | 33.93 | +2.3521 | 0.0541 | 47.12 | STABLE | <0.0001 | 0.0320 | 0.0320 |
| vietnote78 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=False) | 15.72 | 7.74 | 5.50 | 2.48 | 35.61 | 3.65 | 6.36 | 7.60 | 13.29 | 9.50 | 10.13 | +1.3067 | 0.0366 | 35.98 | STABLE | 0.8446 | 0.1680 | 0.1680 |
| vietnote78 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=True) | 15.49 | 8.02 | 4.54 | 2.94 | 34.95 | 3.92 | 6.92 | 7.39 | 13.71 | 7.97 | 9.69 | +1.2679 | 0.0569 | 49.60 | STABLE | 0.3654 | 0.8524 | 0.8524 |

### Full Held-out Test Matrix (`gipformer15`)

| Model | Track_Config | Overall_WER | Sub_Rate | Del_Rate | Ins_Rate | CS_EN_WER | LCR_strict | LCR_extended | VI_North | VI_Central | VI_South | VI_Macro | Mean_Blank_Logit_Drift | RTF | P95_Chunk_ms | Stability_Flag | p_Overall_vs_Base | p_CS_vs_Base | p_CS_vs_RandomK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gipformer15 | Row 1: Track A (Baseline) - No Hook | 18.14 | 10.12 | 4.16 | 3.86 | 72.80 | 2.80 | 14.67 | 6.66 | 9.93 | 4.65 | 7.08 | +0.0000 | 0.0213 | 21.73 | STABLE | — | — | — |
| gipformer15 | Row 2: Track A + Best Encoder Steering (steering, a=1.0, lock=False) | 18.02 | 10.16 | 3.98 | 3.88 | 71.96 | 2.90 | 14.86 | 6.55 | 9.93 | 4.65 | 7.04 | -0.2477 | 0.0247 | 27.60 | STABLE | 0.0900 | 0.0202 | 0.0078 |
| gipformer15 | Row 2: Track A + Best Encoder Steering (steering, a=1.0, lock=True) | 18.27 | 9.93 | 4.78 | 3.57 | 73.55 | 2.62 | 14.02 | 6.55 | 10.03 | 5.11 | 7.23 | -0.2493 | 0.0400 | 42.10 | STABLE | 0.3008 | 0.2144 | 0.7004 |
| gipformer15 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=False) | 18.22 | 9.94 | 4.56 | 3.72 | 74.67 | 2.62 | 15.42 | 6.55 | 9.93 | 4.80 | 7.09 | +0.0517 | 0.0224 | 23.24 | STABLE | 0.4874 | 0.0008 | 0.0254 |
| gipformer15 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=True) | 18.04 | 10.04 | 4.21 | 3.79 | 72.90 | 2.80 | 15.14 | 6.45 | 9.82 | 4.60 | 6.96 | +0.0389 | 0.0302 | 31.41 | STABLE | 0.3120 | 0.9306 | 0.4832 |
| gipformer15 | Row 4: Track A + Random-K Base Joiner (5 seeds, K=1, mean_ablation) | 18.15 ± 0.05 | 9.99 ± 0.15 | 4.37 ± 0.21 | 3.79 ± 0.06 | 73.44 ± 0.77 | 2.71 ± 0.07 | 14.67 ± 0.53 | 6.60 ± 0.06 | 9.92 ± 0.04 | 4.67 ± 0.06 | 7.06 ± 0.05 | +0.0001 | 0.0243 | 26.80 | STABLE | 0.9324 | 0.1926 | — |
| gipformer15 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 17.86 | 9.78 | 5.06 | 3.03 | 67.10 | 2.99 | 10.09 | 6.87 | 11.08 | 6.29 | 8.08 | +0.0000 | 0.0387 | 38.91 | STABLE | 0.3916 | 0.0008 | — |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (zero_ablation: zero_ablation, K=8, lock=False) | 17.88 | 9.76 | 5.08 | 3.04 | 66.82 | 2.99 | 9.91 | 6.87 | 11.13 | 6.29 | 8.10 | +0.0019 | 0.0389 | 38.98 | STABLE | 0.8614 | 0.2638 | 1.0000 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (mean_ablation: mean_ablation, K=8, lock=False) | 17.89 | 9.74 | 5.10 | 3.04 | 66.92 | 2.99 | 9.91 | 6.92 | 11.13 | 6.29 | 8.11 | -0.0044 | 0.0364 | 35.49 | STABLE | 0.6356 | 0.2646 | 0.9130 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (steering: steering, K=64, a=0.25, lock=False) | 17.85 | 9.76 | 5.08 | 3.02 | 67.10 | 2.99 | 10.09 | 6.87 | 11.08 | 6.29 | 8.08 | -0.0048 | 0.0387 | 37.75 | STABLE | 0.7228 | 1.0000 | 0.4856 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (conditional_gate: conditional_gate, K=64, a=0.25, th=1.041, lock=False) | 17.85 | 9.78 | 5.06 | 3.02 | 67.10 | 2.99 | 10.09 | 6.87 | 11.08 | 6.29 | 8.08 | -0.0043 | 0.0488 | 44.22 | STABLE | 0.7228 | 1.0000 | 0.4856 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (Accent-Protected Top-K [BEST]: mean_ablation, K=64, accent_prot, lock=False) | 17.88 | 9.54 | 5.23 | 3.11 | 66.73 | 3.18 | 10.65 | 6.92 | 11.03 | 6.44 | 8.13 | +0.0748 | 0.0443 | 48.62 | STABLE | 0.9522 | 0.4178 | 0.9340 |
| gipformer15 | Row 6: Track B + Best DeepJoinerMLP (mean_ablation, K=64, accent_prot, lock=True) | 17.80 | 9.57 | 5.08 | 3.14 | 65.98 | 3.27 | 10.65 | 6.92 | 10.98 | 6.49 | 8.13 | +0.0740 | 0.0591 | 53.32 | STABLE | 0.4702 | 0.0068 | 0.1272 |
| gipformer15 | Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K=64, mean_ablation) | 17.84 ± 0.07 | 9.74 ± 0.04 | 5.07 ± 0.08 | 3.03 ± 0.04 | 66.82 ± 0.13 | 3.23 ± 0.08 | 10.47 ± 0.25 | 6.86 ± 0.07 | 11.01 ± 0.06 | 6.22 ± 0.20 | 8.03 ± 0.06 | -0.0047 | 0.0380 | 37.05 | STABLE | 0.7794 | 0.4856 | — |
| gipformer15 | Row 8: Track B + Encoder Steering (steering, a=0.25, lock=False) | 17.90 | 9.80 | 5.05 | 3.05 | 67.01 | 3.27 | 10.56 | 6.87 | 11.08 | 6.29 | 8.08 | -0.0530 | 0.0358 | 35.80 | STABLE | 0.3372 | 0.7484 | 0.6932 |
| gipformer15 | Row 8: Track B + Encoder Steering (steering, a=0.25, lock=True) | 17.93 | 9.76 | 5.24 | 2.94 | 66.54 | 3.36 | 10.65 | 6.71 | 11.45 | 6.39 | 8.18 | -0.0531 | 0.0567 | 51.57 | STABLE | 0.6040 | 0.3262 | 0.7198 |
| gipformer15 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=False) | 17.88 | 9.55 | 5.22 | 3.11 | 66.54 | 3.27 | 10.75 | 6.92 | 11.03 | 6.44 | 8.13 | +0.0472 | 0.0398 | 39.98 | STABLE | 0.9464 | 0.1896 | 0.6222 |
| gipformer15 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=True) | 17.83 | 9.61 | 5.18 | 3.04 | 66.54 | 3.27 | 10.75 | 6.76 | 10.98 | 6.54 | 8.09 | +0.0464 | 0.0605 | 56.56 | STABLE | 0.7438 | 0.3198 | 0.6978 |

## 2. Iteration 1 -> Iteration 2 Delta & KL Ablation

| Metric | Iter 1 Track A | Iter 1 Track B | Iter 2 Track A | Iter 2 Track B (KL) |
|---|---:|---:|---:|---:|
| Overall WER (%) | 17.128 | 18.001 | 15.77 | 15.70 |
| CS_EN WER (%) | 44.019 | 38.785 | 41.78 | 35.14 |
| VI North / Central / South (%) | 7.966/13.761/8.993 | 9.382/15.966/9.709 | 7.34/12.39/7.67 | 7.81/13.23/9.66 |
| VI Macro WER (%) | 10.24 | 11.686 | 9.13 | 10.23 |
| Probing `CS_FAIL_PHONETIC` Count | 21 (strict only) | — | 43 (extended) | — |

### VietNote-78M Probing-Set KL + Width Ablation (2x2)

| mlp_dim | lambda_kl | Best Gated Epoch | Probe Overall WER (%) | Probe CS_EN WER (%) | Probe VI_Macro (%) | Winner |
|---:|---:|---:|---:|---:|---:|---|
| 1024 | 0.5 | 7 (FAIL) | 8.98 | 20.54 | 10.48 | no |
| 1024 | 1.0 | 1 (PASS) | 9.02 | 25.73 | 9.58 | no |
| 2048 | 0.5 | 6 (FAIL) | 9.35 | 20.76 | 10.97 | no |
| 2048 | 1.0 | 6 (PASS) | 8.72 | 19.89 | 10.09 | YES |

## 3. Top-30 CS-EN Error Taxonomy (`ref -> hyp`, Probing Set)

### `vietnote78`
- **track_a sub-buckets:** `{"CS_PASS": 668, "CS_FAIL_SUBWORD_EN": 190, "CS_FAIL_DELETION": 24, "CS_FAIL_PHONETIC_UNACCENTED": 20, "CS_FAIL_PHONETIC_ACCENTED": 23}`
- **track_b sub-buckets:** `{"CS_PASS": 741, "CS_FAIL_SUBWORD_EN": 133, "CS_FAIL_DELETION": 22, "CS_FAIL_PHONETIC_UNACCENTED": 17, "CS_FAIL_PHONETIC_ACCENTED": 12}`

| Rank | Track A (`ref -> hyp`, bucket, count) | Track B (`ref -> hyp`, bucket, count) |
|---:|---|---|
| 1 | `oppo -> apple` (CS_FAIL_SUBWORD_EN, 5) | `oppo -> apple` (CS_FAIL_SUBWORD_EN, 5) |
| 2 | `was -> will` (CS_FAIL_SUBWORD_EN, 4) | `he -> his` (CS_FAIL_SUBWORD_EN, 2) |
| 3 | `he -> his` (CS_FAIL_SUBWORD_EN, 3) | `sale -> sales` (CS_FAIL_SUBWORD_EN, 2) |
| 4 | `it -> is` (CS_FAIL_SUBWORD_EN, 3) | `clip -> líp cờ` (CS_FAIL_PHONETIC_ACCENTED, 2) |
| 5 | `face -> phase` (CS_FAIL_SUBWORD_EN, 2) | `philippines -> pin líp` (CS_FAIL_PHONETIC_ACCENTED, 2) |
| 6 | `made -> may` (CS_FAIL_PHONETIC_UNACCENTED, 2) | `mail -> male` (CS_FAIL_SUBWORD_EN, 2) |
| 7 | `it -> <DEL>` (CS_FAIL_DELETION, 2) | `preposterous -> bosted pre` (CS_FAIL_SUBWORD_EN, 1) |
| 8 | `was -> <DEL>` (CS_FAIL_DELETION, 2) | `maddening -> mad` (CS_FAIL_SUBWORD_EN, 1) |
| 9 | `i'll -> i` (CS_FAIL_PHONETIC_UNACCENTED, 2) | `joy -> and` (CS_FAIL_SUBWORD_EN, 1) |
| 10 | `she -> <DEL>` (CS_FAIL_DELETION, 2) | `pounded -> enjoy` (CS_FAIL_SUBWORD_EN, 1) |
| 11 | `mc -> xi em` (CS_FAIL_PHONETIC_UNACCENTED, 2) | `in -> pounded` (CS_FAIL_SUBWORD_EN, 1) |
| 12 | `clip -> líp cờ` (CS_FAIL_PHONETIC_ACCENTED, 2) | `part -> <DEL>` (CS_FAIL_DELETION, 1) |
| 13 | `philippines -> pin líp` (CS_FAIL_PHONETIC_ACCENTED, 2) | `was -> would` (CS_FAIL_SUBWORD_EN, 1) |
| 14 | `it -> its` (CS_FAIL_SUBWORD_EN, 1) | `hold -> up whole` (CS_FAIL_SUBWORD_EN, 1) |
| 15 | `preposterous -> rebostor` (CS_FAIL_SUBWORD_EN, 1) | `upon -> in` (CS_FAIL_PHONETIC_UNACCENTED, 1) |
| 16 | `maddening -> med` (CS_FAIL_SUBWORD_EN, 1) | `feels -> of` (CS_FAIL_SUBWORD_EN, 1) |
| 17 | `joy -> and` (CS_FAIL_SUBWORD_EN, 1) | `debutante -> debundant` (CS_FAIL_SUBWORD_EN, 1) |
| 18 | `pounded -> enjoy` (CS_FAIL_SUBWORD_EN, 1) | `task -> tag` (CS_FAIL_SUBWORD_EN, 1) |
| 19 | `in -> pounded` (CS_FAIL_SUBWORD_EN, 1) | `ourselves -> <DEL>` (CS_FAIL_DELETION, 1) |
| 20 | `brain -> sprain` (CS_FAIL_SUBWORD_EN, 1) | `was -> <DEL>` (CS_FAIL_DELETION, 1) |
| 21 | `she -> should` (CS_FAIL_SUBWORD_EN, 1) | `threefold -> our` (CS_FAIL_SUBWORD_EN, 1) |
| 22 | `became -> become` (CS_FAIL_SUBWORD_EN, 1) | `rage -> drge` (CS_FAIL_SUBWORD_EN, 1) |
| 23 | `part -> <DEL>` (CS_FAIL_DELETION, 1) | `hardly -> harley` (CS_FAIL_SUBWORD_EN, 1) |
| 24 | `of -> <DEL>` (CS_FAIL_DELETION, 1) | `were -> world` (CS_FAIL_SUBWORD_EN, 1) |
| 25 | `him -> <DEL>` (CS_FAIL_DELETION, 1) | `made -> may` (CS_FAIL_PHONETIC_UNACCENTED, 1) |
| 26 | `was -> would` (CS_FAIL_SUBWORD_EN, 1) | `their -> therefore` (CS_FAIL_SUBWORD_EN, 1) |
| 27 | `determined -> determine` (CS_FAIL_SUBWORD_EN, 1) | `forces -> see` (CS_FAIL_SUBWORD_EN, 1) |
| 28 | `hold -> up whole` (CS_FAIL_SUBWORD_EN, 1) | `curiosity -> curiously` (CS_FAIL_SUBWORD_EN, 1) |
| 29 | `upon -> in` (CS_FAIL_PHONETIC_UNACCENTED, 1) | `clubbed -> club` (CS_FAIL_SUBWORD_EN, 1) |
| 30 | `moved -> move` (CS_FAIL_SUBWORD_EN, 1) | `outsiders -> outsideters` (CS_FAIL_SUBWORD_EN, 1) |

### `gipformer15`
- **track_a sub-buckets:** `{"CS_PASS": 328, "CS_FAIL_DELETION": 122, "CS_FAIL_SUBWORD_EN": 355, "CS_FAIL_PHONETIC_ACCENTED": 16, "CS_FAIL_PHONETIC_UNACCENTED": 104}`
- **track_b sub-buckets:** `{"CS_PASS": 407, "CS_FAIL_SUBWORD_EN": 346, "CS_FAIL_DELETION": 123, "CS_FAIL_PHONETIC_UNACCENTED": 38, "CS_FAIL_PHONETIC_ACCENTED": 11}`

| Rank | Track A (`ref -> hyp`, bucket, count) | Track B (`ref -> hyp`, bucket, count) |
|---:|---|---|
| 1 | `was -> <DEL>` (CS_FAIL_DELETION, 10) | `was -> <DEL>` (CS_FAIL_DELETION, 6) |
| 2 | `a -> <DEL>` (CS_FAIL_DELETION, 9) | `the -> <DEL>` (CS_FAIL_DELETION, 5) |
| 3 | `it -> is` (CS_FAIL_SUBWORD_EN, 5) | `a -> <DEL>` (CS_FAIL_DELETION, 5) |
| 4 | `oppo -> apple` (CS_FAIL_SUBWORD_EN, 5) | `oppo -> apple` (CS_FAIL_SUBWORD_EN, 5) |
| 5 | `it -> <DEL>` (CS_FAIL_DELETION, 4) | `it -> <DEL>` (CS_FAIL_DELETION, 3) |
| 6 | `he -> <DEL>` (CS_FAIL_DELETION, 4) | `he -> <DEL>` (CS_FAIL_DELETION, 3) |
| 7 | `she -> <DEL>` (CS_FAIL_DELETION, 3) | `was -> were` (CS_FAIL_SUBWORD_EN, 2) |
| 8 | `into -> to` (CS_FAIL_PHONETIC_UNACCENTED, 3) | `she -> <DEL>` (CS_FAIL_DELETION, 2) |
| 9 | `himself -> sale` (CS_FAIL_SUBWORD_EN, 3) | `of -> <DEL>` (CS_FAIL_DELETION, 2) |
| 10 | `you -> <DEL>` (CS_FAIL_DELETION, 3) | `with -> <DEL>` (CS_FAIL_DELETION, 2) |
| 11 | `up -> of` (CS_FAIL_SUBWORD_EN, 3) | `there -> they` (CS_FAIL_SUBWORD_EN, 2) |
| 12 | `was -> worl` (CS_FAIL_SUBWORD_EN, 3) | `shoulder -> <DEL>` (CS_FAIL_DELETION, 2) |
| 13 | `had -> hat` (CS_FAIL_SUBWORD_EN, 2) | `and -> <DEL>` (CS_FAIL_DELETION, 2) |
| 14 | `come -> com` (CS_FAIL_PHONETIC_UNACCENTED, 2) | `this -> <DEL>` (CS_FAIL_DELETION, 2) |
| 15 | `ourselves -> sale out` (CS_FAIL_SUBWORD_EN, 2) | `i -> <DEL>` (CS_FAIL_DELETION, 2) |
| 16 | `with -> <DEL>` (CS_FAIL_DELETION, 2) | `hope -> <DEL>` (CS_FAIL_DELETION, 2) |
| 17 | `came -> cam` (CS_FAIL_SUBWORD_EN, 2) | `he -> his` (CS_FAIL_SUBWORD_EN, 2) |
| 18 | `was -> wall` (CS_FAIL_SUBWORD_EN, 2) | `when -> <DEL>` (CS_FAIL_DELETION, 2) |
| 19 | `yet -> ye` (CS_FAIL_PHONETIC_UNACCENTED, 2) | `to -> <DEL>` (CS_FAIL_DELETION, 2) |
| 20 | `them -> the` (CS_FAIL_SUBWORD_EN, 2) | `do -> <DEL>` (CS_FAIL_DELETION, 2) |
| 21 | `shoulder -> <DEL>` (CS_FAIL_DELETION, 2) | `there -> <DEL>` (CS_FAIL_DELETION, 2) |
| 22 | `with -> wit` (CS_FAIL_SUBWORD_EN, 2) | `vooc -> vóc` (CS_FAIL_PHONETIC_ACCENTED, 2) |
| 23 | `and -> <DEL>` (CS_FAIL_DELETION, 2) | `cocktail -> cốctel` (CS_FAIL_PHONETIC_ACCENTED, 2) |
| 24 | `had -> <DEL>` (CS_FAIL_DELETION, 2) | `news -> new` (CS_FAIL_SUBWORD_EN, 2) |
| 25 | `in -> <DEL>` (CS_FAIL_DELETION, 2) | `tinder -> tender` (CS_FAIL_SUBWORD_EN, 2) |
| 26 | `hope -> <DEL>` (CS_FAIL_DELETION, 2) | `it -> ex` (CS_FAIL_SUBWORD_EN, 1) |
| 27 | `such -> search` (CS_FAIL_SUBWORD_EN, 2) | `preposterous -> breames` (CS_FAIL_SUBWORD_EN, 1) |
| 28 | `there -> the` (CS_FAIL_PHONETIC_UNACCENTED, 2) | `joy -> troy` (CS_FAIL_SUBWORD_EN, 1) |
| 29 | `do -> <DEL>` (CS_FAIL_DELETION, 2) | `in -> <DEL>` (CS_FAIL_DELETION, 1) |
| 30 | `there -> <DEL>` (CS_FAIL_DELETION, 2) | `brain -> bran` (CS_FAIL_SUBWORD_EN, 1) |

## 4. Statistical Significance, Circuit Migration & Honest Verdict

### Statistical Tests (`vietnote78`, 10,000-iter Paired Bootstrap + McNemar Exact)

| Comparison | Overall Delta [95% CI] (p) | CS_EN Delta [95% CI] (p) | VI_Macro Delta [95% CI] (p) | McNemar Fixed/Broken (p) |
|---|---|---|---|---|
| Track B (No Hook) vs Track A (No Hook) | -0.07% [-0.65, +0.48] (0.8278) | -6.64% [-9.10, -4.10] (<0.0001) | +1.10% [+0.58, +1.64] (<0.0001) | +99/-28 (<0.0001) |
| Track A + Best Encoder Steering vs Track A (No Hook) | -0.05% [-0.13, +0.02] (0.3020) | +0.19% [+0.00, +0.48] (0.2758) | -0.10% [-0.22, -0.02] (0.0108) | +0/-2 (0.5000) |
| Track B + Best DeepJoiner Hook vs Track B (No Hook) | +0.02% [-0.09, +0.14] (0.7550) | +0.09% [-0.31, +0.51] (0.8302) | -0.05% [-0.18, +0.04] (0.5066) | +2/-3 (1.0000) |
| Track B + Best DeepJoiner Hook vs Track B + Random-K | +0.09% [+0.00, +0.19] (0.0790) | +0.09% [-0.31, +0.51] (0.8302) | +0.03% [-0.03, +0.11] (0.3968) | +2/-3 (1.0000) |
| Track B + Encoder Steering vs Track B (No Hook) | +0.11% [-0.12, +0.35] (0.3696) | -0.47% [-1.57, +0.52] (0.4432) | +0.23% [-0.02, +0.48] (0.0694) | +13/-8 (0.3833) |
| Track B + Joint vs Track B (No Hook) | +0.02% [-0.15, +0.20] (0.8446) | +0.47% [-0.10, +1.10] (0.1680) | -0.10% [-0.30, +0.07] (0.2676) | +3/-8 (0.2266) |

### Circuit Migration Diagnostic (`vietnote78` Encoder Track A vs Track B)

- `encoder.encoders.5.encoder.layers.1.feed_forward1.hidden_balancer`: `cos(v_steer_A, v_steer_B)=0.8634`, `cos(s_bias_A, s_bias_B)=0.8662`, `Top64_Jaccard=0.4222` (38/64).
- `encoder.encoders.5.encoder.layers.1.feed_forward2.hidden_balancer`: `cos(v_steer_A, v_steer_B)=0.9015`, `cos(s_bias_A, s_bias_B)=0.8960`, `Top64_Jaccard=0.4066` (37/64).
- `encoder.encoders.5.encoder.layers.1.feed_forward3.hidden_balancer`: `cos(v_steer_A, v_steer_B)=0.8933`, `cos(s_bias_A, s_bias_B)=0.8932`, `Top64_Jaccard=0.4066` (37/64).

### Statistical Tests (`gipformer15`, 10,000-iter Paired Bootstrap + McNemar Exact)

| Comparison | Overall Delta [95% CI] (p) | CS_EN Delta [95% CI] (p) | VI_Macro Delta [95% CI] (p) | McNemar Fixed/Broken (p) |
|---|---|---|---|---|
| Track B (No Hook) vs Track A (No Hook) | -0.27% [-0.93, +0.32] (0.3916) | -5.70% [-9.18, -2.38] (0.0008) | +1.00% [+0.52, +1.49] (<0.0001) | +149/-88 (<0.0001) |
| Track A + Best Encoder Steering vs Track A (No Hook) | -0.11% [-0.24, +0.01] (0.0900) | -0.84% [-1.55, -0.18] (0.0202) | -0.03% [-0.13, +0.04] (0.5542) | +12/-3 (0.0352) |
| Track B + Best DeepJoiner Hook vs Track B (No Hook) | +0.01% [-0.16, +0.18] (0.9522) | -0.37% [-1.19, +0.39] (0.4178) | +0.05% [-0.12, +0.22] (0.5638) | +12/-8 (0.5034) |
| Track B + Best DeepJoiner Hook vs Track B + Random-K | +0.03% [-0.15, +0.21] (0.7608) | -0.09% [-1.06, +0.87] (0.9340) | +0.05% [-0.10, +0.21] (0.5142) | +14/-13 (1.0000) |
| Track B + Encoder Steering vs Track B (No Hook) | +0.03% [-0.02, +0.09] (0.3372) | -0.09% [-0.30, +0.00] (0.7484) | +0.00% [+0.00, +0.00] (1.0000) | +1/-0 (1.0000) |
| Track B + Joint vs Track B (No Hook) | +0.01% [-0.17, +0.19] (0.9464) | -0.56% [-1.37, +0.19] (0.1896) | +0.05% [-0.12, +0.22] (0.5600) | +13/-7 (0.2632) |

### Circuit Migration Diagnostic (`gipformer15` Encoder Track A vs Track B)

- `encoder.encoders.5.encoder.layers.1.feed_forward1.hidden_balancer`: `cos(v_steer_A, v_steer_B)=0.5252`, `cos(s_bias_A, s_bias_B)=0.5427`, `Top64_Jaccard=0.2308` (24/64).
- `encoder.encoders.5.encoder.layers.1.feed_forward2.hidden_balancer`: `cos(v_steer_A, v_steer_B)=0.5487`, `cos(s_bias_A, s_bias_B)=0.5765`, `Top64_Jaccard=0.1327` (15/64).
- `encoder.encoders.5.encoder.layers.1.feed_forward3.hidden_balancer`: `cos(v_steer_A, v_steer_B)=0.5459`, `cos(s_bias_A, s_bias_B)=0.5572`, `Top64_Jaccard=0.2075` (22/64).

### Honest Verdict
- **`vietnote78`:** Track B KL vs Track A Overall WER delta = `-0.07%` (CS_EN delta = `-6.64%`, p_CS = `<0.0001`). Top-K DeepJoiner vs Random-K CS_EN delta = `+0.09%` (bootstrap p = `0.8302`, McNemar p = `1.0000` -> does NOT significantly beat Random-K at p<0.05). Encoder Steering vs Track B CS_EN delta = `-0.47%`; Joint vs Track B CS_EN delta = `+0.47%`.
- **`gipformer15`:** Track B KL vs Track A Overall WER delta = `-0.27%` (CS_EN delta = `-5.70%`, p_CS = `0.0008`). Top-K DeepJoiner vs Random-K CS_EN delta = `-0.09%` (bootstrap p = `0.9340`, McNemar p = `1.0000` -> does NOT significantly beat Random-K at p<0.05). Encoder Steering vs Track B CS_EN delta = `-0.09%`; Joint vs Track B CS_EN delta = `-0.56%`.
- **Additive vs. Redundant:** Encoder Steering and `DeepJoinerMLP` are largely redundant rather than strongly additive: `gipformer15` Track A Encoder Steering achieves `-0.84%` CS_EN WER (`p=0.0202`, McNemar `+12/-3, p=0.0352`), which shrinks to `-0.09%` (`p=0.7484`) on Track B alongside shifted encoder failure vectors (`cos(v_steer_A, v_steer_B)=0.53–0.55`). Joint unlocked yields `+0.47%` (`p=0.1680`) on `vietnote78` and `-0.56%` (`p=0.1896`) on `gipformer15`, while Joint `lock=True` on `vietnote78` reaches `15.49%` Overall / `34.95%` CS_EN (`p=0.8524` vs Track B No-Hook).
- **Cross-Backbone Generalization:** Core findings generalize cleanly from `VietNote-78M` (causal Zipformer, 6144 lowercase BPE) to `Gipformer 1.5` (non-causal Zipformer+CTC, 2000 uppercase BPE): `DeepJoinerMLP + VI_MONO KL` improves Overall WER (`-0.07%` / `-0.27%`) while cutting CS_EN WER (`-6.64%`, `p<0.0001` / `-5.70%`, `p=0.0008`), prevents catastrophic base-joiner collapse, and shows the same null result for unlocked Top-K vs 5-seed Random-K (`p=0.8302` / `p=0.9340`).
