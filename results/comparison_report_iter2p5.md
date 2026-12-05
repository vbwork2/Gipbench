# DeepJoinerMLP & Neuron Probing (Iteration 2.5): Matched-Lock Audit, VI_MONO Residual Delta-L2 & Causal Streaming Report

## 1. Iteration 2 Audit (Regional VI_N/C/S, `vietnote78` Row 2, and Matched-Lock `Random-K`)

| Model | Track Config (Iter 2) | Overall WER | Sub / Del / Ins | CS_EN WER | LCR_ext | VI_N / VI_C / VI_S | VI_Macro | p_Overall | p_CS | p_CS_vs_RandK |
|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|
| vietnote78 | Row 1: Track A (Baseline) - No Hook | 15.77 | 8.42 / 4.56 / 2.79 | 41.78 | 7.29 | 7.34 / 12.39 / 7.67 | 9.13 | — | — | — |
| vietnote78 | Row 2: Track A + Best Encoder Steering (steering, a=0.25, lock=False) | 15.72 | 8.36 / 4.56 / 2.80 | 41.96 | 7.10 | 7.34 / 12.19 / 7.56 | 9.03 | 0.3020 | 0.2758 | 0.5840 |
| vietnote78 | Row 2: Track A + Best Encoder Steering (steering, a=0.25, lock=True) | 15.70 | 8.36 / 4.82 / 2.52 | 41.78 | 7.38 | 7.13 / 11.92 / 8.12 | 9.06 | 0.6306 | 1.0000 | 1.0000 |
| vietnote78 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=False) | 40.15 | 15.20 / 18.75 / 6.21 | 60.47 | 13.83 | 31.97 / 37.87 / 32.14 | 33.99 | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=True) | 24.84 | 9.49 / 11.04 / 4.31 | 48.78 | 10.28 | 15.78 / 22.32 / 16.30 | 18.13 | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 15.70 | 7.75 / 5.47 / 2.48 | 35.14 | 6.36 | 7.81 / 13.23 / 9.66 | 10.23 | 0.8278 | <0.0001 | — |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (zero_ablation [BEST]: zero_ablation, K=16, lock=False) | 15.72 | 7.76 / 5.48 / 2.48 | 35.23 | 5.98 | 7.65 / 13.23 / 9.66 | 10.18 | 0.7550 | 0.8302 | 0.8302 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (mean_ablation: mean_ablation, K=4, lock=False) | 15.69 | 7.78 / 5.46 / 2.45 | 35.33 | 6.36 | 7.76 / 13.18 / 9.66 | 10.20 | 0.9086 | 0.2744 | 0.2744 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (steering: steering, K=32, a=0.25, lock=False) | 15.72 | 7.76 / 5.48 / 2.48 | 35.14 | 6.36 | 7.81 / 13.23 / 9.66 | 10.23 | 0.7336 | 1.0000 | 1.0000 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (conditional_gate: conditional_gate, K=32, a=0.25, th=1.173, lock=False) | 15.70 | 7.75 / 5.47 / 2.48 | 35.14 | 6.36 | 7.81 / 13.23 / 9.66 | 10.23 | 1.0000 | 1.0000 | 1.0000 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (Accent-Protected Top-K: steering, K=16, a=0.5, accent_prot, lock=False) | 15.72 | 7.76 / 5.48 / 2.48 | 35.14 | 6.36 | 7.81 / 13.23 / 9.66 | 10.23 | 0.7336 | 1.0000 | 1.0000 |
| vietnote78 | Row 6: Track B + Best DeepJoinerMLP (zero_ablation, K=16, lock=True) | 15.64 | 7.75 / 5.40 / 2.50 | 35.14 | 6.08 | 7.55 / 13.23 / 9.40 | 10.06 | 0.4958 | 1.0000 | 1.0000 |
| vietnote78 | Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K=16, zero_ablation) | 15.65 ± 0.04 | 7.71 ± 0.04 / 5.47 ± 0.02 / 2.47 ± 0.02 | 35.14 ± 0.07 | 6.45 ± 0.00 | 7.69 ± 0.09 / 13.19 ± 0.04 / 9.63 ± 0.03 | 10.17 ± 0.04 | 0.1376 | 1.0000 | — |
| vietnote78 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=False) | 15.72 | 7.74 / 5.50 / 2.48 | 35.61 | 6.36 | 7.60 / 13.29 / 9.50 | 10.13 | 0.8446 | 0.1680 | 0.1680 |
| vietnote78 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=True) | 15.49 | 8.02 / 4.54 / 2.94 | 34.95 | 6.92 | 7.39 / 13.71 / 7.97 | 9.69 | 0.3654 | 0.8524 | 0.8524 |
| gipformer15 | Row 1: Track A (Baseline) - No Hook | 18.14 | 10.12 / 4.16 / 3.86 | 72.80 | 14.67 | 6.66 / 9.93 / 4.65 | 7.08 | — | — | — |
| gipformer15 | Row 2: Track A + Best Encoder Steering (steering, a=1.0, lock=False) | 18.02 | 10.16 / 3.98 / 3.88 | 71.96 | 14.86 | 6.55 / 9.93 / 4.65 | 7.04 | 0.0900 | 0.0202 | 0.0078 |
| gipformer15 | Row 2: Track A + Best Encoder Steering (steering, a=1.0, lock=True) | 18.27 | 9.93 / 4.78 / 3.57 | 73.55 | 14.02 | 6.55 / 10.03 / 5.11 | 7.23 | 0.3008 | 0.2144 | 0.7004 |
| gipformer15 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=False) | 18.22 | 9.94 / 4.56 / 3.72 | 74.67 | 15.42 | 6.55 / 9.93 / 4.80 | 7.09 | 0.4874 | 0.0008 | 0.0254 |
| gipformer15 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=True) | 18.04 | 10.04 / 4.21 / 3.79 | 72.90 | 15.14 | 6.45 / 9.82 / 4.60 | 6.96 | 0.3120 | 0.9306 | 0.4832 |
| gipformer15 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 17.86 | 9.78 / 5.06 / 3.03 | 67.10 | 10.09 | 6.87 / 11.08 / 6.29 | 8.08 | 0.3916 | 0.0008 | — |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (zero_ablation: zero_ablation, K=8, lock=False) | 17.88 | 9.76 / 5.08 / 3.04 | 66.82 | 9.91 | 6.87 / 11.13 / 6.29 | 8.10 | 0.8614 | 0.2638 | 1.0000 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (mean_ablation: mean_ablation, K=8, lock=False) | 17.89 | 9.74 / 5.10 / 3.04 | 66.92 | 9.91 | 6.92 / 11.13 / 6.29 | 8.11 | 0.6356 | 0.2646 | 0.9130 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (steering: steering, K=64, a=0.25, lock=False) | 17.85 | 9.76 / 5.08 / 3.02 | 67.10 | 10.09 | 6.87 / 11.08 / 6.29 | 8.08 | 0.7228 | 1.0000 | 0.4856 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (conditional_gate: conditional_gate, K=64, a=0.25, th=1.041, lock=False) | 17.85 | 9.78 / 5.06 / 3.02 | 67.10 | 10.09 | 6.87 / 11.08 / 6.29 | 8.08 | 0.7228 | 1.0000 | 0.4856 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (Accent-Protected Top-K [BEST]: mean_ablation, K=64, accent_prot, lock=False) | 17.88 | 9.54 / 5.23 / 3.11 | 66.73 | 10.65 | 6.92 / 11.03 / 6.44 | 8.13 | 0.9522 | 0.4178 | 0.9340 |
| gipformer15 | Row 6: Track B + Best DeepJoinerMLP (mean_ablation, K=64, accent_prot, lock=True) | 17.80 | 9.57 / 5.08 / 3.14 | 65.98 | 10.65 | 6.92 / 10.98 / 6.49 | 8.13 | 0.4702 | 0.0068 | 0.1272 |
| gipformer15 | Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K=64, mean_ablation) | 17.84 ± 0.07 | 9.74 ± 0.04 / 5.07 ± 0.08 / 3.03 ± 0.04 | 66.82 ± 0.13 | 10.47 ± 0.25 | 6.86 ± 0.07 / 11.01 ± 0.06 / 6.22 ± 0.20 | 8.03 ± 0.06 | 0.7794 | 0.4856 | — |
| gipformer15 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=False) | 17.88 | 9.55 / 5.22 / 3.11 | 66.54 | 10.75 | 6.92 / 11.03 / 6.44 | 8.13 | 0.9464 | 0.1896 | 0.6222 |
| gipformer15 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=True) | 17.83 | 9.61 / 5.18 / 3.04 | 66.54 | 10.75 | 6.76 / 10.98 / 6.54 | 8.09 | 0.7438 | 0.3198 | 0.6978 |

### Regional VI Drift Diagnosis (Iteration 2: Track B Row 5 minus Track A Row 1)

- **`vietnote78`:** `VI_North=+0.47%`, `VI_Central=+0.84%`, `VI_South=+1.99%` -> `VI_Macro=+1.10%`.
- **`gipformer15`:** `VI_North=+0.21%`, `VI_Central=+1.15%`, `VI_South=+1.64%` -> `VI_Macro=+1.00%`.

### Matched-Lock `Random-K` Parity Audit (`lock_blank_logit=True`)

- **`gipformer15` (`K=64`, `mean_ablation`):** Iter 2 Row 7 originally ran with `lock_blank_logit=False`. Under matched `lock_blank_logit=True`, 5-seed Random-K gives `Overall_WER=17.82 ± 0.05%`, `CS_EN_WER=66.79 ± 0.31%`. Comparing Row 6 (`lock=True`) vs matched-lock Random-K (`lock=True`): `CS_EN delta = -0.75%` `[-1.80, +0.20]` (paired bootstrap `p=0.1596`, McNemar `+17/-9`, `p=0.1686`).
- **`vietnote78` (`K=16`, `zero_ablation`):** Iter 2 Row 7 originally ran with `lock_blank_logit=False`. Under matched `lock_blank_logit=True`, 5-seed Random-K gives `Overall_WER=15.64 ± 0.03%`, `CS_EN_WER=35.22 ± 0.12%`. Comparing Row 6 (`lock=True`) vs matched-lock Random-K (`lock=True`): `CS_EN delta = -0.09%` `[-0.52, +0.30]` (paired bootstrap `p=0.8210`, McNemar `+3/-2`, `p=1.0000`).

## 2. Iteration 2 -> Iteration 2.5 Delta & `VI_MONO` Residual Delta-L2 Penalty

- **Penalty Scaling Diagnosis:** An initial trial using `(delta ** 2).mean(dim=-1)` divided by `D=512`, reducing `0.2 * ||delta||^2 / 512` to `~0.0003` (`<0.05%` of `total_loss`), leaving `mean_delta_norm_vi=0.970` unpenalized and triggering early stopping at Epoch 2 (Held-out `Overall=15.99%`, `CS_EN=37.38%`, `VI_Macro=10.22%`). Switching `loss_delta_vi` to the exact vector squared-L2 norm `(delta[vi_mask] ** 2).sum(dim=-1)` places `lambda_delta_vi in [0.05, 0.2, 0.5]` on the same `O(0.1–0.5)` scale as `kl_loss`.

### `vietnote78` Probing-Set `--lambda-delta-vi` Sweep (`mlp_dim=2048, lambda_kl=1.0, max_vi_reg=+0.15%`)

| lambda_delta_vi | Best Epoch (Gate) | `mean_delta_norm_vi` | `mean_delta_norm_cs` | Ratio `VI/CS` | Probe Overall | Probe CS_EN | Probe VI_Macro | Winner |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 0.05 | 2 (PASS) | 0.7132 | 0.9393 | 0.7593 | 8.92% | 25.30% | 9.68% | YES |
| 0.2 | 6 (FAIL) | 0.5143 | 0.9354 | 0.5499 | 8.88% | 21.73% | 10.07% | no |
| 0.5 | 4 (PASS) | 0.3383 | 0.6196 | 0.5460 | 9.19% | 26.70% | 9.93% | no |

### Held-out Test Recovery: Iteration 2 -> Iteration 2.5 (`320` Utterances)

| Backbone | Version | Track B Config | Overall WER | CS_EN WER | LCR_ext | VI_N / VI_C / VI_S | VI_Macro (`Delta vs Track A`) | `delta_vi / delta_cs` | p_Overall | p_CS | p_CS_vs_RandK |
|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| vietnote78 | Track A | Row 1: Track A (Baseline) - No Hook | 15.77 | 41.78 | 7.29 | 7.34/12.39/7.67 | 9.13 (+0.00%) | — | — | — | — |
| vietnote78 | Iter 2 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 15.70 | 35.14 | 6.36 | 7.81/13.23/9.66 | 10.23 (+1.10%) | N/A | 0.8278 | <0.0001 | — |
| vietnote78 | Iter 2.5 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 15.84 | 38.22 | 6.08 | 7.18/12.87/9.40 | 9.82 (+0.69%) | 0.713 / 0.939 (0.76) | 0.7970 | <0.0001 | — |
| vietnote78 | Iter 2.5 Best Hook | Row 6: Track B + DeepJoinerMLP (steering [BEST]: steering, K=64, a=1.5, lock=False) | 15.80 | 38.04 | 5.98 | 7.29/12.71/9.40 | 9.80 (+0.67%) | — | 0.4920 | 0.7284 | 0.9346 |
| gipformer15 | Track A | Row 1: Track A (Baseline) - No Hook | 18.14 | 72.80 | 14.67 | 6.66/9.93/4.65 | 7.08 (+0.00%) | — | — | — | — |
| gipformer15 | Iter 2 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 17.86 | 67.10 | 10.09 | 6.87/11.08/6.29 | 8.08 (+1.00%) | N/A | 0.3916 | 0.0008 | — |
| gipformer15 | Iter 2.5 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 17.49 | 67.20 | 9.06 | 6.08/9.77/5.16 | 7.00 (-0.08%) | 0.792 / 1.026 (0.77) | 0.0196 | 0.0004 | — |
| gipformer15 | Iter 2.5 Best Hook | Row 6: Track B + DeepJoinerMLP (steering [BEST]: steering, a=0.5, lock=False) | 17.51 | 67.20 | 9.35 | 6.13/9.77/5.16 | 7.02 (-0.06%) | — | 0.6800 | 1.0000 | 1.0000 |

### Full Iteration 2.5 Held-out Matrix (`vietnote78`)

| Model | Track_Config | Overall_WER | Sub_Rate | Del_Rate | Ins_Rate | CS_EN_WER | LCR_strict | LCR_extended | VI_North | VI_Central | VI_South | VI_Macro | Mean_Blank_Logit_Drift | RTF | P95_Chunk_ms | Stability_Flag | RandomK_Lock_Flag | p_Overall_vs_Base | p_CS_vs_Base | p_CS_vs_RandomK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| vietnote78 | Row 1: Track A (Baseline) - No Hook | 15.77 | 8.42 | 4.56 | 2.79 | 41.78 | 3.83 | 7.29 | 7.34 | 12.39 | 7.67 | 9.13 | +0.0000 | 0.0233 | 23.83 | STABLE | — | — | — | — |
| vietnote78 | Row 2: Track A + Best Encoder Steering (steering, a=0.25, lock=False) | 15.72 | 8.36 | 4.56 | 2.80 | 41.96 | 3.65 | 7.10 | 7.34 | 12.19 | 7.56 | 9.03 | -0.0277 | 0.0214 | 21.22 | STABLE | — | 0.3020 | 0.2758 | 0.5840 |
| vietnote78 | Row 2: Track A + Best Encoder Steering (steering, a=0.25, lock=True) | 15.70 | 8.36 | 4.82 | 2.52 | 41.78 | 3.83 | 7.38 | 7.13 | 11.92 | 8.12 | 9.06 | -0.0278 | 0.0297 | 29.80 | STABLE | — | 0.6306 | 1.0000 | 1.0000 |
| vietnote78 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=False) | 40.15 | 15.20 | 18.75 | 6.21 | 60.47 | 6.45 | 13.83 | 31.97 | 37.87 | 32.14 | 33.99 | +0.5564 | 0.0240 | 24.85 | BLANK-UNSTABLE | — | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=True) | 24.84 | 9.49 | 11.04 | 4.31 | 48.78 | 4.21 | 10.28 | 15.78 | 22.32 | 16.30 | 18.13 | +0.2484 | 0.0288 | 27.50 | BLANK-UNSTABLE | — | <0.0001 | <0.0001 | <0.0001 |
| vietnote78 | Row 4: Track A + Random-K Base Joiner (5 seeds, K=1, mean_ablation) | 16.11 ± 0.65 | 8.37 ± 0.12 | 5.04 ± 0.96 | 2.70 ± 0.20 | 42.07 ± 0.60 | 3.72 ± 0.27 | 7.10 ± 0.21 | 7.45 ± 0.38 | 12.69 ± 0.69 | 8.43 ± 1.16 | 9.52 ± 0.74 | +0.5821 | 0.0226 | 22.87 | STABLE | — | 0.7212 | 1.0000 | — |
| vietnote78 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 15.84 | 7.94 | 5.37 | 2.53 | 38.22 | 3.92 | 6.08 | 7.18 | 12.87 | 9.40 | 9.82 | +0.0000 | 0.0334 | 28.90 | STABLE | — | 0.7970 | <0.0001 | — |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (zero_ablation: zero_ablation, K=64, lock=False) | 15.78 | 7.96 | 5.29 | 2.53 | 37.94 | 3.83 | 6.08 | 7.29 | 12.61 | 9.35 | 9.75 | +0.0203 | 0.0365 | 33.29 | STABLE | False | 0.3216 | 0.3424 | 0.5748 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (mean_ablation: mean_ablation, K=16, lock=False) | 15.84 | 7.95 | 5.33 | 2.55 | 38.04 | 3.92 | 6.08 | 7.23 | 12.87 | 9.40 | 9.83 | -0.0014 | 0.0368 | 33.64 | STABLE | False | 1.0000 | 0.7284 | 0.9346 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (steering [BEST]: steering, K=64, a=1.5, lock=False) | 15.80 | 7.95 | 5.28 | 2.58 | 38.04 | 3.83 | 5.98 | 7.29 | 12.71 | 9.40 | 9.80 | -0.0442 | 0.0381 | 34.81 | STABLE | False | 0.4920 | 0.7284 | 0.9346 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (conditional_gate: conditional_gate, K=64, a=1.5, th=1.067, lock=False) | 15.81 | 7.97 | 5.29 | 2.55 | 38.04 | 3.92 | 6.08 | 7.18 | 12.81 | 9.40 | 9.80 | -0.0314 | 0.0444 | 38.55 | STABLE | False | 0.6162 | 0.7284 | 0.9346 |
| vietnote78 | Row 6: Track B + DeepJoinerMLP (Accent-Protected Top-K: steering, K=64, a=1.0, accent_prot, lock=False) | 15.81 | 7.92 | 5.33 | 2.56 | 38.22 | 3.92 | 6.08 | 7.18 | 12.71 | 9.40 | 9.76 | -0.0456 | 0.0372 | 32.10 | STABLE | False | 0.5448 | 1.0000 | 0.7460 |
| vietnote78 | Row 6: Track B + Best DeepJoinerMLP (steering, K=64, a=1.5, lock=True) | 15.76 | 7.93 | 5.29 | 2.54 | 38.04 | 3.83 | 5.98 | 7.18 | 12.71 | 9.40 | 9.76 | -0.0442 | 0.0556 | 45.85 | STABLE | True | 0.0378 | 0.7284 | 0.9346 |
| vietnote78 | Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K=64, steering, lock=False) | 15.83 ± 0.02 | 7.92 ± 0.02 | 5.39 ± 0.04 | 2.52 ± 0.01 | 38.13 ± 0.11 | 3.92 ± 0.00 | 6.06 ± 0.04 | 7.19 ± 0.02 | 12.88 ± 0.04 | 9.41 ± 0.02 | 9.83 ± 0.02 | -0.0002 | 0.0366 | 32.55 | STABLE | False | 0.8548 | 0.7460 | — |
| vietnote78 | Row 8: Track B + Encoder Steering (steering, a=1.0, lock=False) | 16.00 | 7.82 | 5.69 | 2.50 | 38.13 | 3.74 | 5.98 | 7.34 | 13.60 | 9.40 | 10.11 | -0.3661 | 0.0353 | 32.91 | STABLE | False | 0.2190 | 0.9610 | 1.0000 |
| vietnote78 | Row 8: Track B + Encoder Steering (steering, a=1.0, lock=True) | 17.76 | 7.78 | 7.53 | 2.45 | 39.44 | 3.92 | 6.54 | 9.54 | 13.76 | 12.01 | 11.77 | -0.3750 | 0.0540 | 46.45 | BLANK-UNSTABLE | True | <0.0001 | 0.1514 | 0.1272 |
| vietnote78 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=False) | 15.78 | 7.92 | 5.32 | 2.54 | 37.76 | 3.65 | 5.70 | 7.39 | 12.81 | 9.25 | 9.82 | -0.4310 | 0.0377 | 33.86 | STABLE | False | 0.6084 | 0.3802 | 0.5040 |
| vietnote78 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=True) | 17.70 | 7.85 | 7.36 | 2.48 | 39.35 | 4.02 | 6.45 | 9.43 | 13.76 | 11.91 | 11.70 | -0.4402 | 0.0584 | 51.30 | BLANK-UNSTABLE | True | <0.0001 | 0.1650 | 0.1336 |

### Full Iteration 2.5 Held-out Matrix (`gipformer15`)

| Model | Track_Config | Overall_WER | Sub_Rate | Del_Rate | Ins_Rate | CS_EN_WER | LCR_strict | LCR_extended | VI_North | VI_Central | VI_South | VI_Macro | Mean_Blank_Logit_Drift | RTF | P95_Chunk_ms | Stability_Flag | RandomK_Lock_Flag | p_Overall_vs_Base | p_CS_vs_Base | p_CS_vs_RandomK |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gipformer15 | Row 1: Track A (Baseline) - No Hook | 18.14 | 10.12 | 4.16 | 3.86 | 72.80 | 2.80 | 14.67 | 6.66 | 9.93 | 4.65 | 7.08 | +0.0000 | 0.0193 | 21.59 | STABLE | — | — | — | — |
| gipformer15 | Row 2: Track A + Best Encoder Steering (steering, a=1.0, lock=False) | 18.02 | 10.16 | 3.98 | 3.88 | 71.96 | 2.90 | 14.86 | 6.55 | 9.93 | 4.65 | 7.04 | -0.2477 | 0.0200 | 22.69 | STABLE | — | 0.0900 | 0.0202 | 0.0078 |
| gipformer15 | Row 2: Track A + Best Encoder Steering (steering, a=1.0, lock=True) | 18.27 | 9.93 | 4.78 | 3.57 | 73.55 | 2.62 | 14.02 | 6.55 | 10.03 | 5.11 | 7.23 | -0.2493 | 0.0262 | 27.60 | STABLE | — | 0.3008 | 0.2144 | 0.7004 |
| gipformer15 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=False) | 18.22 | 9.94 | 4.56 | 3.72 | 74.67 | 2.62 | 15.42 | 6.55 | 9.93 | 4.80 | 7.09 | +0.0517 | 0.0216 | 22.85 | STABLE | — | 0.4874 | 0.0008 | 0.0254 |
| gipformer15 | Row 3: Track A + Best Base Joiner (mean_ablation, K=1, lock=True) | 18.04 | 10.04 | 4.21 | 3.79 | 72.90 | 2.80 | 15.14 | 6.45 | 9.82 | 4.60 | 6.96 | +0.0389 | 0.0284 | 28.03 | STABLE | — | 0.3120 | 0.9306 | 0.4832 |
| gipformer15 | Row 4: Track A + Random-K Base Joiner (5 seeds, K=1, mean_ablation) | 18.15 ± 0.05 | 9.99 ± 0.15 | 4.37 ± 0.21 | 3.79 ± 0.06 | 73.44 ± 0.77 | 2.71 ± 0.07 | 14.67 ± 0.53 | 6.60 ± 0.06 | 9.92 ± 0.04 | 4.67 ± 0.06 | 7.06 ± 0.05 | +0.0001 | 0.0216 | 23.23 | STABLE | — | 0.9324 | 0.1926 | — |
| gipformer15 | Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook | 17.49 | 9.97 | 4.05 | 3.47 | 67.20 | 2.99 | 9.06 | 6.08 | 9.77 | 5.16 | 7.00 | +0.0000 | 0.0354 | 36.40 | STABLE | — | 0.0196 | 0.0004 | — |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (zero_ablation: zero_ablation, K=1, lock=False) | 17.47 | 9.96 | 4.04 | 3.47 | 67.01 | 2.99 | 9.35 | 6.08 | 9.77 | 5.16 | 7.00 | -0.0045 | 0.0356 | 34.33 | STABLE | False | 0.2684 | 0.2684 | 0.4536 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (mean_ablation: mean_ablation, K=1, lock=False) | 17.49 | 9.98 | 4.04 | 3.47 | 67.10 | 2.99 | 9.16 | 6.08 | 9.77 | 5.16 | 7.00 | +0.0003 | 0.0354 | 32.26 | STABLE | False | 1.0000 | 0.7866 | 0.8376 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (steering [BEST]: steering, a=0.5, lock=False) | 17.51 | 9.98 | 4.01 | 3.52 | 67.20 | 3.27 | 9.35 | 6.13 | 9.77 | 5.16 | 7.02 | -0.0499 | 0.0378 | 34.38 | STABLE | False | 0.6800 | 1.0000 | 1.0000 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (conditional_gate: conditional_gate, a=0.5, th=1.037, lock=False) | 17.51 | 9.99 | 4.00 | 3.52 | 67.20 | 3.18 | 9.35 | 6.13 | 9.77 | 5.16 | 7.02 | -0.0438 | 0.0463 | 40.47 | STABLE | False | 0.6800 | 1.0000 | 1.0000 |
| gipformer15 | Row 6: Track B + DeepJoinerMLP (Accent-Protected Top-K: mean_ablation, K=4, accent_prot, lock=False) | 17.49 | 9.97 | 4.05 | 3.47 | 67.01 | 2.99 | 9.06 | 6.08 | 9.77 | 5.16 | 7.00 | -0.0020 | 0.0355 | 32.35 | STABLE | False | 1.0000 | 0.4532 | 0.5394 |
| gipformer15 | Row 6: Track B + Best DeepJoinerMLP (steering, a=0.5, lock=True) | 17.49 | 9.95 | 4.07 | 3.47 | 67.10 | 3.27 | 9.35 | 6.13 | 9.82 | 5.21 | 7.05 | -0.0499 | 0.0554 | 46.30 | STABLE | True | 1.0000 | 0.7888 | 0.8250 |
| gipformer15 | Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K=4, mean_ablation, lock=False) | 17.49 ± 0.01 | 9.98 ± 0.01 | 4.03 ± 0.03 | 3.48 ± 0.01 | 67.12 ± 0.10 | 3.05 ± 0.05 | 9.01 ± 0.05 | 6.10 ± 0.03 | 9.74 ± 0.07 | 5.16 ± 0.00 | 7.00 ± 0.03 | +0.0002 | 0.0362 | 34.56 | STABLE | False | 1.0000 | 1.0000 | — |
| gipformer15 | Row 8: Track B + Encoder Steering (steering, a=1.5, lock=False) | 17.40 | 9.94 | 3.99 | 3.47 | 66.26 | 2.90 | 9.06 | 6.08 | 9.82 | 5.26 | 7.05 | -0.2897 | 0.0370 | 37.37 | STABLE | False | 0.4344 | 0.1204 | 0.1156 |
| gipformer15 | Row 8: Track B + Encoder Steering (steering, a=1.5, lock=True) | 17.80 | 9.78 | 4.86 | 3.17 | 67.85 | 3.18 | 8.69 | 6.29 | 10.14 | 5.72 | 7.38 | -0.2908 | 0.0540 | 47.16 | STABLE | True | 0.0962 | 0.4784 | 0.4802 |
| gipformer15 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=False) | 17.36 | 10.01 | 3.89 | 3.46 | 66.08 | 2.90 | 9.44 | 6.08 | 9.77 | 5.31 | 7.05 | -0.3396 | 0.0370 | 34.78 | STABLE | False | 0.2222 | 0.0490 | 0.0552 |
| gipformer15 | Row 9: Track B + Joint (Encoder + DeepJoiner, lock=True) | 17.83 | 9.82 | 4.86 | 3.15 | 68.04 | 3.27 | 8.97 | 6.34 | 10.08 | 5.72 | 7.38 | -0.3409 | 0.0624 | 59.45 | STABLE | True | 0.0638 | 0.3548 | 0.3528 |

## 3. `vietnote78` Offline (`chunk=-1`) vs True Causal Streaming (`chunk=16, left=128`) Parity

| Decode Mode | Track Config | Chunk (`frames / ms`) | Left Context | Overall WER | CS_EN WER | LCR_ext | VI_N / VI_C / VI_S | VI_Macro | Del Rate | RTF | P95 Chunk (ms) | Status |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| Offline | Track A Baseline | -1 (full) | -1 | 15.77 | 41.78 | 7.29 | 7.34/12.39/7.67 | 9.13 | 4.56 | 0.0233 | 23.83 | STABLE |
| Offline | Track B Iter 2.5 (No Hook) | -1 (full) | -1 | 15.84 | 38.22 | 6.08 | 7.18/12.87/9.40 | 9.82 | 5.37 | 0.0334 | 28.90 | STABLE |
| Streaming | vietnote78 Track A Baseline (Streaming chunk=16) | 16 (320 ms) | 128 | 17.75 | 43.08 | 9.44 | 8.91/14.55/9.10 | 10.85 | 5.25 | 0.0205 | 11.05 | STABLE |
| Streaming | vietnote78 Track B Iter 2.5 (Streaming chunk=16, No Hook) | 16 (320 ms) | 128 | 18.27 | 41.03 | 8.88 | 9.17/15.49/10.63 | 11.77 | 6.26 | 0.0325 | 15.02 | STABLE |
| Streaming | vietnote78 Track B Iter 2.5 + Best DeepJoiner Hook (steering, K=64, lock=False, Streaming chunk=16) | 16 (320 ms) | 128 | 18.22 | 40.84 | 8.97 | 9.17/15.39/10.53 | 11.70 | 6.11 | 0.0383 | 19.09 | STABLE |
