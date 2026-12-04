# VietNote-Zipformer-78M: DeepJoinerMLP & Code-Switching Neuron Probing Report

## 1. Experiment Provenance & Guardrails
- **Model:** `Kaisye/VietNote-Zipformer-78M-Streaming` (`vocab_size=6144`, `blank_id=0`, `params=77,686,775`)
- **Held-out Test Set:** `320` utterances (`S_VI_ACCENT`, `S_EN_VI_ACCENT`, `S_CS_MIX`), strictly speaker-disjoint and hash-disjoint from Train and Probing.
- **No Test Leakage:** All $K$, $\alpha$, `v_steer`, `mu_pass`, and `conditional_gate` thresholds were calibrated strictly on the Probing Set (`exp/deepjoiner/probing/calibrated_configs.json`).
- **Blank Instability Guardrail:** Any intervention increasing `Deletion_Rate` by more than `+1.5%` absolute relative to its Track's No-Hook baseline is flagged `BLANK-UNSTABLE`.
- **Latency Measurement:** `RTF` and `P95_Chunk_Latency_ms` (640 ms chunks) measured with uncached single-utterance streaming decode over 24 representative Held-out Test utterances (8 per stratum).

## 2. Held-out Test Set Evaluation Matrix (Without & With `--lock-blank-logit`)

| Row Group | Configuration | Lock Blank | Overall WER (%) | Sub / Del / Ins | CS_EN WER (%) | LCR (%) | VI North / Central / South WER (%) | Del Rate (%) | Blank Logit Drift | RTF | P95 Chunk (ms) | Status |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1. Track A Baseline | Track A (Baseline VietNote-78M) - No Hook | False | 17.13 | 812 / 431 / 267 | 44.02 | 4.77 | 7.97 / 13.76 / 8.99 | 4.89 | +0.0000 | 0.0205 | 20.91 | STABLE |
| 2. Track A + Encoder Hook | Track A + Best Encoder (mean_ablation) | False | 16.96 | 816 / 412 / 267 | 43.83 | 5.70 | 8.07 / 13.65 / 8.23 | 4.67 | +0.1415 | 0.0211 | 21.64 | STABLE |
| 2. Track A + Encoder Hook | Track A + Best Encoder (mean_ablation) | True | 92.20 | 1128 / 176 / 6824 | 48.04 | 12.80 | 80.56 / 99.06 / 79.77 | 2.00 | +0.2855 | 0.0270 | 26.11 | STABLE |
| 2. Track A + Encoder Hook | Track A + Best Encoder (steering) | False | 16.90 | 777 / 445 / 268 | 43.46 | 5.05 | 7.97 / 13.71 / 8.28 | 5.05 | -0.7195 | 0.0213 | 23.58 | STABLE |
| 2. Track A + Encoder Hook | Track A + Best Encoder (steering) | True | 84.86 | 1308 / 302 / 5871 | 50.56 | 12.71 | 60.17 / 84.93 / 78.23 | 3.43 | -0.8261 | 0.0276 | 27.73 | STABLE |
| 3. Track A + Joiner Hook | Track A + Best Joiner (mean_ablation) | False | 87.28 | 2667 / 540 / 4488 | 61.87 | 12.62 | 90.20 / 79.20 / 85.64 | 6.12 | +0.3157 | 0.0284 | 31.67 | STABLE |
| 3. Track A + Joiner Hook | Track A + Best Joiner (mean_ablation) | True | 76.08 | 2436 / 2148 / 2123 | 61.68 | 12.71 | 67.45 / 67.17 / 65.20 | 24.36 | -1.6463 | 0.0285 | 30.71 | BLANK-UNSTABLE |
| 3. Track A + Joiner Hook | Track A + Best Joiner (steering) | False | 17.48 | 784 / 531 / 226 | 44.49 | 4.77 | 8.07 / 14.08 / 10.07 | 6.02 | +3.7845 | 0.0233 | 23.70 | STABLE |
| 3. Track A + Joiner Hook | Track A + Best Joiner (steering) | True | 18.38 | 911 / 174 / 535 | 43.36 | 5.79 | 9.12 / 15.34 / 8.53 | 1.97 | +3.7845 | 0.0283 | 26.97 | STABLE |
| 7. Control Check | Control: Track A Random-K Joiner Ablation | False | 18.27 | 804 / 586 / 221 | 45.89 | 4.49 | 8.80 / 15.18 / 10.47 | 6.65 | +1.6539 | 0.0225 | 23.94 | BLANK-UNSTABLE |
| 7. Control Check | Control: Track A Random-K Joiner Ablation | True | 28.61 | 947 / 769 / 806 | 50.19 | 5.05 | 15.41 / 28.57 / 19.98 | 8.72 | +0.0209 | 0.0276 | 25.87 | BLANK-UNSTABLE |
| 4. Track B Baseline | Track B (VietNote + DeepJoinerMLP) - No Hook | False | 18.00 | 830 / 396 / 361 | 38.78 | 4.86 | 9.38 / 15.97 / 9.71 | 4.49 | +0.0000 | 0.0339 | 32.60 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (zero_ablation) | False | 17.97 | 845 / 355 / 384 | 38.88 | 5.14 | 8.91 / 15.86 / 9.76 | 4.03 | -0.0761 | 0.0344 | 30.91 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (zero_ablation) | True | 18.00 | 840 / 375 / 372 | 39.06 | 5.14 | 9.17 / 16.12 / 9.61 | 4.25 | -0.0789 | 0.0536 | 45.88 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (mean_ablation) | False | 17.96 | 837 / 377 / 369 | 38.51 | 5.05 | 8.96 / 16.12 / 9.81 | 4.28 | -0.0249 | 0.0354 | 33.80 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (mean_ablation) | True | 17.97 | 825 / 391 / 368 | 38.41 | 5.14 | 9.17 / 16.23 / 9.61 | 4.43 | -0.0240 | 0.0542 | 50.95 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (steering) | False | 18.60 | 857 / 353 / 430 | 38.51 | 5.33 | 9.80 / 16.60 / 10.07 | 4.00 | +0.0959 | 0.0349 | 32.43 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (steering) | True | 18.62 | 854 / 334 / 454 | 38.41 | 5.23 | 9.91 / 16.49 / 9.96 | 3.79 | +0.0950 | 0.0544 | 47.75 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (conditional_gate) | False | 18.32 | 851 / 377 / 387 | 38.60 | 5.23 | 9.75 / 16.28 / 9.86 | 4.28 | +0.0598 | 0.0497 | 55.65 | STABLE |
| 5. Track B + DeepJoinerMLP Hook | Track B + DeepJoinerMLP (conditional_gate) | True | 18.41 | 852 / 369 / 402 | 38.78 | 5.33 | 9.85 / 16.39 / 9.81 | 4.19 | +0.0572 | 0.0648 | 58.63 | STABLE |
| 6. Track B + Accent-Protected | Track B + Accent-Protected Top-K | False | 18.05 | 830 / 394 / 367 | 38.69 | 4.95 | 9.54 / 16.07 / 9.61 | 4.47 | -0.0052 | 0.0376 | 36.23 | STABLE |
| 6. Track B + Accent-Protected | Track B + Accent-Protected Top-K | True | 18.02 | 829 / 396 / 364 | 38.51 | 4.95 | 9.49 / 16.07 / 9.61 | 4.49 | -0.0051 | 0.0571 | 52.18 | STABLE |
| 7. Control Check | Control: Track B Random-K DeepJoinerMLP Ablation | False | 17.92 | 822 / 410 / 348 | 38.69 | 4.86 | 9.22 / 15.81 / 9.66 | 4.65 | +0.1354 | 0.0347 | 31.66 | STABLE |
| 7. Control Check | Control: Track B Random-K DeepJoinerMLP Ablation | True | 17.98 | 832 / 384 / 369 | 38.60 | 4.95 | 9.33 / 15.70 / 9.76 | 4.36 | +0.1335 | 0.0542 | 47.21 | STABLE |

## 3. Diagnostic Findings
- **Track A Baseline:** Overall WER = `17.13%`, CS_EN WER = `44.02%`, LCR = `4.77%`, VI Macro WER = `10.24%`.
- **Track B (DeepJoinerMLP, No Hook):** Overall WER = `18.00%`, CS_EN WER = `38.78%`, LCR = `4.86%`, VI Macro WER = `11.69%`.
- **Blank Instability Summary:** 3 run(s) flagged `BLANK-UNSTABLE` across all Track A and Track B sweeps.
  - `Track A + Best Joiner (mean_ablation)` (`lock_blank=True`): Del Rate = `24.36%`, Drift = `-1.6463`.
  - `Control: Track A Random-K Joiner Ablation` (`lock_blank=False`): Del Rate = `6.65%`, Drift = `+1.6539`.
  - `Control: Track A Random-K Joiner Ablation` (`lock_blank=True`): Del Rate = `8.72%`, Drift = `+0.0209`.

## 4. DeepJoinerMLP Training Trajectory (Probing Set Validation)

| Stage | Epoch | Total Loss | L1 Sparsity | Probe Overall WER (%) | Probe CS_EN WER (%) | Probe LCR (%) | Probe VI Macro WER (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| warm_start | 0 | 0.0000 | 0.0000 | 10.40 | 29.30 | 2.60 | 10.59 |
| stage1 | 1 | 1.5155 | 0.1172 | 13.73 | 33.51 | 3.13 | 15.27 |
| stage1 | 2 | 1.3171 | 0.1241 | 11.12 | 26.70 | 2.92 | 11.68 |
| stage1 | 3 | 1.2798 | 0.1269 | 13.69 | 35.03 | 2.60 | 15.65 |
| stage1 | 4 | 1.1421 | 0.1319 | 10.94 | 24.97 | 2.92 | 13.00 |
| stage1 | 5 | 1.1514 | 0.1373 | 11.80 | 25.62 | 3.46 | 12.98 |
| stage1 | 6 | 1.0495 | 0.1420 | 12.27 | 26.70 | 3.03 | 14.41 |
| stage2 | 1 | 1.1902 | 0.1261 | 11.90 | 29.30 | 2.60 | 14.16 |
| stage2 | 2 | 1.0388 | 0.1253 | 11.19 | 26.49 | 2.38 | 12.85 |
