# VietNote code-switching adaptation experiments

## Training

The local `conventional_real_cs_local` mixture contains 4,841 utterances and 10.0039 hours of unique audio. Duration by category is 4.0005 hours of intra-sentence code-switching, 2.0011 hours of conversational Vietnamese, and 4.0023 hours of read Vietnamese. The code-switching portion combines ViMedCSS, VietSuperSpeech, and DataHive audio and includes human labels and pseudo-labels. The exploratory experiment uses pretrained VietNote-Zipformer-78M as initialization, ScaledAdam, base learning rate 0.0005, `warm_step=0`, FP16 training, and seed 0. VE03-A freezes 18,392,078 parameters in the encoder embedding and stages 0–2 and updates 59,294,697 parameters. Both candidates use the average from epoch 1 and weight interpolation with `alpha=0.65` on the adapted weights.

## Evaluation

| Set | Utterances | Hours | English reference tokens | Bootstrap clusters | Role |
|---|---:|---:|---:|---:|---|
| `dev_interim_cs@1` | 323 | 1.1833 | 550 | 61 | Interim CS development and candidate screening |
| `dev_diag_cs_verified` | 72 | 0.1453 | 150 | 67 | Human-verified source-disjoint diagnostic also scored during screening |
| `dev_v2_vi@1` | 1,691 | 9.0599 | 0 | 1,219 | Full Vietnamese evaluation in offline FP32 and INT8 |

WER measures word substitutions, deletions, and insertions per reference word. CS-WER uses errors assigned to English spans and divides by English reference tokens. Term recall uses matched reference term occurrences. Boundary insertions are reported per 100 English reference tokens. Unintended English-like tokens on monolingual Vietnamese are reported per 100 Vietnamese-only utterances. Confidence intervals are paired percentile cluster-bootstrap intervals over `unit` (1,000 resamples, seed 0). Rates are percentages unless otherwise specified. Deltas are candidate minus pretrained in percentage points and are rounded separately from rates.

## Interim CS-WER results

| Mode | Pretrained | VE02 + WiSE-FT | VE03-A + WiSE-FT | VE03-A delta | VE03-A 95% CI |
|---|---:|---:|---:|---:|---:|
| Offline FP32 | 39.09 | 29.09 | 25.45 | -13.64 | [-18.41, -9.38] |
| Offline INT8 | 39.45 | 26.73 | 26.55 | -12.91 | [-17.25, -8.82] |
| Streaming FP32 | 41.09 | 32.00 | 31.09 | -10.00 | [-15.09, -5.30] |
| Streaming INT8 | 38.55 | 28.91 | 27.64 | -10.91 | [-15.87, -6.62] |

In offline FP32, VE03-A increased term recall from 80.48% to 86.45% (delta +5.98 points, 95% CI [+3.71, +8.02]) and lowered the boundary insertion rate from 19.45 to 11.45 per 100 English reference tokens (delta -8.00, 95% CI [-11.11, -4.79]). The interim CS set was used to select candidates, and these intervals do not account for selection or across-seed variability.

## Vietnamese WER results

| Mode | Pretrained | VE03-A + WiSE-FT | Delta | 95% CI |
|---|---:|---:|---:|---:|
| Offline FP32 | 9.20 | 9.16 | -0.043 | [-0.113, +0.022] |
| Offline INT8 | 9.90 | 9.77 | -0.136 | [-0.251, -0.024] |

In offline FP32, unintended English-like tokens increased from 0.83 to 1.18 per 100 Vietnamese-only utterances (delta +0.355, 95% CI approximately [0.000, +0.758]).

## Source-disjoint diagnostic CS-WER results

| Mode | Pretrained | VE03-A + WiSE-FT | Delta | 95% CI |
|---|---:|---:|---:|---:|
| Offline FP32 | 74.67 | 74.67 | 0.00 | [-7.41, +6.90] |
| Offline INT8 | 74.00 | 79.33 | +5.33 | [-3.39, +15.05] |
| Streaming FP32 | 75.33 | 75.33 | 0.00 | [-8.94, +6.49] |
| Streaming INT8 | 83.33 | 82.00 | -1.33 | [-10.00, +5.71] |

The diagnostic intervals all span zero. Generalization to new sources and domains remains an open question. The exploratory VE03-A labels and results differ from the separate GipBench V03 research gate. The offline screening rule used Vietnamese retention and a ceiling on unintended English-like tokens alongside interim CS-WER. A screening comparison found that VE04-A reached 21.64% interim CS-WER but produced 2.33 unintended English-like tokens per 100 Vietnamese screening utterances, compared with 1.33 for VE03-A. These are screening results on the 300-utterance Vietnamese subset, distinct from the full-set Vietnamese results above.

## Local provenance

- `configs/model/experiments/vietnote_ve03a_freeze_low_enc.yaml`
- `data/work/vietnote/corpus/mixtures/conventional_real_cs_local/verification.json`
- `data/work/vietnote/runs/ve03a_freeze_low_enc/training_report.json`
- `data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json`
- `data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/confirm_report.json`
- `scripts/dataset/run_vietnote_cs_ft.py` and `src/gipbench/core/evalstats.py`
