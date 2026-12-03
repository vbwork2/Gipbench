# Cross-benchmark evidence for PaperOrchestra

The initial development results appear below the expanded benchmark tables. The locked benchmark comparisons use matched offline FP32 decoding with modified beam 4 on CPU. Paired differences are VE03-A minus pretrained in percentage points.

## Benchmark construction and adaptation recipe

GIPBench locks stable IDs, references, audio SHA-256 and the scoring profile. G0 contains 4,400 test utterances. C1 selects 1,260 of those clips from the four G-Group sources using 445 reviewed terminology decisions and nine sentence-level decisions. C0 uses the 658 ViMedCSS hard clips, with 388 source-video overlaps and 270 source-video-disjoint clips relative to ViMedCSS train. E0 v1.1 locks 32,203 utterances across 11 public evaluation splits.

VE02 and VE03-A train with Icefall FP16, ScaledAdam, the Eden schedule, base learning rate 0.0005, seed 0 and dynamic batches with a 48-second audio budget. There are 2,698 optimizer steps across three epochs on the same 4,841-utterance mixture. VE02 updates all 77.69M parameters. VE03-A updates 59.29M parameters while freezing the embedding and first three encoder stacks. WiSE-FT uses 65% epoch-one averaged weights plus 35% pretrained weights. The second-round dev screen uses at most 27.59% CS-WER and at most 1.33 English-like insertions per 100 Vietnamese utterances.

An earlier separate method uses VE02 and Whisper large-v3 hypotheses. The local alignment/splice variant replaces selected divergent spans when Whisper offers new English-like tokens that pass similarity and length checks. The earlier model-assisted version uses GPT-4o-mini and output validity guards. They scored 46.61% and 46.78% C1 CS-WER respectively.

## GIPBench locked tracks

| Track (utterances) | Metric | Pretrained | VE02 | VE03-A | VE03-A delta [95% CI] |
| --- | --- | --- | --- | --- | --- |
| G0 (4,400) | WER | 17.94 | 17.60 | 17.68 | -0.26 [-0.46, -0.06] |
| C1 (1,260) | WER | 25.87 | 25.10 | 25.06 | -0.80 [-1.21, -0.43] |
| C1 (1,260) | CS-WER | 54.59 | 54.15 | 53.29 | -1.30 [-2.80, +0.14] |
| C1 (1,260) | CS-WER S+D | 40.58 | 41.71 | 41.60 | +1.03 [+0.00, +1.99] |
| C1 (1,260) | Term recall | 53.82 | 53.16 | 52.83 | -1.00 [-2.05, +0.00] |
| C0 v1.1 (658) | WER | 18.65 | 18.74 | 18.62 | -0.03 [-0.30, +0.24] |
| C0 v1.1 (658) | CS-WER | 80.57 | 81.18 | 81.48 | +0.92 [-1.39, +2.90] |
| C0 v1.1 (658) | CS-WER S+D | 66.56 | 68.09 | 68.48 | +1.91 [+0.67, +3.33] |
| C0, video disjoint (270) | CS-WER | 82.35 | 80.00 | 80.94 | -1.41 [-6.28, +2.81] |
| C0, video disjoint (270) | CS-WER S+D | 68.00 | 68.94 | 69.41 | +1.41 [-0.58, +3.66] |

## G0 per-source WER (%)

| Test set | Utterances | Pretrained | VE02 | VE03-A | VE03-A delta [95% CI] |
| --- | --- | --- | --- | --- | --- |
| VIVOS | 760 | 5.54 | 5.61 | 5.61 | +0.06 [-0.14, +0.24] |
| Common Voice vi 27 | 1,593 | 8.78 | 8.30 | 8.63 | -0.15 [-0.37, +0.06] |
| G-Group tech | 508 | 26.38 | 25.82 | 25.60 | -0.78 [-1.37, -0.15] |
| G-Group edu | 495 | 26.19 | 25.48 | 25.48 | -0.71 [-1.38, -0.05] |
| G-Group finance | 529 | 26.65 | 27.04 | 26.92 | +0.27 [-0.26, +0.86] |
| G-Group pubadmin | 515 | 26.13 | 25.36 | 25.62 | -0.51 [-1.20, +0.20] |

## Public test splits scored by VietNote 1.3 SyER (%)

| Test set | Utterances | Pretrained | VE02 | VE03-A | VE03-A delta [95% CI] |
| --- | --- | --- | --- | --- | --- |
| FLEURS vi | 857 | 5.71 | 5.76 | 5.76 | +0.05 [-0.08, +0.17] |
| VIVOS | 760 | 5.57 | 5.65 | 5.65 | +0.08 [-0.13, +0.26] |
| FLEURS + VIVOS | 1,617 | 5.68 | 5.73 | 5.73 | +0.06 |
| VietMed | 3,437 | 13.56 | 13.77 | 13.91 | +0.35 [+0.01, +0.59] |
| GigaSpeech2 vi | 4,422 | 9.67 | 9.03 | 9.10 | -0.57 [-0.66, -0.47] |

## Public test splits scored by GIPBench (WER / CER, %)

| Test set | Utterances | Pretrained | VE02 | VE03-A | VE03-A delta [95% CI] |
| --- | --- | --- | --- | --- | --- |
| FLEURS vi | 857 | 5.56 / 3.23 | 5.67 / 3.24 | 5.65 / 3.26 | +0.09 [-0.02, +0.20] |
| VIVOS | 760 | 5.54 / 2.78 | 5.61 / 2.69 | 5.61 / 2.72 | +0.06 [-0.14, +0.24] |
| VietMed | 3,437 | 13.56 / 10.88 | 13.77 / 11.22 | 13.91 / 11.39 | +0.35 [+0.01, +0.59] |
| GigaSpeech2 vi | 4,422 | 9.62 / 5.67 | 8.98 / 5.34 | 9.05 / 5.41 | -0.57 [-0.66, -0.47] |

## FLEURS finished text (same post-processing for all models)

| Model | Full WER | Cased WER | SyER |
| --- | --- | --- | --- |
| Pretrained | 12.43 | 9.33 | 5.71 |
| VE02 | 12.45 | 9.39 | 5.76 |
| VE03-A | 12.42 | 9.34 | 5.76 |

## Reproducibility

`benchmark_results.json` holds the exact scores, benchmark and hypothesis hashes, model identity and the decoding settings. The plaintext public and GIPBench numbers use separate reference normalization rules. G0 includes the 760 VIVOS utterances. The standalone model-card CS dev split and 400-utterance API subsets are publication-only evidence.

The local decode entry point is `scripts/experiments/decode_vietnote_offline.py` with the locked manifests, VE03-A model directory `data/work/vietnote/runs/ve03a_wise065/confirm/export/offline`, and `--beam 4 --threads 4 --max-single-sec 40 --chunk-sec 20`. GIPBench scores can be reproduced with `python -m gipbench.bench.evaluate --mode final` and the matching baseline hypotheses. The public raw-ASR SyER uses `vnasr.text.normalize_text` version 1.3 on the same references and hypotheses. The written-text evaluation uses `scripts/score_written.py` from VietNote ASR.

## Earlier development runs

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
