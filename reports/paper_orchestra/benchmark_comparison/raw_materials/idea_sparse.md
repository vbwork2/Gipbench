# VietNote fine-tuning across GIPBench and public benchmarks

Report a VietNote-Zipformer-78M adaptation study for Vietnamese-English code-switching. Use the GIPBench locked general and mixed-speech tracks and the public test splits named in the VietNote model card. Compare the released model against VE03-A (`ve03a_wise065`), the single-model checkpoint selected on development data before the cross-benchmark run, and use VE02 as a trained comparator where evaluated.

- GIPBench G0 contains six general-ASR sources, C1 covers naturally mixed Vietnamese-English across four domains, and C0 v1.1 covers medical code-switching with a source-video overlap flag.
- The matched public test splits are FLEURS Vietnamese, VIVOS, VietMed and GigaSpeech2 Vietnamese. Report the raw-ASR comparison under both GIPBench and VietNote normalization, and document how it relates to the streaming figures in the public model card.
- The code-switching dev set in the VietNote model card and GIPBench dev and test sets are distinct. Report published-only protocols and any re-evaluation limitations explicitly. Report the finished-text FLEURS setting separately from raw ASR.
- Report paired confidence intervals, distinguish checkpoint selection from full-benchmark measurement, and describe the observable trade-off between code-switch accuracy and Vietnamese regression. Describe optional two-decoder fusion only when it helps interpret the single-checkpoint results.

Explain the construction of frozen manifests, the human-reviewed tags in C1, how C1 overlaps G0, and how C0 marks source-video overlap. Document the training mixture, loss and hardware settings, the two freezing recipes, the running average selected at epoch 1, the WiSE-FT formula and screening criteria, as well as ONNX export and matched scoring. Include the earlier VE02 plus Whisper local `align_splice` and LLM-assisted `llm_ger` as separate already-measured inference methods.

The report should have an abstract, an introduction that states the research question and evaluation contribution, related work, method and data, evaluation protocol and results, limitations and conclusion, and enough provenance to reproduce the comparisons. Use the experimental log as the only source of local scores. Literature may support factual background.
