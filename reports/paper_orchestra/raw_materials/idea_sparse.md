# Adapting VietNote-Zipformer-78M to Vietnamese–English code-switching

## Research question

Can a small mixed-speech fine-tuning set and weight interpolation reduce errors on English terms embedded in Vietnamese speech while retaining monolingual Vietnamese accuracy?

## Approach

Compare the released VietNote pretrained model with two exploratory adaptations trained on the same 10-hour mixture. VE02 fine-tunes without the VE03-A lower-encoder freeze. VE03-A freezes the embedding and encoder stages 0–2. The two reported candidates interpolate the epoch-1 averaged weights with the released checkpoint using 65% adapted and 35% original weights. Evaluate each candidate against the matched pretrained model in Sherpa-ONNX offline and streaming modes at FP32 and INT8.

## Paper scope

Write an empirical research draft in English, with an abstract, introduction, related work, methods, results, and limitations. Use the experimental log for dataset descriptions, results, and statistical interpretation. Include the supplied CS-WER figure. The interim CS development set was used to select candidates. The source-disjoint diagnostic has 72 human-verified utterances and was also scored during candidate screening. The runs use one training seed. Scope claims to these experiments. Any comparison with VE02 is descriptive unless a direct paired comparison is available. Leave author identities and affiliations for the research team to supply.

## Literature anchors

- VietNote model and inference implementation. [Upstream model repository](https://github.com/kaisye/vietnote-asr)
- Zipformer encoder architecture. [Zipformer paper](https://arxiv.org/abs/2310.11230)
- Weight-space interpolation. [WiSE-FT paper](https://arxiv.org/abs/2109.01903)
- Vietnamese–English code-switching in medical speech. [ViMedCSS paper](https://aclanthology.org/2026.lrec-1.445/)
- Conversational Vietnamese speech with upstream pseudo-labels. [VietSuperSpeech paper](https://arxiv.org/abs/2603.01894)
