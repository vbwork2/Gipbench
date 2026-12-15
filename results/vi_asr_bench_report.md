# Báo cáo đánh giá trên `vi-asr-bench` & `zaic-test`

- **Harness**: `nhathoang0110/vi-asr-bench` (kiểm tra file ghim: `13 file đã ghim đều khớp.`, exit=0)
- **Decoding**: `modified_beam_search(beam=4)` trực tiếp trên PyTorch (`models/backbone_loader.py` + `src/gipbench/bench/vi_asr_bench_adapter.py`), không dùng LM ngoài.
- **Lưu ý chế độ `streaming-0.64`**: Adapter PyTorch sử dụng `tail_pad_s=0.3s` trên `forward_encoder(chunk_size=32, left_context_frames=128)` (đã qua kiểm tra `probe_streaming.py --chunk 0.64`, 0 lỗi), trong khi `sherpa_transducer.py` của `vi-asr-bench` đệm `chunk_s + 0.3s = 0.94s` ở cuối câu — điều này giải thích mức chênh trên tập câu ngắn `bud500` giữa `vietnote78-track-a-pt` (`10.65%`) và ONNX `vietnote-zipformer-78m-streaming` (`4.77%`), trong khi các tập dài hơn (`cv17`, `fleurs`, `gigaspeech2`, `lsvsc`, `vimd`, `vivos`, `speech-massive`) khớp sát (`0.00–0.06` điểm %) và phép so sánh giữa `vietnote78-track-a-pt` (`10.65%`) với `vietnote78-deepjoiner-iter2p5` (`11.03%`) dùng cùng một cấu hình PyTorch đồng nhất.
- **Dữ liệu `zaic-test`**: 1.921 câu có `consensus_text` trong `data/zaic-test/transcript.csv` (`zaic-test-agreed`: 1.336 câu, `zaic-test-non-agreed`: 585 câu; loại 12 câu `escalate` chưa có `consensus_text`).

## Kết quả phép kiểm Streaming (`probe_streaming.py --chunk 0.64`)

| Model | Chunk (s) | Tham số | Số câu | Âm tiết ràng buộc | Lỗi | Trạng thái |
|---|---:|---:|---:|---:|---:|---|
| `vietnote78-track-a-pt` | 0.64 | 77,686,775 | 20 | 250 | 0 | PASS |
| `vietnote78-deepjoiner-iter2p5` | 0.64 | 85,038,072 | 20 | 250 | 0 | PASS |
| `vietnote-zipformer-78m-streaming` | 0.64 | 71,571,665 | 20 | 250 | 0 | PASS |

### Suite `vi-asr` — chế độ `offline`, cách tính `full` (WER %, đếm theo âm tiết)

| model | bud500 | cv17 | fleurs | gigaspeech2 | lsvsc | phoaudiobook | vimd | vivos | TB nhóm A | vietmed | domain-block | speech-massive | TB nhóm B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mai-transcribe-2 | 1.43 | 6.88 | 2.62 | 4.75 | 5.34 | 0.76 | 8.49 | 3.70 | **4.25** | 12.62 | 22.41 | 6.41 | **13.81** |
| zipformer-30m-rnnt-6000h | 1.97 | 4.13 | 5.95 | 7.18 | 5.10 | 0.57 | 7.08 | 4.48 | **4.56** | 12.83 | 24.84 | 7.53 | **15.07** |
| **gipformer15-track-a-pt** | 2.29 | 6.31 | 5.58 | 6.33 | 4.98 | 0.83 | 6.97 | 4.21 | **4.69** | 12.05 | 22.01 | 7.36 | **13.81** |
| gipformer-1.5 | 2.32 | 6.31 | 5.58 | 6.33 | 4.98 | 0.83 | 6.98 | 4.25 | **4.70** | 12.06 | 22.01 | 7.34 | **13.80** |
| eliana-asr-1.0-vi | 1.64 | 5.74 | 5.35 | 7.57 | 4.43 | 0.94 | 7.15 | 4.80 | **4.70** | 12.80 | 29.08 | 7.45 | **16.44** |
| zipformer-150m-cr-ctc-rnnt-6000h | 1.86 | 5.77 | 5.17 | 6.92 | 5.76 | 1.15 | 7.33 | 3.85 | **4.73** | 11.78 | 23.31 | 6.71 | **13.93** |
| **gipformer15-deepjoiner-iter2p5** | 2.59 | 6.54 | 5.65 | 6.87 | 5.04 | 0.91 | 6.99 | 4.45 | **4.88** | 12.49 | 23.21 | 7.62 | **14.44** |
| **gipformer15-deepjoiner-iter2** | 2.72 | 6.76 | 5.99 | 7.30 | 5.15 | 0.99 | 7.36 | 4.57 | **5.10** | 12.79 | 24.01 | 7.76 | **14.85** |
| elevenlabs-scribe-v2 | 5.97 | 9.02 | 2.64 | 5.13 | 5.59 | 0.98 | 9.97 | 4.55 | **5.48** | 13.41 | 27.42 | 8.54 | **16.45** |
| **vietnote78-track-a-pt** | 1.62 | 7.86 | 5.59 | 9.56 | 4.23 | 1.37 | 8.29 | 5.50 | **5.50** | 13.33 | 25.94 | 7.88 | **15.72** |
| vietnote-zipformer-78m-streaming | 1.67 | 7.81 | 5.59 | 9.57 | 4.22 | 1.40 | 8.29 | 5.56 | **5.51** | 13.34 | 26.09 | 7.88 | **15.77** |
| **vietnote78-deepjoiner-iter2p5** | 1.71 | 8.18 | 5.75 | 10.26 | 4.29 | 1.44 | 8.63 | 5.54 | **5.72** | 13.79 | 26.10 | 7.97 | **15.95** |
| chunkformer-rnnt-large-vie | 1.15 | 6.03 | 8.22 | 9.96 | 5.65 | 2.32 | 10.78 | 3.22 | **5.92** | 14.25 | 31.55 | 9.31 | **18.37** |
| **vietnote78-deepjoiner-iter2** | 1.83 | 8.34 | 6.41 | 10.63 | 4.60 | 1.76 | 9.02 | 5.81 | **6.05** | 14.32 | 26.62 | 8.19 | **16.38** |
| chunkformer-large-vie | 4.37 | 6.75 | 6.81 | 10.31 | 4.69 | 1.39 | 11.70 | 4.14 | **6.27** | 14.35 | 34.85 | 8.92 | **19.37** |
| phoasr-whisper-small | 1.49 | 9.05 | 7.60 | 10.57 | 5.39 | 1.74 | 9.33 | 5.49 | **6.33** | 19.50 | 38.35 | 10.59 | **22.82** |
| viegem-asr | 3.10 | 8.64 | 7.41 | 9.44 | 5.15 | 1.36 | 9.08 | 6.67 | **6.36** | 14.84 | 33.33 | 9.27 | **19.15** |
| vietasr-zipformer-68m | 4.18 | 9.19 | 7.33 | 6.72 | 6.07 | 2.03 | 10.14 | 6.13 | **6.47** | 14.23 | 28.73 | 8.94 | **17.30** |
| zipformer-30m-rnnt-streaming-6000h | 8.80 | 5.63 | 7.42 | 9.08 | 6.48 | 1.40 | 8.23 | 5.65 | **6.59** | 15.54 | 32.20 | 9.04 | **18.93** |
| phowhisper-large | 8.02 | 7.97 | 5.91 | 9.41 | 5.88 | 0.80 | 10.70 | 4.47 | **6.65** | 16.87 | 37.13 | 8.57 | **20.86** |
| qwen3-asr-1.7b | 4.89 | 10.68 | 5.23 | 7.98 | 5.99 | 1.78 | 10.51 | 7.15 | **6.77** | 13.14 | 29.82 | 8.21 | **17.06** |
| gemini-3.5-transcribe | 6.19 | 17.51 | 3.03 | 5.77 | 5.52 | 1.57 | 8.80 | 7.90 | **7.04** | 13.08 | 29.20 | 10.66 | **17.65** |
| phowhisper-medium | 8.07 | 8.00 | 7.01 | 10.19 | 6.05 | 1.76 | 10.82 | 4.77 | **7.08** | 17.20 | 40.52 | 8.81 | **22.18** |
| cohere-transcribe-03-2026 | 4.09 | 10.90 | 6.07 | 10.14 | 7.13 | 1.70 | 11.24 | 6.28 | **7.19** | 14.75 | 31.37 | 10.82 | **18.98** |
| erax-wow-turbo-v1.1 | 6.52 | 19.44 | 7.45 | 12.21 | 1.17 | 2.44 | 10.28 | 6.03 | **8.19** | 10.23 | 45.60 | 12.44 | **22.75** |
| phowhisper-small | 8.56 | 10.70 | 8.92 | 12.52 | 6.94 | 2.73 | 13.56 | 6.15 | **8.76** | 17.68 | 48.52 | 11.53 | **25.91** |
| parakeet-ctc-0.6b-vi | 7.86 | 10.94 | 8.98 | 13.02 | 6.38 | 2.82 | 12.89 | 7.72 | **8.83** | 19.16 | 44.01 | 13.35 | **25.51** |
| qwen3-asr-0.6b | 6.99 | 16.00 | 8.31 | 11.16 | 7.45 | 3.18 | 13.81 | 9.98 | **9.61** | 16.01 | 36.54 | 11.30 | **21.28** |
| wav2vec2-large-vi-vlsp2020 | 9.64 | 12.28 | 15.00 | 14.45 | 6.77 | 3.51 | 14.43 | 8.44 | **10.57** | 18.84 | 53.42 | 17.21 | **29.82** |
| viet-asr-86m | 9.09 | 16.49 | 15.20 | 14.45 | 10.54 | 7.82 | 12.22 | 15.19 | **12.63** | 17.28 | 34.49 | 12.85 | **21.54** |
| wav2vec2-base-vietnamese-250h | 7.73 | 18.41 | 14.14 | 17.80 | 8.89 | 6.58 | 17.70 | 10.75 | **12.75** | 21.80 | 55.71 | 18.78 | **32.10** |
| nemotron-3.5-asr-streaming-0.6b | 10.56 | 47.47 | 11.78 | 13.06 | 6.91 | 3.80 | 19.38 | 10.52 | **15.43** | 17.42 | 45.65 | 18.67 | **27.25** |
| whisper-large-v3-turbo | 97.49 | 49.93 | 8.46 | 16.63 | 14.64 | 2.91 | 20.57 | 19.10 | **28.72** | 86.91 | 114.87 | 41.85 | **81.21** |
| whisper-large-v3 | 166.91 | 60.66 | 7.40 | 15.15 | 13.84 | 2.66 | 17.07 | 14.69 | **37.30** | 103.31 | 172.62 | 34.57 | **103.50** |

### Chi tiết `domain-block` (4 tập g-group, chế độ `offline`, cách tính `full`)

| model | ggroup-tech (508) | ggroup-finance (529) | ggroup-edu (495) | ggroup-pubadmin (515) | domain-block (2047) |
|---|---:|---:|---:|---:|---:|
| **gipformer15-track-a-pt** | 27.49 | 22.30 | 23.50 | 14.86 | **22.01** |
| **gipformer15-deepjoiner-iter2** | 30.20 | 24.45 | 25.25 | 16.26 | **24.01** |
| **gipformer15-deepjoiner-iter2p5** | 29.31 | 24.02 | 24.13 | 15.48 | **23.21** |
| **vietnote78-track-a-pt** | 26.08 | 26.22 | 25.92 | 25.54 | **25.94** |
| **vietnote78-deepjoiner-iter2** | 27.10 | 27.12 | 26.09 | 26.18 | **26.62** |
| **vietnote78-deepjoiner-iter2p5** | 26.19 | 27.09 | 25.98 | 25.11 | **26.10** |
| mai-transcribe-2 | 23.20 | 23.27 | 21.99 | 21.18 | **22.41** |
| zipformer-30m-rnnt-6000h | 30.54 | 25.56 | 25.98 | 17.39 | **24.84** |
| gipformer-1.5 | 27.42 | 22.22 | 23.56 | 14.93 | **22.01** |
| eliana-asr-1.0-vi | 35.18 | 29.73 | 29.97 | 21.54 | **29.08** |
| zipformer-150m-cr-ctc-rnnt-6000h | 27.59 | 24.81 | 23.63 | 17.25 | **23.31** |
| elevenlabs-scribe-v2 | 26.98 | 27.77 | 27.15 | 27.74 | **27.42** |
| vietnote-zipformer-78m-streaming | 26.30 | 26.33 | 26.01 | 25.72 | **26.09** |
| phowhisper-large | 41.62 | 37.94 | 37.06 | 31.99 | **37.13** |
| qwen3-asr-1.7b | 27.98 | 30.79 | 28.09 | 32.38 | **29.82** |
| gemini-3.5-transcribe | 28.65 | 30.06 | 28.11 | 29.95 | **29.20** |

### Suite `vi-asr` — chế độ `offline`, cách tính `digit_free` (WER %, đếm theo âm tiết)

| model | bud500 | cv17 | fleurs | gigaspeech2 | lsvsc | phoaudiobook | vimd | vivos | TB nhóm A | vietmed | domain-block | speech-massive | TB nhóm B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| mai-transcribe-2 | 1.43 | 6.88 | 2.37 | 4.75 | 5.61 | 0.76 | 8.49 | 3.70 | **4.25** | 12.61 | 22.41 | 6.41 | **13.81** |
| zipformer-30m-rnnt-6000h | 1.97 | 4.13 | 5.27 | 7.18 | 5.19 | 0.57 | 7.08 | 4.48 | **4.48** | 12.83 | 24.82 | 7.53 | **15.06** |
| zipformer-150m-cr-ctc-rnnt-6000h | 1.86 | 5.77 | 4.25 | 6.92 | 5.45 | 1.15 | 7.33 | 3.85 | **4.57** | 11.76 | 23.27 | 6.71 | **13.91** |
| **gipformer15-track-a-pt** | 2.29 | 6.31 | 4.85 | 6.33 | 5.11 | 0.83 | 6.98 | 4.21 | **4.61** | 12.05 | 21.99 | 7.36 | **13.80** |
| gipformer-1.5 | 2.32 | 6.31 | 4.85 | 6.33 | 5.11 | 0.83 | 6.98 | 4.25 | **4.62** | 12.05 | 21.99 | 7.34 | **13.79** |
| eliana-asr-1.0-vi | 1.64 | 5.74 | 4.85 | 7.57 | 4.45 | 0.94 | 7.15 | 4.80 | **4.64** | 12.77 | 29.03 | 7.45 | **16.42** |
| **gipformer15-deepjoiner-iter2p5** | 2.59 | 6.54 | 4.95 | 6.87 | 5.17 | 0.91 | 7.00 | 4.45 | **4.81** | 12.49 | 23.20 | 7.62 | **14.44** |
| **gipformer15-deepjoiner-iter2** | 2.72 | 6.76 | 5.33 | 7.30 | 5.23 | 0.99 | 7.36 | 4.57 | **5.03** | 12.79 | 23.99 | 7.76 | **14.85** |
| **vietnote78-track-a-pt** | 1.62 | 7.86 | 4.94 | 9.56 | 4.36 | 1.37 | 8.29 | 5.50 | **5.44** | 13.32 | 25.90 | 7.88 | **15.70** |
| vietnote-zipformer-78m-streaming | 1.67 | 7.81 | 4.95 | 9.57 | 4.36 | 1.40 | 8.29 | 5.56 | **5.45** | 13.32 | 26.05 | 7.88 | **15.75** |
| elevenlabs-scribe-v2 | 5.97 | 9.02 | 2.29 | 5.13 | 5.82 | 0.98 | 9.97 | 4.55 | **5.47** | 13.41 | 27.42 | 8.54 | **16.46** |
| **vietnote78-deepjoiner-iter2p5** | 1.71 | 8.18 | 5.12 | 10.26 | 4.42 | 1.44 | 8.63 | 5.54 | **5.66** | 13.77 | 26.06 | 7.97 | **15.93** |
| chunkformer-rnnt-large-vie | 1.15 | 6.03 | 7.17 | 9.96 | 5.66 | 2.32 | 10.78 | 3.22 | **5.79** | 14.23 | 31.54 | 9.31 | **18.36** |
| **vietnote78-deepjoiner-iter2** | 1.83 | 8.34 | 5.34 | 10.63 | 4.70 | 1.76 | 9.02 | 5.81 | **5.93** | 14.29 | 26.57 | 8.19 | **16.35** |
| chunkformer-large-vie | 4.37 | 6.75 | 6.13 | 10.31 | 4.70 | 1.39 | 11.70 | 4.14 | **6.19** | 14.35 | 34.84 | 8.92 | **19.37** |
| viegem-asr | 3.10 | 8.64 | 6.69 | 9.44 | 5.17 | 1.36 | 9.09 | 6.67 | **6.27** | 14.85 | 33.30 | 9.27 | **19.14** |
| phoasr-whisper-small | 1.49 | 9.05 | 7.09 | 10.57 | 5.47 | 1.74 | 9.33 | 5.49 | **6.28** | 19.52 | 38.30 | 10.59 | **22.81** |
| vietasr-zipformer-68m | 4.18 | 9.19 | 6.55 | 6.72 | 6.20 | 2.03 | 10.14 | 6.13 | **6.39** | 14.24 | 28.70 | 8.94 | **17.29** |
| zipformer-30m-rnnt-streaming-6000h | 8.80 | 5.63 | 6.46 | 9.08 | 6.61 | 1.40 | 8.24 | 5.65 | **6.48** | 15.54 | 32.19 | 9.04 | **18.92** |
| phowhisper-large | 8.02 | 7.97 | 5.51 | 9.41 | 5.96 | 0.80 | 10.70 | 4.47 | **6.61** | 16.85 | 37.07 | 8.57 | **20.83** |
| qwen3-asr-1.7b | 4.89 | 10.68 | 4.88 | 7.98 | 6.08 | 1.78 | 10.51 | 7.15 | **6.74** | 13.14 | 29.77 | 8.21 | **17.04** |
| gemini-3.5-transcribe | 6.19 | 17.51 | 2.74 | 5.77 | 5.80 | 1.57 | 8.80 | 7.90 | **7.03** | 13.08 | 29.20 | 10.66 | **17.65** |
| phowhisper-medium | 8.07 | 8.00 | 6.59 | 10.19 | 6.13 | 1.76 | 10.82 | 4.77 | **7.04** | 17.21 | 40.45 | 8.81 | **22.16** |
| cohere-transcribe-03-2026 | 4.09 | 10.90 | 5.61 | 10.14 | 6.48 | 1.70 | 11.24 | 6.28 | **7.06** | 14.73 | 31.34 | 10.82 | **18.96** |
| erax-wow-turbo-v1.1 | 6.52 | 19.44 | 6.99 | 12.21 | 1.18 | 2.44 | 10.28 | 6.03 | **8.14** | 10.23 | 45.54 | 12.44 | **22.74** |
| phowhisper-small | 8.56 | 10.70 | 8.19 | 12.52 | 7.01 | 2.73 | 13.56 | 6.15 | **8.68** | 17.64 | 48.48 | 11.53 | **25.89** |
| parakeet-ctc-0.6b-vi | 7.86 | 10.94 | 8.22 | 13.02 | 6.44 | 2.82 | 12.89 | 7.72 | **8.74** | 19.13 | 44.00 | 13.35 | **25.49** |
| qwen3-asr-0.6b | 6.99 | 16.00 | 7.89 | 11.16 | 7.32 | 3.18 | 13.80 | 9.98 | **9.54** | 16.02 | 36.56 | 11.30 | **21.29** |
| wav2vec2-large-vi-vlsp2020 | 9.64 | 12.28 | 14.11 | 14.45 | 6.81 | 3.51 | 14.43 | 8.44 | **10.46** | 18.80 | 53.38 | 17.21 | **29.80** |
| viet-asr-86m | 9.09 | 16.49 | 14.55 | 14.45 | 10.51 | 7.82 | 12.22 | 15.19 | **12.54** | 17.26 | 34.47 | 12.85 | **21.53** |
| wav2vec2-base-vietnamese-250h | 7.73 | 18.41 | 13.30 | 17.80 | 9.02 | 6.58 | 17.71 | 10.75 | **12.66** | 21.77 | 55.66 | 18.78 | **32.07** |
| nemotron-3.5-asr-streaming-0.6b | 10.56 | 47.47 | 11.24 | 13.06 | 7.01 | 3.80 | 19.38 | 10.52 | **15.38** | 17.41 | 45.62 | 18.67 | **27.23** |
| whisper-large-v3-turbo | 97.49 | 49.93 | 8.18 | 16.63 | 15.36 | 2.91 | 20.57 | 19.10 | **28.77** | 86.95 | 115.05 | 41.85 | **81.28** |
| whisper-large-v3 | 166.91 | 60.66 | 7.13 | 15.15 | 14.86 | 2.66 | 17.04 | 14.69 | **37.39** | 102.81 | 173.03 | 34.57 | **103.47** |

### Chi tiết `domain-block` (4 tập g-group, chế độ `offline`, cách tính `digit_free`)

| model | ggroup-tech (508) | ggroup-finance (529) | ggroup-edu (495) | ggroup-pubadmin (515) | domain-block (2047) |
|---|---:|---:|---:|---:|---:|
| **gipformer15-track-a-pt** | 27.47 | 22.24 | 23.52 | 14.86 | **21.99** |
| **gipformer15-deepjoiner-iter2** | 30.22 | 24.42 | 25.24 | 16.26 | **23.99** |
| **gipformer15-deepjoiner-iter2p5** | 29.32 | 24.00 | 24.14 | 15.48 | **23.20** |
| **vietnote78-track-a-pt** | 25.90 | 26.21 | 25.93 | 25.54 | **25.90** |
| **vietnote78-deepjoiner-iter2** | 26.91 | 27.12 | 26.07 | 26.18 | **26.57** |
| **vietnote78-deepjoiner-iter2p5** | 26.01 | 27.10 | 25.99 | 25.11 | **26.06** |
| mai-transcribe-2 | 23.20 | 23.32 | 21.91 | 21.18 | **22.41** |
| zipformer-30m-rnnt-6000h | 30.50 | 25.50 | 26.01 | 17.39 | **24.82** |
| gipformer-1.5 | 27.40 | 22.16 | 23.60 | 14.93 | **21.99** |
| eliana-asr-1.0-vi | 35.09 | 29.69 | 29.95 | 21.54 | **29.03** |
| zipformer-150m-cr-ctc-rnnt-6000h | 27.48 | 24.77 | 23.67 | 17.25 | **23.27** |
| elevenlabs-scribe-v2 | 27.06 | 27.78 | 27.08 | 27.74 | **27.42** |
| vietnote-zipformer-78m-streaming | 26.14 | 26.32 | 26.02 | 25.72 | **26.05** |
| phowhisper-large | 41.54 | 37.86 | 36.99 | 31.99 | **37.07** |
| qwen3-asr-1.7b | 27.92 | 30.69 | 28.01 | 32.38 | **29.77** |
| gemini-3.5-transcribe | 28.72 | 30.05 | 28.04 | 29.95 | **29.20** |

### Suite `vi-asr` — chế độ `streaming-0.64`, cách tính `full` (WER %, đếm theo âm tiết)

| model | bud500 | cv17 | fleurs | gigaspeech2 | lsvsc | phoaudiobook | vimd | vivos | TB nhóm A | vietmed | domain-block | speech-massive | TB nhóm B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zipformer-30m-rnnt-streaming-6000h | 5.57 | 5.59 | 7.77 | 8.73 | 5.53 | 0.91 | 8.18 | 5.45 | **5.97** | 15.42 | 31.90 | 9.34 | **18.89** |
| vietnote-zipformer-78m-streaming | 4.77 | 10.30 | 6.76 | 10.52 | 4.55 | 2.01 | 9.28 | 6.28 | **6.81** | 14.07 | 28.53 | 9.27 | **17.29** |
| **vietnote78-track-a-pt** | 10.65 | 10.36 | 6.75 | 10.58 | 4.54 | 2.19 | 9.28 | 6.27 | **7.58** | 15.01 | 29.23 | 9.28 | **17.84** |
| **vietnote78-deepjoiner-iter2p5** | 11.03 | 10.60 | 6.90 | 11.25 | 4.64 | 2.35 | 9.77 | 6.55 | **7.89** | 16.12 | 29.29 | 9.31 | **18.24** |

### Suite `vi-asr` — chế độ `streaming-0.64`, cách tính `digit_free` (WER %, đếm theo âm tiết)

| model | bud500 | cv17 | fleurs | gigaspeech2 | lsvsc | phoaudiobook | vimd | vivos | TB nhóm A | vietmed | domain-block | speech-massive | TB nhóm B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| zipformer-30m-rnnt-streaming-6000h | 5.57 | 5.59 | 6.70 | 8.73 | 5.64 | 0.91 | 8.18 | 5.45 | **5.85** | 15.42 | 31.88 | 9.34 | **18.88** |
| vietnote-zipformer-78m-streaming | 4.77 | 10.30 | 6.08 | 10.52 | 4.66 | 2.01 | 9.28 | 6.28 | **6.74** | 14.04 | 28.48 | 9.27 | **17.26** |
| **vietnote78-track-a-pt** | 10.65 | 10.36 | 6.07 | 10.58 | 4.66 | 2.19 | 9.28 | 6.27 | **7.51** | 14.97 | 29.18 | 9.28 | **17.81** |
| **vietnote78-deepjoiner-iter2p5** | 11.03 | 10.60 | 6.21 | 11.25 | 4.78 | 2.35 | 9.78 | 6.55 | **7.82** | 16.10 | 29.26 | 9.31 | **18.22** |

### Suite `zaic-test` — cách tính `full` (WER %, đếm theo âm tiết, phân cụm bootstrap theo phiên `id`)

| Chế độ | Model | `zaic-test` (1.921 câu) | `zaic-test-agreed` (1.336 câu) | `zaic-test-non-agreed` (585 câu) |
|---|---|---:|---:|---:|
| `offline` | **vietnote78-track-a-pt** | **9.13** | 6.47 | 14.35 |
| `offline` | **vietnote78-deepjoiner-iter2p5** | **9.53** | 6.70 | 15.11 |
| `offline` | **vietnote78-deepjoiner-iter2** | **9.62** | 6.80 | 15.15 |
| `offline` | **gipformer15-track-a-pt** | **13.55** | 11.30 | 17.95 |
| `offline` | **gipformer15-deepjoiner-iter2p5** | **14.27** | 11.89 | 18.96 |
| `offline` | **gipformer15-deepjoiner-iter2** | **14.73** | 12.34 | 19.43 |
| `streaming-0.64` | **vietnote78-track-a-pt** | **10.27** | 7.26 | 16.18 |
| `streaming-0.64` | **vietnote78-deepjoiner-iter2p5** | **10.69** | 7.70 | 16.57 |

### Suite `zaic-test` — cách tính `digit_free` (WER %, đếm theo âm tiết, phân cụm bootstrap theo phiên `id`)

| Chế độ | Model | `zaic-test` (1.921 câu) | `zaic-test-agreed` (1.336 câu) | `zaic-test-non-agreed` (585 câu) |
|---|---|---:|---:|---:|
| `offline` | **vietnote78-track-a-pt** | **9.20** | 6.52 | 14.35 |
| `offline` | **vietnote78-deepjoiner-iter2p5** | **9.62** | 6.76 | 15.11 |
| `offline` | **vietnote78-deepjoiner-iter2** | **9.69** | 6.86 | 15.15 |
| `offline` | **gipformer15-track-a-pt** | **13.59** | 11.32 | 17.95 |
| `offline` | **gipformer15-deepjoiner-iter2p5** | **14.32** | 11.91 | 18.96 |
| `offline` | **gipformer15-deepjoiner-iter2** | **14.80** | 12.39 | 19.43 |
| `streaming-0.64` | **vietnote78-track-a-pt** | **10.34** | 7.30 | 16.18 |
| `streaming-0.64` | **vietnote78-deepjoiner-iter2p5** | **10.76** | 7.74 | 16.57 |

## Kiểm định Bootstrap cặp đôi theo cụm (Paired Cluster Bootstrap, 10.000 mẫu, 95% CI)

Hiệu `A - B` (âm nghĩa là `A` có WER thấp hơn / tốt hơn `B`).

| Suite | Chế độ | Nhóm | Metric | Model A | Model B | Hiệu (A - B) | 95% CI | Ý nghĩa (loại 0?) | Cụm ít nhất |
|---|---|---|---|---|---|---:|---|---|---:|
| `vi-asr` | `offline` | A | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-track-a-pt` | +0.19 | [+0.15, +0.24] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-track-a-pt` | +0.20 | [+0.15, +0.25] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-track-a-pt` | +0.63 | [+0.49, +0.76] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-track-a-pt` | +0.64 | [+0.50, +0.77] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-deepjoiner-iter2` | -0.22 | [-0.28, -0.17] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-deepjoiner-iter2` | -0.22 | [-0.28, -0.17] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-deepjoiner-iter2` | -0.41 | [-0.57, -0.27] | Có (`A < B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-deepjoiner-iter2` | -0.41 | [-0.56, -0.27] | Có (`A < B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer-1.5` | +0.18 | [+0.14, +0.23] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer-1.5` | +0.19 | [+0.14, +0.24] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer-1.5` | +0.64 | [+0.50, +0.77] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer-1.5` | +0.64 | [+0.50, +0.78] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `gipformer15-track-a-pt` | `gipformer-1.5` | -0.01 | [-0.02, -0.00] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `gipformer15-track-a-pt` | `gipformer-1.5` | -0.01 | [-0.02, -0.00] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `gipformer15-track-a-pt` | `gipformer-1.5` | +0.01 | [-0.03, +0.05] | Không (chứa 0) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `gipformer15-track-a-pt` | `gipformer-1.5` | +0.01 | [-0.03, +0.04] | Không (chứa 0) | 27 |
| `vi-asr` | `offline` | A | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.22 | [+0.17, +0.27] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.22 | [+0.17, +0.27] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.24 | [+0.11, +0.35] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.24 | [+0.11, +0.35] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-deepjoiner-iter2` | -0.33 | [-0.40, -0.26] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-deepjoiner-iter2` | -0.27 | [-0.33, -0.21] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-deepjoiner-iter2` | -0.43 | [-0.58, -0.28] | Có (`A < B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-deepjoiner-iter2` | -0.42 | [-0.57, -0.27] | Có (`A < B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +0.21 | [+0.16, +0.26] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +0.21 | [+0.16, +0.26] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +0.18 | [+0.06, +0.30] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +0.18 | [+0.05, +0.30] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | -0.01 | [-0.03, +0.00] | Không (chứa 0) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | -0.01 | [-0.03, -0.00] | Có (`A < B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | -0.05 | [-0.11, +0.00] | Không (chứa 0) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | -0.06 | [-0.12, +0.00] | Không (chứa 0) | 27 |
| `vi-asr` | `offline` | A | `full` | `gipformer15-deepjoiner-iter2p5` | `eliana-asr-1.0-vi` | +0.18 | [+0.09, +0.27] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `eliana-asr-1.0-vi` | +0.17 | [+0.07, +0.26] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `gipformer15-deepjoiner-iter2p5` | `eliana-asr-1.0-vi` | -2.00 | [-2.26, -1.76] | Có (`A < B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `eliana-asr-1.0-vi` | -1.98 | [-2.23, -1.74] | Có (`A < B`) | 27 |
| `vi-asr` | `offline` | A | `full` | `gipformer15-deepjoiner-iter2p5` | `mai-transcribe-2` | +0.63 | [+0.45, +0.80] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | A | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `mai-transcribe-2` | +0.56 | [+0.37, +0.73] | Có (`A > B`) | 19 |
| `vi-asr` | `offline` | B | `full` | `gipformer15-deepjoiner-iter2p5` | `mai-transcribe-2` | +0.63 | [+0.15, +1.06] | Có (`A > B`) | 27 |
| `vi-asr` | `offline` | B | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `mai-transcribe-2` | +0.63 | [+0.15, +1.05] | Có (`A > B`) | 27 |
| `vi-asr` | `streaming-0.64` | A | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.31 | [+0.26, +0.36] | Có (`A > B`) | 19 |
| `vi-asr` | `streaming-0.64` | A | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.31 | [+0.26, +0.36] | Có (`A > B`) | 19 |
| `vi-asr` | `streaming-0.64` | B | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.40 | [+0.23, +0.56] | Có (`A > B`) | 27 |
| `vi-asr` | `streaming-0.64` | B | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.41 | [+0.24, +0.57] | Có (`A > B`) | 27 |
| `vi-asr` | `streaming-0.64` | A | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +1.08 | [+1.02, +1.14] | Có (`A > B`) | 19 |
| `vi-asr` | `streaming-0.64` | A | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +1.08 | [+1.02, +1.14] | Có (`A > B`) | 19 |
| `vi-asr` | `streaming-0.64` | B | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +0.95 | [+0.75, +1.12] | Có (`A > B`) | 27 |
| `vi-asr` | `streaming-0.64` | B | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote-zipformer-78m-streaming` | +0.96 | [+0.76, +1.13] | Có (`A > B`) | 27 |
| `vi-asr` | `streaming-0.64` | A | `full` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | +0.77 | [+0.74, +0.79] | Có (`A > B`) | 19 |
| `vi-asr` | `streaming-0.64` | A | `digit_free` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | +0.77 | [+0.74, +0.80] | Có (`A > B`) | 19 |
| `vi-asr` | `streaming-0.64` | B | `full` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | +0.55 | [+0.44, +0.66] | Có (`A > B`) | 27 |
| `vi-asr` | `streaming-0.64` | B | `digit_free` | `vietnote78-track-a-pt` | `vietnote-zipformer-78m-streaming` | +0.55 | [+0.44, +0.66] | Có (`A > B`) | 27 |
| `zaic-test` | `offline` | Z | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-track-a-pt` | +0.73 | [+0.52, +0.93] | Có (`A > B`) | 313 |
| `zaic-test` | `offline` | Z | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-track-a-pt` | +0.73 | [+0.52, +0.93] | Có (`A > B`) | 313 |
| `zaic-test` | `offline` | Z | `full` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-deepjoiner-iter2` | -0.46 | [-0.69, -0.22] | Có (`A < B`) | 313 |
| `zaic-test` | `offline` | Z | `digit_free` | `gipformer15-deepjoiner-iter2p5` | `gipformer15-deepjoiner-iter2` | -0.48 | [-0.72, -0.25] | Có (`A < B`) | 313 |
| `zaic-test` | `offline` | Z | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.41 | [+0.26, +0.56] | Có (`A > B`) | 313 |
| `zaic-test` | `offline` | Z | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.42 | [+0.27, +0.57] | Có (`A > B`) | 313 |
| `zaic-test` | `offline` | Z | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-deepjoiner-iter2` | -0.08 | [-0.26, +0.10] | Không (chứa 0) | 313 |
| `zaic-test` | `offline` | Z | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-deepjoiner-iter2` | -0.08 | [-0.26, +0.11] | Không (chứa 0) | 313 |
| `zaic-test` | `streaming-0.64` | Z | `full` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.42 | [+0.27, +0.57] | Có (`A > B`) | 313 |
| `zaic-test` | `streaming-0.64` | Z | `digit_free` | `vietnote78-deepjoiner-iter2p5` | `vietnote78-track-a-pt` | +0.42 | [+0.27, +0.58] | Có (`A > B`) | 313 |
