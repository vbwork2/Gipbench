# Báo Cáo Benchmark Toàn Diện: `VietNote Pretrained` → `VietNote FT` → `VietNote FT + Hybrid`

**Ngày hoàn thành:** 2026-11-29  
**Hệ thống đánh giá:**
1. **`vietnote_pretrained`**: [`models/vietnote78/offline/fp32`](file:///d:/code/ZAIC/gipbench/models/vietnote78/offline/fp32) (gốc, chưa fine-tune)
2. **`ve02_ep1_avg_wise065`**: [`confirm/export/offline`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/offline) (sau fine-tune `VE02` Epoch 1 Avg + `WiSE-FT α=0.65`)
3. **`hybrid_align_splice`**: [`vietnote_hybrid_fusion.py`](file:///d:/code/ZAIC/gipbench/scripts/experiments/vietnote_hybrid_fusion.py) Method 1A (100% cục bộ, 0 phí API, kết hợp `ve02_ep1_avg_wise065` + `whisper_large_v3`)
4. *Tham chiếu trên cùng bộ khóa:* `Gipformer 1.5` (68M), `VieGem-ASR` (359M), `Qwen3-ASR-0.6B` (600M), `Whisper-large-v3` (1.55B int8, ép `vi`)

**Giao thức:** `gipbench_strict_v1` · `scorer_code_sha256`: `03b49673d90b976a` · Giải mã VietNote: `offline_fp32`, `modified_beam_search`, `beam=4`, `threads=4`, `batch=1` · CI95 bootstrap cụm 1.000 vòng (`seed=0`).

---

## 1. Tóm Tắt Kết Quả Across 3 Track Đã Khóa (G0 · C1 · C0)

| Track (Bộ dữ liệu) | Số câu | `Gipformer 1.5` | `VieGem-ASR` | `Whisper-large-v3` | `VietNote` gốc (`pretrained`) | `VietNote FT` (`ve02 + WiSE-FT`) | `VietNote FT + Hybrid` (`align_splice`) | Cải thiện tổng (`Hybrid` vs `VietNote` gốc) |
| --- | ---: | --- | --- | --- | --- | --- | --- | --- |
| **C1 (`cs_ggroup_v1`)** *(CS tự nhiên 4 miền)* | 1.260 | WER 24.66% · **CS 70.25%** · Rec 39.57% | WER 34.38% · **CS 82.39%** · Rec 23.52% | WER 35.51% · **CS 53.91%** · Rec 53.59% | WER 25.87% · **CS 54.59%** · Rec 53.82% | WER 25.10% · **CS 54.15%** · Rec 53.16% | **WER 24.13% · CS 46.61% · Rec 58.76%** | **CS-WER `-7.98 pp` `[-10.38, -5.66]` · WER `-1.73 pp`** |
| **C0 (`code_switch_v1_1` — lát Unseen Video)** *(Y khoa)* | 270 | WER 21.63% · **CS 105.88%** · Rec 10.41% | WER 21.60% · **CS 84.94%** · Rec 10.09% | WER 27.32% · **CS 90.12%** · Rec 30.91% | WER 19.26% · **CS 82.35%** · Rec 19.87% | WER 19.29% · **CS 80.00%** · Rec 19.24% | **WER 18.70% · CS 67.53% · Rec 34.70%** | **CS-WER `-14.82 pp` `[-25.89, -5.77]` · Rec `+14.83 pp`** |
| **C0 (`code_switch_v1_1` — Overall)** *(Y khoa)* | 658 | WER 21.92% · **CS 107.12%** · Rec 9.52% | WER 21.05% · **CS 84.54%** · Rec 17.33% | WER 26.25% · **CS 88.52%** · Rec 32.93% | WER 18.65% · **CS 80.57%** · Rec 22.70% | WER 18.74% · **CS 81.18%** · Rec 21.68% | **WER 18.28% · CS 71.08% · Rec 34.65%** | **CS-WER `-9.49 pp` `[-16.77, -1.71]` · CER `-0.84 pp`** |
| **G0 (`general_v1` — Overall)** *(Tiếng Việt phổ thông)* | 4.400 | WER 15.21% · Macro 16.93% | WER 22.27% · Macro 24.99% | WER 27.55% · Macro 30.44% | WER 17.94% · Macro 19.94% | **WER 17.60% · Macro 19.60%** | **WER 17.46% · Macro 19.42%** | **WER `-0.48 pp` `[-0.77, -0.18]` (KHÔNG hồi quy!)** |

### Kết luận điều hành
1. **Cải thiện thực chất và đứng đầu ở cả hai track Code-Switching (C1 & C0):** `VietNote FT + Hybrid (align_splice)` đạt **CS-WER thấp nhất toàn bảng xếp hạng** trên cả C1 (`46.61%`) lẫn lát video chưa từng thấy của C0 (`67.53%`), vượt xa mọi model đơn lẻ kể cả `Whisper-large-v3` (1.55B) và `VieGem-ASR` (359M).
2. **Giữ vững và còn cải thiện tiếng Việt phổ thông (G0):** So với `vietnote_pretrained` (`17.94%`), cả `ve02_ep1_avg_wise065` (`17.60%`, `-0.34 pp`) lẫn `hybrid_align_splice` (`17.46%`, `-0.48 pp`) đều **giảm tổng WER** trên 4.400 câu G0 (và thấp hơn `Whisper-large-v3` tới `-10.09 pp`).
3. **Hai chặng cải tiến bổ trợ rõ rệt:**
   - Chặng **Fine-Tune (`ve02 + WiSE-FT`)** giúp giảm WER tiếng Việt nói tự nhiên (`G0`: `17.94% → 17.60%`, `C1`: `25.87% → 25.10%`) và kéo mạnh CS gần miền (`dev_interim_cs`: `39.09% → 29.09%`).
   - Chặng **Hybrid (`align_splice`)** bổ sung năng lực từ vựng tiếng Anh mở/OOD, tạo bước nhảy quyết định trên cả C1 (`-7.54 pp` CS-WER so với `ve02`) lẫn lát unseen video của C0 (`-12.47 pp` CS-WER so với `ve02`).

---

## 2. Track C1: `cs_ggroup_v1` — Code-Switching Tự Nhiên Đa Miền (1.260 câu, 1.31 giờ)

*Nguồn số liệu: [`benchmarks/cs_ggroup_v1/eval/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/benchmarks/cs_ggroup_v1/eval), `manifest_sha256`: `e3c3cc1b91027fef`. Lưu ý `G-Group` có `known_possible` overlap tổ chức với `Gipformer 1.5`, hoàn toàn độc lập với `VietNote`.*

### 2.1. Bảng tổng hợp C1 (Overall & Macro 4 miền)

| Hệ thống | Tổng WER | CER | CS-WER | CS-WER S+D | Term Recall | Macro CS-WER | $\Delta$ CS-WER vs `VietNote` gốc [CI95] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `VieGem-ASR` (greedy) | 34.38% | 26.08% | 82.39% | — | 23.52% | 80.34% | — |
| `Qwen3-ASR-0.6B` *(auto-lang)* | 37.00% | 22.88% | 74.71% | 53.19% | 41.05% | 73.24% | — |
| `Gipformer 1.5` (beam 4) | 24.66% | 15.13% | 70.25% | — | 39.57% | 66.40% | — |
| `Whisper-large-v3` (int8, ép `vi`) | 35.51% | 24.35% | 53.91% | 41.36% | 53.59% | 52.26% | — |
| `vietnote_pretrained` (gốc) | 25.87% | 16.75% | 54.59% | 40.58% | 53.82% | 55.35% | Baseline |
| `ve02_ep1_avg_wise065` | 25.10% | 16.49% | 54.15% | 41.71% | 53.16% | 53.79% | `-0.45 pp` `[-2.04, +1.03]` (WER `-0.77` `[-1.16, -0.37]`) |
| **`hybrid_align_splice` (1A)** | **24.13%** | **16.05%** | **46.61%** | **36.26%** | **58.76%** | **45.47%** | **`-7.98 pp` `[-10.38, -5.66]`** |
| **`hybrid_llm_ger` (1B)** | **23.87%** | 16.34% | 46.78% | **34.51%** | **61.52%** | **45.09%** | **`-7.81 pp` `[-10.10, -5.35]`** |

### 2.2. Phân tách theo 4 miền trên `cs_ggroup_v1` (`WER / CS-WER / Recall`)

| Miền (`utt`) | `Gipformer 1.5` | `Whisper-large-v3` | `vietnote_pretrained` | `ve02_ep1_avg_wise065` | `hybrid_align_splice` | $\Delta$ CS-WER (`AS vs Pre`) [CI95] | `hybrid_llm_ger` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `ggroup_tech` (465) | 28.04 / 75.25 / 34.22 | 36.54 / 55.80 / 52.88 | 26.29 / 54.00 / 53.80 | 25.92 / 55.23 / 52.30 | 25.05 / **48.37** / 57.72 | **`-5.64`** `[-9.18, -2.21]` | **24.84** / **48.37** / **60.60** |
| `ggroup_edu` (346) | 24.93 / 71.12 / 39.61 | 36.17 / 47.07 / 57.53 | 25.41 / 52.80 / 57.53 | 24.18 / 50.13 / 57.35 | **23.01** / **40.46** / 64.52 | **`-12.34`** `[-17.84, -7.11]` | 23.12 / 43.64 / **65.41** |
| `ggroup_finance` (294) | **23.03** / 66.92 / 38.88 | 34.44 / 62.77 / 46.44 | 25.05 / 56.46 / 48.60 | 25.19 / 57.85 / 47.30 | 24.69 / 53.54 / 50.11 | `-2.92` `[-7.45, +1.40]` | 24.99 / **51.54** / **54.00** |
| `ggroup_pubadmin` (155) | **17.57** / 52.33 / 62.50 | 33.15 / 43.41 / 61.57 | 27.22 / 58.14 / 55.56 | 24.67 / 51.94 / 58.33 | 23.08 / 39.53 / 66.67 | **`-18.60`** `[-29.55, -9.80]` | 20.74 / **36.82** / **71.30** |

---

## 3. Track C0: `code_switch_v1_1` — Y Khoa Khó (ViMedCSS Hard, 658 câu, 1.29 giờ)

*Nguồn số liệu: [`benchmarks/code_switch_v1_1/eval/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/benchmarks/code_switch_v1_1/eval), `manifest_sha256`: `3af637ffa603b025`. Vì `ve02_ep1_avg_wise065` (và `VieGem-ASR`) có dùng `ViMedCSS train` với một số video trùng, cần đọc tách riêng lát **`train_video_overlap:False` (270 câu / 156 video chưa thấy)** để đánh giá tổng quát hóa.*

| Lát đánh giá | Hệ thống | Tổng WER | CER | CS-WER | CS-WER S+D | Term Recall | $\Delta$ CS-WER vs `VietNote` gốc [CI95] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`train_video_overlap:False`** *(270 câu — Video mới hoàn toàn)* | `Gipformer 1.5` | 21.63% | 17.62% | 105.88% | 87.53% | 10.41% | — |
| | `VieGem-ASR` | 21.60% | 18.33% | 84.94% | 77.41% | 10.09% | — |
| | `Whisper-large-v3` | 27.32% | 21.06% | 90.12% | 70.35% | 30.91% | `+7.76` `[-11.17, +24.21]` |
| | `vietnote_pretrained` | 19.26% | 15.81% | 82.35% | 68.00% | 19.87% | Baseline |
| | `ve02_ep1_avg_wise065` | 19.29% | 15.61% | 80.00% | 68.94% | 19.24% | `-2.35 pp` `[-6.96, +1.43]` |
| | **`hybrid_align_splice`** | **18.70%** | **14.87%** | **67.53%** | **56.94%** | **34.70%** | **`-14.82 pp` `[-25.89, -5.77]`** *(vs `ve02`: **`-12.47`** `[-20.22, -5.33]`)* |
| **`train_video_overlap:True`** *(388 câu — Trùng video train)* | `Gipformer 1.5` | 22.12% | 17.63% | 107.71% | 88.44% | 9.10% | — |
| | `VieGem-ASR` | 20.66% | 17.53% | 84.35% | 71.77% | 20.75% | — |
| | `Whisper-large-v3` | 25.48% | 18.23% | 87.76% | 61.34% | 33.88% | `+8.05` `[-8.44, +25.44]` |
| | `vietnote_pretrained` | 18.22% | 14.41% | 79.71% | 65.87% | 24.03% | Baseline |
| | `ve02_ep1_avg_wise065` | 18.35% | 14.32% | 81.75% | 67.69% | 22.84% | `+2.04 pp` `[-0.15, +4.03]` |
| | **`hybrid_align_splice`** | **17.98%** | **13.63%** | **72.79%** | **57.94%** | **34.63%** | `-6.92 pp` `[-16.37, +2.97]` *(vs `ve02`: `-8.96` `[-19.56, +1.87]`)* |
| **Overall C0** *(658 câu)* | `vietnote_pretrained` | 18.65% | 14.98% | 80.57% | 66.56% | 22.70% | Baseline |
| | `ve02_ep1_avg_wise065` | 18.74% | 14.85% | 81.18% | 68.09% | 21.68% | `+0.61 pp` `[-1.65, +2.48]` |
| | **`hybrid_align_splice`** | **18.28%** | **14.14%** | **71.08%** | **57.61%** | **34.65%** | **`-9.49 pp` `[-16.77, -1.71]`** *(vs `ve02`: **`-10.10`** `[-17.87, -2.27]`)* |

*Điểm nổi bật:* Trên `code_switch_v1_1`, `Whisper-large-v3` đứng riêng bị `CS-WER 88.52%` (do phần tiếng Việt y khoa và ranh giới chèn yếu), nhưng khi ghép qua `hybrid_align_splice` với `ve02`, nó kéo CS-WER xuống **`71.08%`** (giảm **`-17.44 pp`**, CI95 `[-25.14, -10.38]` so với chính Whisper!) và **`67.53%`** trên video hoàn toàn chưa thấy.

---

## 4. Track G0: `general_v1` — Tiếng Việt Phổ Thông & Kiểm Chứng Hồi Quy R0 (4.400 câu, 4.47 giờ)

*Nguồn số liệu: [`benchmarks/general_v1/eval/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/benchmarks/general_v1/eval), `manifest_sha256`: `e908c75a3f23c949`. Lưu ý `VietNote` gốc có công bố train trên `VIVOS`; `Gipformer 1.5` có `known_possible` overlap trên 4 bộ `G-Group`.*

### 4.1. WER theo từng bộ & Macro G0

| Tập con (`utt`) | `Gipformer 1.5` | `VieGem-ASR` | `Qwen3-ASR-0.6B` | `Whisper-large-v3` | `vietnote_pretrained` | `ve02_ep1_avg_wise065` | `hybrid_align_splice` | $\Delta$ `ve02` vs Pre | $\Delta$ `AS` vs Pre |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **G0 Overall (4.400)** | 15.21% | 22.27% | 28.49% | 27.55% | 17.94% | **17.60%** | **17.46%** | **`-0.34`** `[-0.54, -0.15]` | **`-0.48`** `[-0.77, -0.18]` |
| **Macro WER (6 bộ)** | 16.93% | 24.99% | 30.64% | 30.44% | 19.94% | **19.60%** | **19.42%** | — | — |
| `vivos` (760) | 4.51% | 6.68% | 10.24% | 8.83% | **5.54%** | 5.61% | 5.62% | `+0.06` `[-0.16, +0.28]` | `+0.08` `[-0.15, +0.30]` |
| `commonvoice_vi_27` (1.593) | 7.47% | 9.50% | 20.00% | 14.44% | 8.78% | **8.30%** | 8.38% | **`-0.48`** `[-0.80, -0.20]` | **`-0.40`** `[-0.72, -0.11]` |
| `ggroup_tech` (508) | 27.70% | 36.46% | 38.80% | 37.43% | 26.38% | 25.82% | **25.01%** | `-0.56` `[-1.15, +0.05]` | **`-1.37`** `[-2.38, -0.32]` |
| `ggroup_edu` (495) | 23.52% | 33.70% | 38.26% | 40.65% | 26.19% | 25.48% | **25.19%** | **`-0.71`** `[-1.32, -0.10]` | **`-1.00`** `[-2.03, 0.00]` |
| `ggroup_finance` (529) | 23.11% | 34.60% | 38.67% | 39.95% | **26.65%** | 27.04% | 27.31% | `+0.39` `[-0.19, +0.96]` | `+0.66` `[-0.20, +1.53]` |
| `ggroup_pubadmin` (515) | 15.28% | 29.02% | 37.83% | 41.34% | 26.13% | 25.36% | **24.99%** | **`-0.77`** `[-1.50, -0.03]` | **`-1.14`** `[-2.19, -0.03]` |

### 4.2. Lát câu thuần Việt trên G0 (3.036 câu không chứa `<en>` / `en_like` trong reference)

| Hệ thống | `vi_only_wer` (3.036 câu) | `en_hallucination_per100` (overall) | `Hall / 100` trên `vivos` (760) | `Hall / 100` trên `cv27` (1.570) |
| --- | ---: | ---: | ---: | ---: |
| `Whisper-large-v3` | 22.92% | 8.96 | 1.18 | 1.53 |
| `Qwen3-ASR-0.6B` | 23.66% | 5.01 | 0.53 | 3.50 |
| `vietnote_pretrained` | 13.32% | 3.19 | **0.66** | **0.64** |
| **`ve02_ep1_avg_wise065`** | **13.18%** | **3.03** | 0.92 | **0.64** |
| `hybrid_align_splice` | 13.56% | 4.51 | 1.05 | 0.76 |

*Nhận xét:*
- **`ve02_ep1_avg_wise065`** đạt điểm cân bằng tiếng Việt hoàn hảo: giảm cả `vi_only_wer` (`13.32% → 13.18%`) lẫn `en_hallucination_per100` (`3.19 → 3.03`) so với `VietNote` gốc.
- **`hybrid_align_splice`** đạt tổng WER tốt nhất trên G0 (`17.46%`) nhờ cứu thêm các câu G-Group có từ vay mượn, nhưng làm `en_hallucination_per100` trên các câu thuần Việt của G-Group nhích lên (`3.03 → 4.51`); trên `VIVOS` và `Common Voice 27`, tỷ lệ này vẫn cực thấp (`1.05` và `0.76 / 100 câu`).

---

## 5. Vận Hành, Tốc Độ (RTF) & Truy Xuất Nguồn Gốc

| Track | Thành phần | Thời lượng audio | Thời gian chạy | RTF | Ghi chú |
| --- | --- | ---: | ---: | ---: | --- |
| **C1 (`cs_ggroup_v1`)** | `vietnote_pretrained` (CPU 4T) | 4.721,7 s | 138,3 s | **0,0293** | `hyps_sha256`: `75ea5a14fc9c11de` |
| **C1 (`cs_ggroup_v1`)** | `ve02_ep1_avg_wise065` (CPU 4T) | 4.721,7 s | 206,7 s | **0,0438** | `hyps_sha256`: `f7d62fa987b36f08` |
| **C1 (`cs_ggroup_v1`)** | `hybrid_align_splice` | 1.260 câu | — | — | Kích hoạt `611/1260` (48,5%), ghép `444` câu, `guard_skips=3` |
| **C0 (`code_switch_v1_1`)** | `vietnote_pretrained` (CPU 4T) | 4.662,0 s | 132,1 s | **0,0283** | — |
| **C0 (`code_switch_v1_1`)** | `ve02_ep1_avg_wise065` (CPU 4T) | 4.662,0 s | 124,2 s | **0,0266** | — |
| **C0 (`code_switch_v1_1`)** | `Whisper-large-v3` (RTX 3050 int8) | 4.662,0 s | 917,7 s | **0,1969** | Model load `7,21 s` |
| **C0 (`code_switch_v1_1`)** | `hybrid_align_splice` | 658 câu | — | — | Kích hoạt `420/658` (63,8%), ghép `367` câu, `guard_skips=3` |
| **G0 (`general_v1`)** | `vietnote_pretrained` (CPU 4T) | 16.087,0 s | 614,0 s | **0,0382** | `hyps_sha256`: `a390028fe0a45244` |
| **G0 (`general_v1`)** | `ve02_ep1_avg_wise065` (CPU 4T) | 16.087,0 s | 620,4 s | **0,0386** | `hyps_sha256`: `3a94b109e95678ce` |
| **G0 (`general_v1`)** | `hybrid_align_splice` | 4.400 câu | — | — | Kích hoạt `801/4400` (18,2%), ghép `546` câu, `guard_skips=5` |

---

## 6. Kết Luận Chốt Cho Đánh Giá & Triển Khai

* **Nếu dùng 1 model nhẹ trên CPU (`sherpa-onnx`):** Chốt **`ve02_ep1_avg_wise065`** — nó tốt hơn hoặc tương đương `vietnote_pretrained` trên toàn bộ G0 (`17.60%` vs `17.94%`, `vi_only_wer 13.18%`, `Hall 3.03`), C1 (`25.10%` vs `25.87%`), C0 unseen (`80.00%` vs `82.35%`) và giảm tới `-10 pp` CS-WER trên hội thoại CS gần miền (`dev_interim_cs`).
* **Nếu ưu tiên độ chính xác Code-Switching tối đa (offline / two-pass GPU+CPU):** Chốt **`ve02_ep1_avg_wise065` + `hybrid_align_splice` (`Whisper-large-v3`)** — giữ nguyên tiếng Việt ở mức `17.46%` (G0), đồng thời hạ CS-WER xuống **`46.61%`** trên C1 (`-7.98 pp` so với VietNote gốc) và **`67.53%`** trên C0 unseen (`-14.82 pp` so với VietNote gốc, `-22.59 pp` so với Whisper đứng riêng), với `0` chi phí API và kiểm soát hoàn toàn cục bộ.
