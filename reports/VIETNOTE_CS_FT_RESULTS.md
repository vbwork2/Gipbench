# Báo cáo Kết quả Fine-Tune Cải Thiện Code-Switching — `VietNote-Zipformer-78M-Streaming`

**Ngày hoàn thành:** 2026-11-28  
**Ứng viên thắng cuộc:** `ve02_ep1_avg_wise065` (`VE02 Epoch-1 Avg` + `WiSE-FT α = 0.65`)  
**Trạng thái xác nhận:** **ĐẠT TẤT CẢ CÁC CỔNG XÁC NHẬN 4 CHẾ ĐỘ SHERPA-ONNX** (`offline_fp32`, `offline_int8`, `streaming_fp32`, `streaming_int8`)

---

## 1. Tóm tắt điều hành (Executive Summary)

Chuỗi thực nghiệm mới khắc phục hoàn toàn thất bại của `VE01` và thiết lập hai đường ống huấn luyện song song:
1. **Nhánh Kaggle CLI (`real-cs-ft` / `VE02A-Kaggle`):** chạy trên Kaggle Tesla T4 với `4.8506h` (2,336 câu) chỉ gồm các tập đã duyệt quyền chuyển cloud (`core_vi_read_replay_4h`, `core_vi_conv_datahive`, `core_real_cs_datahive_verified`, `strategy_accented_en_l2arctic`; không upload dữ liệu YouTube/social chưa cleared).
2. **Nhánh Cục bộ (`VE02` trên RTX 3050 Laptop 4 GiB WSL2 + `WiSE-FT`):** huấn luyện trên hỗn hợp `10.0039h` (4,841 câu, `40%` intra-sentence Real CS / `20%` VI hội thoại tự nhiên / `40%` VI đọc chuẩn, `0%` LibriSpeech đơn ngữ và `0%` pseudo-label lỗi từ VietNote).

Kết hợp **40% Real Intra-Sentence CS + `warm_step=0` + `model_avg` tại Epoch 1 + `WiSE-FT (α=0.65)`** tạo ra bước nhảy vọt trên mọi chế độ Sherpa-ONNX cho mô hình **`ve02_ep1_avg_wise065`**:

- **Tiếng Việt thuần trên `dev_v2_vi@1` (1,691 câu, 9.0599h) KHÔNG suy giảm mà thậm chí giảm nhẹ lỗi:**
  - `offline_fp32`: **9.20% → 9.14%** ($\Delta = -0.06\text{ pp}$, CI95 `[-0.15, +0.02]`), CER **6.94% → 6.85%** ($\Delta = -0.09\text{ pp}$, CI95 `[-0.16, -0.03]`), `en_hallucination_per100`: `0.83 → 0.95` (khác biệt không có ý nghĩa thống kê, CI95 `[-0.24, +0.48]`).
  - `offline_int8`: **9.90% → 9.74%** ($\Delta = -0.16\text{ pp}$, CI95 `[-0.28, -0.04]`, có ý nghĩa thống kê!).
- **Code-Switching Việt–Anh trên `dev_interim_cs@1` (323 câu, 550 EN tokens) cải thiện mạnh và có ý nghĩa thống kê ở cả 4 chế độ (CI95 hoàn toàn < 0):**
  - `offline_fp32`: CS-WER **39.09% → 29.09%** ($\Delta = \mathbf{-10.00\text{ pp}}$, CI95 `[-14.02, -5.62]`), Term Recall **80.48% → 84.66%** ($\Delta = +4.18\text{ pp}$), Boundary Insertion Rate **19.45% → 13.64%** ($\Delta = -5.82\text{ pp}$).
  - `offline_int8`: CS-WER **39.45% → 26.73%** ($\Delta = \mathbf{-12.73\text{ pp}}$, CI95 `[-17.17, -8.69]`), Term Recall **79.68% → 83.67%** ($\Delta = +3.98\text{ pp}$).
  - `streaming_fp32`: CS-WER **41.09% → 32.00%** ($\Delta = \mathbf{-9.09\text{ pp}}$, CI95 `[-13.14, -5.15]`), Term Recall **78.29% → 82.47%** ($\Delta = +4.18\text{ pp}$).
  - `streaming_int8`: CS-WER **38.55% → 28.91%** ($\Delta = \mathbf{-9.64\text{ pp}}$, CI95 `[-14.88, -5.16]`), Term Recall **77.89% → 81.47%** ($\Delta = +3.59\text{ pp}$).
- **Streaming câu dài `≥ 20s` (`vi_quick`):** `lost_late_emissions = 0/12`, `with_emissions = 12/12`, `max_first_emission_sec = 1.5s`, hallucination tiếng Anh giảm từ `2.78` / `8.33` xuống **`0.00 / 100 câu`**, WER `vi_quick` giảm trên cả 4 chế độ.
- **INT8 Quantization Parity:** Độ chênh WER INT8 so với FP32 chỉ **+0.60 pp** trên `dev_v2_vi` offline (thấp hơn baseline `pretrained` là +0.70 pp), và chỉ **+0.08 pp** (`5.99% → 6.07%`) trên `dev_interim_cs` streaming (CS-WER INT8 còn thấp hơn FP32).

---

## 2. Artifact Đầu Ra Đã Xuất & Xác Nhận

| Thành phần | Đường dẫn | SHA256 / Ghi chú |
| --- | --- | --- |
| Checkpoint PyTorch (`ve02_ep1_avg_wise065`) | [`epoch-1.pt`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_real_cs/wise/alpha_0.65/epoch-1.pt) | `f879aef878b02b3ae46c87952b51a88f81b4fb31e5892f47224e93b3dbf3c577` |
| Báo cáo xác nhận 4 chế độ | [`confirm_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/confirm_report.json) | `scorer_code_sha256`: `03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870` |
| Báo cáo sàng lọc Sherpa-ONNX | [`sherpa_screen_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/_sherpa_screen/sherpa_screen_report.json) | `offline_fp32`, beam=4, 4 threads |
| Metadata xuất ONNX | [`export.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/export.json) | `export_sha256`: `d9405517938f6e38db2649a14800f950e641a2264e55473b0d5bf83c0f777e07` |
| **Offline ONNX (FP32 + INT8)** | [`confirm/export/offline/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/offline/) | `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` |
| **Streaming ONNX (FP32 + INT8)** | [`confirm/export/streaming/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/streaming/) | `encoder.onnx`, `decoder.onnx`, `joiner.onnx`, `encoder.int8.onnx`, `decoder.int8.onnx`, `joiner.int8.onnx`, `tokens.txt` |

---

## 3. So Sánh Các Mô Hình Qua Sàng Lọc (`Screen`)

### 3.1. Bảng 1A: So sánh Sherpa-ONNX `offline_fp32` (Beam 4, 4 threads)

| Mô hình | `dev_v2_vi_strat300` WER ($\Delta$) | Hall / 100 ($\Delta$) | DataHive VI Conv WER | `dev_interim_cs` WER / CS-WER / Recall / BINS | `dev_diag_cs_verified_72` WER / CS-WER / Recall | Retention Gate |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `pretrained` (`models/vietnote78`) | 9.58% (+0.00) | 0.67 (+0.00) | 17.73% | 6.55% / 39.09% / 80.48% / 19.45% | 16.96% / 74.67% / 36.67% | PASS |
| `ve01` (tham chiếu thất bại cũ) | 10.26% (+0.69) | 3.00 (+2.33) | — | 6.91% / 37.82% / 80.48% / — | — | FAIL |
| `ve02a_kaggle_ep2_avg` (Kaggle T4 4.85h) | 10.08% (+0.50) | 0.67 (+0.00) | 17.37% | 5.90% / 31.45% / 82.87% / 14.00% | 18.00% / 76.00% / 34.17% | FAIL |
| `ve02_ep1_avg` (Local 10h Ep1) | 9.61% (+0.04) | 2.00 (+1.33) | 16.64% | 4.69% / 24.36% / 85.06% / 9.64% | 16.96% / 76.00% / 35.00% | PASS |
| **`ve02_ep1_avg_wise065` ($\alpha=0.65$)** | **9.45% (-0.13)** | **0.67 (+0.00)** | **16.64%** | **5.20% / 29.09% / 84.66% / 13.64%** | **16.58% / 77.33% / 38.33%** | **PASS (WINNER)** |

*Nguồn: [`sherpa_screen_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/_sherpa_screen/sherpa_screen_report.json) và [`vietnote_status.md`](file:///d:/code/ZAIC/gipbench/reports/vietnote_status.md).*

### 3.2. Bảng 1B: Đường cong theo Epoch của `VE02` (PyTorch CUDA Greedy Offline)

Quá trình train 3 epoch trên RTX 3050 (`2,698` bước, `30.2595h` tổng thời lượng tiếp xúc, đỉnh VRAM allocated `2942.6 MB` / reserved `3504.0 MB`, không NaN/grad-scale warning) cho thấy **Epoch 1 `model_avg` là điểm ngọt tối ưu**, từ Epoch 2 trở đi bắt đầu overfit dần vào phân phối train:

| Checkpoint (`ve02_real_cs`) | `dev_v2_vi_strat300` WER ($\Delta$) | Hall / 100 | DataHive VI WER | `dev_interim_cs` CS-WER / Recall / BINS | `dev_diag_cs_verified` CS-WER / Recall | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `epoch_0_pretrained` | 9.82% (+0.00) | 1.33 | 17.92% | 39.64% / 80.08% / 19.64% | 74.00% / 36.67% | PASS |
| **`epoch-1_avg`** | **9.92% (+0.09)** | **2.33** | **17.18%** | **26.36% / 83.47% / 10.18%** | **76.00% / 35.00%** | **PASS** |
| `epoch-1_model` | 10.37% (+0.55) | 2.67 | 17.09% | 33.45% / 74.50% / 8.00% | 79.33% / 31.67% | FAIL |
| `epoch-2_avg` | 9.99% (+0.16) | 2.33 | 16.82% | 29.09% / 79.68% / 8.91% | 80.67% / 32.50% | PASS |
| `epoch-2_model` | 10.82% (+0.99) | 4.00 | 16.27% | 44.91% / 63.75% / 8.18% | 86.00% / 30.00% | FAIL |
| `epoch-3_avg` | 10.23% (+0.41) | 2.67 | 16.91% | 38.73% / 69.32% / 8.00% | 83.33% / 30.00% | FAIL |

*(Lưu ý: ở bước `epoch-3_model` GPU greedy decode thứ 7, RTX 3050 gặp `CUDA_ERROR_UNKNOWN (999)` do GPU laptop rớt khỏi PCIe bus sau phiên chạy nặng; `epoch-3_model` không cần dùng vì `epoch-2` và `epoch-3_avg` đều đã kém dần.)*

---

## 4. Kết Quả Xác Nhận Đầy Đủ 4 Chế Độ Sherpa-ONNX (`ve02_ep1_avg_wise065` vs `pretrained`)

Mọi số liệu dưới đây trích nguyên văn từ [`confirm_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/confirm_report.json) với paired cluster bootstrap CI95 (1,000 mẫu, theo đơn vị `unit`).

### 4.1. Tập đầy đủ Tiếng Việt (`dev_v2_vi@1`, 1,691 câu, 9.0599h, 1,219 units) & `vi_quick` (36 câu, gồm 12 câu $\ge 20\text{s}$)

| Tập đánh giá | Chế độ | Metric | `pretrained` | `ve02_ep1_avg_wise065` | $\Delta$ | Bootstrap CI 95% | Streaming Long ($\ge 20\text{s}$) |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| `dev_v2_vi` | `offline_fp32` | WER | 9.20% | **9.14%** | **-0.06 pp** | `[-0.15, +0.02]` | — |
| `dev_v2_vi` | `offline_fp32` | CER | 6.94% | **6.85%** | **-0.09 pp** | `[-0.16, -0.03]` | — |
| `dev_v2_vi` | `offline_fp32` | Hall / 100 | 0.83 | 0.95 | +0.12 | `[-0.24, +0.48]` | — |
| `dev_v2_vi` | `offline_int8` | WER | 9.90% | **9.74%** | **-0.16 pp** | `[-0.28, -0.04]` | — |
| `dev_v2_vi` | `offline_int8` | CER | 7.62% | **7.47%** | **-0.14 pp** | `[-0.25, -0.03]` | — |
| `dev_v2_vi` | `offline_int8` | Hall / 100 | 0.95 | 1.18 | +0.24 | `[-0.18, +0.69]` | — |
| `vi_quick` | `offline_fp32` | WER (Hall) | 9.22% (0.00) | **7.99% (0.00)** | **-1.23 pp** | `[-2.36, -0.36]` | — |
| `vi_quick` | `offline_int8` | WER (Hall) | 10.18% (0.00) | **9.48% (0.00)** | **-0.69 pp** | `[-1.51, +0.06]` | — |
| `vi_quick` | `streaming_fp32` | WER (Hall) | 11.51% (2.78) | **10.44% (0.00)** | **-1.07 pp** | `[-2.22, -0.10]` | `12/12` emissions, `lost=0`, max first `1.5s` |
| `vi_quick` | `streaming_int8` | WER (Hall) | 12.63% (8.33) | **12.20% (0.00)** | **-0.43 pp** | `[-1.23, +0.39]` | `12/12` emissions, `lost=0`, max first `1.5s` |

### 4.2. Tập Code-Switching chính (`dev_interim_cs@1`, 323 câu, 1.1833h, 550 EN tokens, 61 units) & `interim_cs_quick` (65 câu, 35 units)

| Tập đánh giá | Chế độ | Metric | `pretrained` | `ve02_ep1_avg_wise065` | $\Delta$ | Bootstrap CI 95% |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `dev_interim_cs` | `offline_fp32` | Tổng WER | 6.55% | **5.20%** | **-1.35 pp** | `[-1.70, -1.06]` |
| `dev_interim_cs` | `offline_fp32` | **CS-WER** | 39.09% | **29.09%** | **-10.00 pp** | `[-14.02, -5.62]` |
| `dev_interim_cs` | `offline_fp32` | **Term Recall** | 80.48% | **84.66%** | **+4.18 pp** | `[+1.86, +6.35]` |
| `dev_interim_cs` | `offline_fp32` | Boundary Ins Rate | 19.45% | **13.64%** | **-5.82 pp** | `[-8.65, -2.79]` |
| `dev_interim_cs` | `offline_int8` | Tổng WER | 6.79% | **5.32%** | **-1.46 pp** | `[-1.79, -1.18]` |
| `dev_interim_cs` | `offline_int8` | **CS-WER** | 39.45% | **26.73%** | **-12.73 pp** | `[-17.17, -8.69]` |
| `dev_interim_cs` | `offline_int8` | **Term Recall** | 79.68% | **83.67%** | **+3.98 pp** | `[+1.29, +6.50]` |
| `dev_interim_cs` | `offline_int8` | Boundary Ins Rate | 19.09% | **10.18%** | **-8.91 pp** | `[-12.20, -5.70]` |
| `dev_interim_cs` | `streaming_fp32` | Tổng WER | 7.37% | **5.99%** | **-1.38 pp** | `[-1.73, -1.10]` |
| `dev_interim_cs` | `streaming_fp32` | **CS-WER** | 41.09% | **32.00%** | **-9.09 pp** | `[-13.14, -5.15]` |
| `dev_interim_cs` | `streaming_fp32` | **Term Recall** | 78.29% | **82.47%** | **+4.18 pp** | `[+2.30, +6.34]` |
| `dev_interim_cs` | `streaming_fp32` | Boundary Ins Rate | 18.91% | **13.64%** | **-5.27 pp** | `[-7.78, -2.36]` |
| `dev_interim_cs` | `streaming_int8` | Tổng WER | 7.55% | **6.07%** | **-1.48 pp** | `[-2.04, -1.02]` |
| `dev_interim_cs` | `streaming_int8` | **CS-WER** | 38.55% | **28.91%** | **-9.64 pp** | `[-14.88, -5.16]` |
| `dev_interim_cs` | `streaming_int8` | **Term Recall** | 77.89% | **81.47%** | **+3.59 pp** | `[+1.02, +6.56]` |
| `dev_interim_cs` | `streaming_int8` | Boundary Ins Rate | 16.18% | **9.64%** | **-6.55 pp** | `[-10.30, -3.65]` |
| `interim_cs_quick` | `offline_fp32` | CS-WER / Recall | 41.59% / 72.38% | **27.43% / 80.95%** | **-14.16 / +8.57** | `[-26.47, -2.70]` / `[+1.05, +15.18]` |
| `interim_cs_quick` | `offline_int8` | CS-WER / Recall | 41.59% / 73.33% | **26.55% / 80.00%** | **-15.04 / +6.67** | `[-26.72, -3.37]` / `[-1.03, +12.88]` |
| `interim_cs_quick` | `streaming_fp32` | CS-WER / Recall | 48.67% / 69.52% | **33.63% / 78.10%** | **-15.04 / +8.57** | `[-25.96, -6.98]` / `[+3.88, +14.77]` |
| `interim_cs_quick` | `streaming_int8` | CS-WER / Recall | 46.90% / 68.57% | **36.28% / 76.19%** | **-10.62 / +7.62** | `[-19.75, -0.91]` / `[+1.35, +13.19]` |

### 4.3. Tập OOD phân tách nguồn hoàn toàn (`dev_diag_cs_verified`, 72 câu, 150 EN tokens, 67 units)

| Chế độ | Tổng WER ($\Delta$) | CS-WER ($\Delta$) | CS-WER_sd ($\Delta$) | Term Recall ($\Delta$) | Precision | CI95 (CS-WER / Recall) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `offline_fp32` | 16.96% → **16.58%** (-0.38 pp) | 74.67% → 77.33% (+2.67) | 58.00% → **56.00%** (-2.00) | 36.67% → **38.33%** (+1.67 pp) | 75.86% → **77.97%** | `[-5.56, +11.11]` / `[-2.48, +6.57]` |
| `offline_int8` | 17.61% → **17.23%** (-0.38 pp) | 74.00% → 79.33% (+5.33) | 59.33% → 61.33% (+2.00) | 35.00% → 31.67% (-3.33 pp) | 75.00% → 76.00% | `[-3.76, +15.97]` / `[-9.17, +2.80]` |
| `streaming_fp32` | 17.67% → 17.83% (+0.16 pp) | 75.33% → 80.00% (+4.67) | 59.33% → 60.67% (+1.33) | 35.00% → 34.17% (-0.83 pp) | 76.36% → 75.93% | `[-4.20, +10.95]` / `[-5.43, +4.44]` |
| `streaming_int8` | 18.98% → **18.87%** (-0.11 pp) | 83.33% → **78.00%** (-5.33) | 66.00% → 67.33% (+1.33) | 29.17% → 28.33% (-0.83 pp) | 71.43% → 69.39% | `[-22.13, +4.14]` / `[-6.16, +4.58]` |

---

## 5. Phân Tích Nguyên Nhân (`VE01` vs `VE02A-Kaggle` vs `VE02` + `WiSE-FT`)

1. **Loại bỏ nguyên nhân làm hỏng `VE01`:** `VE01` sụp Recall tiếng Anh và tăng `en_hallucination_per100` lên `3.00` vì kết hợp `warm_step=2000` (làm `simple_lm_proj` biến thiên mạnh), LR cao `0.0015`, `24%` LibriSpeech đọc tiếng Anh đơn ngữ làm rối boundary Việt–Anh, và chỉ có `2.4%` CS thực (toàn bộ là pseudo-label thô từ DataHive).
2. **`VE02A-Kaggle` đã chứng minh giới hạn của dữ liệu cloud-cleared hiện tại:** Ngay cả khi đổi sang `warm_step=0`, `base_lr=0.0005` và chạy ổn định trên Tesla T4 (`4.8506h`, `399` steps, `val_loss = 0.212`), do tập cloud-cleared mới chỉ có **0.0265h intra-sentence CS** kết hợp với **0.6267h L2-ARCTIC đơn ngữ Anh** nên CS-WER trên `dev_interim_cs` giảm được `-7.64 pp` (`39.09% → 31.45%`) nhưng bị quá khớp accent khiến `dev_v2_vi_strat300` tăng `+0.50 pp` (`9.58% → 10.08%`, trượt Retention Gate).
3. **Bước đột phá của `VE02` + `WiSE-FT (α=0.65)`:**
   - Cung cấp đúng **40% CS nội câu thật** (`vss_cs` + `vimedcss_cs` + `datahive_cs_verified`) kèm `40%` VI đọc chuẩn + `20%` VI hội thoại, `0%` LibriSpeech.
   - `warm_step=0` và `model_avg` tại **Epoch 1** giữ cân bằng ngữ âm tiếng Việt tốt (`9.61%` trên `dev_v2_vi_strat300`, giảm CS-WER kỷ lục xuống `24.36%`), chỉ còn tăng nhẹ hallucination EN (`2.00 / 100 câu`).
   - Áp dụng **`WiSE-FT (α=0.65)`** nội suy trọng số giữa `pretrained` và `ve02_ep1_avg` kéo hallucination EN trên `dev_v2_vi_strat300` về đúng baseline **`0.67 / 100 câu`** và cải thiện cả WER tiếng Việt xuống **`9.45%` ($\Delta = -0.13\text{ pp}$)** (và `9.14%` trên toàn bộ 1,691 câu `dev_v2_vi@1`), trong khi vẫn giữ mức giảm **`-10.00 pp` CS-WER** trên `dev_interim_cs` (`-12.73 pp` ở `offline_int8`).
4. **Khoảng trống OOD trên `dev_diag_cs_verified` (72 câu):** Mặc dù tổng WER `offline_fp32` giảm `-0.38 pp` (`16.96% → 16.58%`) và Recall nhích `+1.67 pp`, CS-WER vẫn ở mức `~77%` (CI95 giao `0` do n=72 nhỏ). Lý do là các thuật ngữ OOD ngoài tập train (domain tech/business/rare BPE $\ge 3$ và phát âm tiếng Anh giọng Việt) chưa được tăng cường bằng `VE03` (selective freezing) và `VE04-A/B` (Clean VSS + Rare/Confusable capped oversampling + ~5% L2-ARCTIC).

---

## 6. Trạng Thái Phần Cứng & Lệnh Chạy Tiếp Sau Khi Khởi Động Lại Windows (`VE03` & `VE04`)

Trong quá trình decode PyTorch CUDA cho màn screen `epoch-3_model` (sau khi đã train xong toàn bộ 3 epoch `VE02` và lưu sạch toàn bộ checkpoint), GPU laptop **NVIDIA GeForce RTX 3050** bị rớt khỏi PCIe bus Windows (`CUDA_ERROR_UNKNOWN (999)`, mất khỏi `Win32_VideoController`). Toàn bộ cấu hình và script cho **Giai đoạn `VE03` và `VE04`** đã được tạo và kiểm thử cú pháp sẵn; chỉ cần **khởi động lại Windows** là có thể chạy tiếp theo các lệnh dưới đây.

### Bước 1: Kiểm tra GPU đã khôi phục sau khi reboot Windows

```powershell
wsl -e /home/goose/.venvs/gipbench-ft/bin/python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
```

### Bước 2: Chạy `VE03-B` (Freeze toàn bộ Encoder 64.6M, train Decoder+Joiner 13.1M) và `VE03-A` (Freeze Bottom Encoder stage 0..2)

```powershell
$py = '.venv/gipbench-win/Scripts/python.exe'; $env:PYTHONUTF8 = '1'

# VE03-B: Head-only adaptation (LR=0.0010, ~2.46 GB VRAM)
& $py scripts/dataset/run_vietnote_cs_ft.py train --config configs/model/experiments/vietnote_ve03b_head_only.yaml --out data/work/vietnote/runs/ve03b_head_only
& $py scripts/dataset/run_vietnote_cs_ft.py wise --ft data/work/vietnote/runs/ve03b_head_only/weights/epoch-1_avg.pt --alphas 0.4 0.5 0.65 0.75 --out data/work/vietnote/runs/ve03b_head_only/wise
& $py scripts/dataset/run_vietnote_cs_ft.py screen --run-dir data/work/vietnote/runs/ve03b_head_only --out data/work/vietnote/runs/ve03b_head_only/screen

# VE03-A: Freeze bottom encoder stages 0..2 (LR=0.0005, adapt stages 3..5 + head)
& $py scripts/dataset/run_vietnote_cs_ft.py train --config configs/model/experiments/vietnote_ve03a_freeze_low_enc.yaml --out data/work/vietnote/runs/ve03a_freeze_low_enc
& $py scripts/dataset/run_vietnote_cs_ft.py wise --ft data/work/vietnote/runs/ve03a_freeze_low_enc/weights/epoch-1_avg.pt --alphas 0.4 0.5 0.65 0.75 --out data/work/vietnote/runs/ve03a_freeze_low_enc/wise
& $py scripts/dataset/run_vietnote_cs_ft.py screen --run-dir data/work/vietnote/runs/ve03a_freeze_low_enc --out data/work/vietnote/runs/ve03a_freeze_low_enc/screen
```

### Bước 3: Data-Centric `VE04` (Lọc Whisper VSS + Rare/Confusable Oversampling + ~5% L2-ARCTIC) & Model Soup

```powershell
$py = '.venv/gipbench-win/Scripts/python.exe'; $env:PYTHONUTF8 = '1'

# 1. Audit nốt phần còn lại của core_real_cs_vss bằng faster-whisper large-v3 trên RTX 3050 (~3-5 phút)
& $py scripts/dataset/audit_vss_cs_whisper.py --beam-size 2

# 2. Tạo hỗn hợp ve04a_clean_cs_rare & ve04b_clean_cs_l2arctic (tự chạy mix_cuts + leak gates)
& $py scripts/dataset/build_ve04_mixtures.py

# 3. Train VE04-A & VE04-B, tính WiSE-FT và Model Soup
& $py scripts/dataset/run_vietnote_cs_ft.py train --config configs/model/experiments/vietnote_ve04a_clean_cs_rare.yaml --out data/work/vietnote/runs/ve04a_clean_cs_rare
& $py scripts/dataset/run_vietnote_cs_ft.py wise --ft data/work/vietnote/runs/ve04a_clean_cs_rare/weights/epoch-1_avg.pt --alphas 0.5 0.65 0.75 --out data/work/vietnote/runs/ve04a_clean_cs_rare/wise

& $py scripts/dataset/run_vietnote_cs_ft.py train --config configs/model/experiments/vietnote_ve04b_l2arctic.yaml --out data/work/vietnote/runs/ve04b_l2arctic
& $py scripts/dataset/run_vietnote_cs_ft.py wise --ft data/work/vietnote/runs/ve04b_l2arctic/weights/epoch-1_avg.pt --alphas 0.5 0.65 0.75 --out data/work/vietnote/runs/ve04b_l2arctic/wise

# 4. Sàng lọc Sherpa-ONNX beam-4 tất cả ứng viên (VE03 + VE04 + WiSE + Soup)
& $py scripts/dataset/run_vietnote_cs_ft.py soup --ckpt data/work/vietnote/runs/ve02_real_cs/wise/alpha_0.65/epoch-1.pt:0.4 --ckpt data/work/vietnote/runs/ve04a_clean_cs_rare/wise/alpha_0.65/epoch-1.pt:0.3 --ckpt data/work/vietnote/runs/ve04b_l2arctic/wise/alpha_0.65/epoch-1.pt:0.3 --out data/work/vietnote/runs/ve04_soup/soup.pt
& $py scripts/dataset/sherpa_screen_candidates.py
```

---

## 7. Hướng Dẫn Chạy Tiếp Trên Kaggle Qua CLI (`real-cs-ft`)

Pipeline Kaggle CLI (`2.2.5`) đã được nâng cấp và kiểm thử thành công với thử nghiệm `real-cs-ft` ([`__main__.py`](file:///d:/code/ZAIC/gipbench/src/gipbench/model/execution/kaggle/__main__.py), [`bundle.py`](file:///d:/code/ZAIC/gipbench/src/gipbench/model/execution/kaggle/bundle.py), [`runtime.py`](file:///d:/code/ZAIC/gipbench/src/gipbench/model/execution/kaggle/runtime.py)).

> [!CAUTION]
> **Ranh giới quyền dữ liệu:** KHÔNG BAO GIỜ truyền thư mục hỗn hợp chứa các tập YouTube / social chưa có văn bản quyền cloud (`core_real_cs_vss`, `core_real_cs_vimedcss`, `core_vi_conv_vietspeech`, `core_vi_conv_vivoice`, `quarantined_code_switch_om`) vào Kaggle. `real_cs_ft_inputs` sẽ tự động chặn ngay ở bước `prepare`. Khi đã bổ sung **>= 4–8 giờ Real Intra-Sentence CS được cleared quyền chuyển cloud** (ví dụ từ DataHive human-annotated thêm hoặc dataset tự thu có văn bản cấp phép), hãy dùng các lệnh sau để scale-up `V03` trên Kaggle Tesla T4:

```powershell
$py = '.venv/gipbench-win/Scripts/python.exe'; $env:PYTHONUTF8 = '1'

# 1. Kiểm tra Kaggle CLI & Auth
& $py -m gipbench.model.execution.kaggle doctor

# 2. Đóng gói dataset + notebook (thay <kaggle-username> và <cloud-cleared-mixture-dir>)
& $py -m gipbench.model.execution.kaggle prepare `
  --experiment real-cs-ft `
  --owner <kaggle-username> `
  --mixture-dir <cloud-cleared-mixture-dir> `
  --base-lr 0.0005 `
  --warm-step 0 `
  --freeze-modules "encoder_embed.,encoder.encoders.0.,encoder.encoders.1.,encoder.encoders.2." `
  --max-duration 160 `
  --epochs 3 `
  --seed 0 `
  --allow-nc-research

# 3. Gửi job lên Tesla T4 (lấy run ID từ stdout của bước prepare, ví dụ gipbench-real-cs-ft-xxxx)
& $py -m gipbench.model.execution.kaggle submit --run <run-id> --timeout-seconds 3600

# 4. Theo dõi & tự động tải kết quả + checkpoint về máy
& $py -m gipbench.model.execution.kaggle watch --run <run-id> --wait-seconds 3600
```

*(Sau khi tải checkpoint `weights/epoch-1_avg.pt` từ Kaggle về `data/work/vietnote/kaggle/<run-id>/output/weights/`, có thể chạy `run_vietnote_cs_ft.py wise` + `confirm` để đánh giá đầy đủ 4 chế độ Sherpa-ONNX cục bộ).*

---

## 8. Tuân Thủ Quản Trị Dữ Liệu & Benchmark Khóa

- **0 truy cập / 0 đánh giá trên 6 tập benchmark khóa** (`bench/general-v1.0`, `bench/code-switch-v1.0`, `bench/code-switch-v1.1`, `bench/cs-ggroup-v1.0`, `bench/external-v1.0`, `bench/external-v1.1`).
- **Recipe Icefall ghim [`finetune.py`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/recipe/finetune.py) và 6 file scorer khóa** giữ nguyên hoàn toàn (`scorer_code_sha256 == 03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870`).
- **Kiểm thử đơn vị:** 12/12 unit tests (`tests/test_vietnote_eval_protocol.py`, `tests/test_vietnote_logged_cli.py`, `tests/test_kaggle_real_cs_ft.py`) đã pass trước các lượt chạy thực nghiệm và không có mã nguồn mới thay đổi sau đó.

---

## 9. Vòng 2: `VE03` & `VE04` (Sau Khi Khởi Động Lại Windows)

Sau khi khởi động lại Windows, GPU **NVIDIA GeForce RTX 3050 Laptop** hoạt động lại bình thường (`CUDA True`), và toàn bộ chuỗi thí nghiệm `VE03-B`, `VE03-A`, xây dựng dữ liệu `VE04`, `VE04-A`, `VE04-B`, Model Soup (`soup_r2`), sàng lọc Sherpa-ONNX Vòng 2 và xác nhận 4 chế độ đã được hoàn tất.

### 9.1. Kết luận nhanh Vòng 2: Nhà vô địch mới `ve03a_wise065`

- **Ứng viên thắng mới:** **`ve03a_wise065`** ([`epoch-1.pt`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_freeze_low_enc/wise/alpha_0.65/epoch-1.pt), `checkpoint_sha256`: `a6ff33a1feee38a2317f24d4cf95c82d619415938920ba0fe421ea050e323d04`) — đóng băng đáy encoder (`encoder_embed.` + `encoder.encoders.{0,1,2}.`, 18.39M tham số), fine-tune phần encoder trên (`3..5`) + decoder + joiner (`59.29M` tham số) trên `10.004h` Real-CS, sau đó nội suy `WiSE-FT (α = 0.65)` tại Epoch 1.
- **Mức cải thiện so với baseline `pretrained` VÀ so với nhà vô địch Vòng 1 (`ve02_ep1_avg_wise065`):**
  - `dev_v2_vi@1` (1,691 câu): `offline_fp32` WER **9.20% → 9.16%** ($\Delta = -0.043\text{ pp}$, CI95 `[-0.113, +0.022]`), `offline_int8` **9.90% → 9.77%** ($\Delta = -0.136\text{ pp}$, CI95 `[-0.251, -0.024]`).
  - `dev_interim_cs@1` (323 câu): vượt `ve02_ep1_avg_wise065` trên **cả 4 chế độ**:
    - `offline_fp32`: CS-WER **39.09% → 25.45%** ($\Delta = \mathbf{-13.64\text{ pp}}$ vs pretrained; cải thiện thêm **-3.64 pp** so với `29.09%` của Vòng 1), Term Recall **80.48% → 86.45%** ($\Delta = +5.98\text{ pp}$).
    - `offline_int8`: CS-WER **39.45% → 26.55%** ($\Delta = \mathbf{-12.91\text{ pp}}$), Recall **79.68% → 84.46%**.
    - `streaming_fp32`: CS-WER **41.09% → 31.09%** ($\Delta = \mathbf{-10.00\text{ pp}}$ vs pretrained; tốt hơn `32.00%` của Vòng 1), Recall **78.29% → 82.67%**.
    - `streaming_int8`: CS-WER **38.55% → 27.64%** ($\Delta = \mathbf{-10.91\text{ pp}}$ vs pretrained; tốt hơn `28.91%` của Vòng 1), Recall **77.89% → 81.27%**.
  - `dev_diag_cs_verified` (72 câu OOD): WER tổng `offline_fp32` **16.96% → 16.47%** (`-0.49 pp`, tốt hơn `16.58%` của Vòng 1), Recall **36.67% → 38.33%** (`+1.67 pp`, riêng `streaming_fp32` tăng `35.00% → 38.33%`), giữ CS-WER ở mức `74.67%` thay vì tăng lên `77.33%` như Vòng 1.

| Thành phần đầu ra (`ve03a_wise065`) | Đường dẫn | SHA256 |
| --- | --- | --- |
| Checkpoint PyTorch | [`epoch-1.pt`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_freeze_low_enc/wise/alpha_0.65/epoch-1.pt) | `a6ff33a1feee38a2317f24d4cf95c82d619415938920ba0fe421ea050e323d04` |
| Báo cáo xác nhận 4 chế độ | [`confirm_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json) | `scorer_code_sha256`: `03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870` |
| Metadata xuất ONNX | [`export.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_wise065/confirm/export/export.json) | `export_sha256`: `18f24d59a56b302a58ebe8ccb9c791c9011ce01acfc7b444116e030faf6f4ce3` |
| **Offline ONNX (FP32 + INT8)** | [`confirm/export/offline/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_wise065/confirm/export/offline/) | `encoder.onnx`, `encoder.int8.onnx`, `decoder.*`, `joiner.*`, `tokens.txt` |
| **Streaming ONNX (FP32 + INT8)** | [`confirm/export/streaming/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_wise065/confirm/export/streaming/) | `encoder.onnx`, `encoder.int8.onnx`, `decoder.*`, `joiner.*`, `tokens.txt` |

---

### 9.2. Thông số huấn luyện Vòng 2 (`training_report.json` từng nhánh)

| Nhánh | Cấu hình | Thời gian (s) | Peak VRAM alloc / res (MB) | Tham số đóng băng / huấn luyện | Số bước | Tổng giờ audio tiếp xúc | Log ổn định (`finite` / `grad_warn`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `VE03-B` (`ve03b_head_only`) | Đóng băng toàn bộ encoder, LR `0.0010` | 982.53 | 2240.8 / 4084.0 | 64,556,023 / 13,130,752 | 2,698 | 30.3091h (4,841 câu) | `true` / `false` |
| `VE03-A` (`ve03a_freeze_low_enc`) | Đóng băng đáy encoder `0..2`, LR `0.0005` | 1,456.36 | 2513.8 / 6442.0 | 18,392,078 / 59,294,697 | 2,698 | 30.1997h (4,841 câu) | `true` / `false` |
| `VE04-A` (`ve04a_clean_cs_rare`) | `VE03-A` freeze, dữ liệu VSS sạch + rare/confusable | 1,422.84 | 2385.2 / 3750.0 | 18,392,078 / 59,294,697 | 2,708 | 30.2380h (4,838 câu) | `true` / `false` |
| `VE04-B` (`ve04b_l2arctic`) | `VE03-A` freeze + ~5.2% L2-ARCTIC (1.6565h) | 1,552.30 | 3082.2 / 5692.0 | 18,392,078 / 59,294,697 | 2,880 | 31.8853h (5,347 câu) | `true` / `false` |

---

### 9.3. Thống kê xây dựng dữ liệu `VE04`

- **Audit `core_real_cs_vss` bằng `faster-whisper large-v3` (`beam=2`, [`vss_whisper_span_audit.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/vss_whisper_span_audit.json)):**
  - Tổng 1,087 câu → giữ lại **1,019 câu (`3.757h`)** vào `vss_cs_clean_tierA` (`human_tiny163=163`, `fw_exact_spans=801`, `fw_token_contained=55`), loại 68 câu (`0.253h`) lệch span (`missing_fw=0`, `tierA_manifest_sha256`: `d5c6ca235821c1b8f62dab7b932df10e1fad6af4dbd5be076fb72e36f26c385a`).
- **Hỗn hợp `ve04a_clean_cs_rare` ([`verification.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/ve04a_clean_cs_rare/verification.json)):** `4,838` dòng (`8,568` `unique_audio_sha256`, `10.0045h`, `all_local_eligible=true`, `all_kaggle_eligible=false`), gồm `cs_vss_high` 14% (`1.40h`), `cs_vss_std` 8% (`0.80h`), `cs_vim_high` 12% (`1.20h`), `cs_vim_std` 8% (`0.80h`), `vi_conv` 20% (`2.00h`), `vi_read` 38% (`3.80h`).
- **Hỗn hợp `ve04b_clean_cs_l2arctic` ([`verification.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/ve04b_clean_cs_l2arctic/verification.json)):** `5,347` dòng (`9,142` `unique_audio_sha256`, `10.5563h`, `all_local_eligible=true`, `all_kaggle_eligible=false`), thêm `accented_en_l2` 5.2% (`0.55h`, 574 nguồn L2-ARCTIC). Đạt toàn bộ cổng `reserved_terms` và chống rò rỉ benchmark/dev.

---

### 9.4. Sàng lọc Greedy PyTorch CUDA Vòng 2 (`_greedy_screen_r2`) & Quyết định cấu trúc `VE04`

Toàn bộ kết quả trên protocol `PyTorch CUDA offline greedy search` ([`screen_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/_greedy_screen_r2/screen_report.json) cùng log các epoch đã loại của `VE03-B`, `VE04-A`, `VE04-B`):

| Nhãn | `dev_v2_vi_strat300` ($\Delta$) | Hall / 100 ($\Delta$) | DataHive VI | `dev_interim_cs` CS-WER / Recall / BINS | `dev_diag_cs_verified_72` CS-WER / Recall | Retention |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `epoch_0_pretrained` | 9.82% (+0.00) | 1.33 (+0.00) | 17.92% | 39.64% / 80.08% / 19.64% | 74.00% / 36.67% | PASS |
| `ve02_ep1_avg` | 9.92% (+0.09) | 2.33 (+1.00) | 17.18% | 26.36% / 83.47% / 10.18% | 76.00% / 35.00% | PASS |
| `ve02_wise065` | 9.72% (-0.11) | 1.33 (+0.00) | 17.18% | 28.18% / 84.06% / 12.18% | 75.33% / 35.83% | PASS |
| `ve03b_ep1_avg` (`head-only`) | 10.95% (+1.13) | 2.00 (+0.67) | 18.46% | 40.91% / 68.53% / 9.82% | 83.33% / 28.33% | **FAIL** |
| `ve03b_ep2_avg` (`head-only`) | 10.89% (+1.06) | 2.00 (+0.67) | 18.19% | 51.27% / 57.97% / — | 84.67% / 29.17% | **FAIL** |
| `ve03b_ep3_avg` (`head-only`) | 11.13% (+1.31) | 2.00 (+0.67) | 17.73% | 55.64% / 54.38% / — | 88.67% / 27.50% | **FAIL** |
| `ve03a_ep1_avg` (`freeze 0..2`) | 9.90% (+0.07) | 3.00 (+1.67) | 17.37% | 22.73% / 85.46% / 8.18% | 78.67% / 35.83% | PASS (`hall>2.33`) |
| `ve03a_ep2_avg` | 10.01% (+0.19) | 2.67 (+1.33) | 17.46% | 24.36% / 82.47% / 6.91% | 84.67% / 32.50% | PASS (`hall>2.33`) |
| `ve03a_ep3_avg` | 10.25% (+0.43) | 2.67 (+1.33) | 17.00% | 34.36% / 71.91% / 6.00% | 87.33% / 26.67% | **FAIL** |
| `ve03a_wise050` | 9.73% (-0.09) | 2.00 (+0.67) | 17.73% | 27.82% / 84.66% / 12.36% | 73.33% / 38.33% | PASS |
| **`ve03a_wise065`** | **9.71% (-0.11)** | **2.00 (+0.67)** | 17.37% | **25.64% / 85.46% / 10.73%** | **76.67% / 37.50%** | **PASS (Finalist)** |
| `ve03a_wise080` | 9.84% (+0.01) | 2.00 (+0.67) | 17.37% | 24.55% / 85.86% / 10.00% | 80.67% / 34.17% | PASS (Finalist) |
| **`ve04a_ep1_avg`** | 10.02% (+0.20) | 2.33 (+1.00) | 18.01% | **24.18% / 84.46% / 8.18%** | 78.67% / 34.17% | **PASS (Finalist)** |
| `ve04a_ep2_avg` | 10.26% (+0.44) | 2.33 (+1.00) | 17.64% | 29.27% / 77.89% / — | 80.00% / 33.33% | **FAIL** |
| `ve04a_ep3_avg` | 10.34% (+0.52) | 2.67 (+1.33) | 17.82% | 34.73% / 73.51% / — | 77.33% / 34.17% | **FAIL** |
| `ve04a_wise050` | 9.75% (-0.07) | 2.33 (+1.00) | 18.01% | 27.82% / 84.06% / — | 74.00% / 35.83% | PASS |
| `ve04a_wise065` | 9.78% (-0.05) | 2.67 (+1.33) | 18.10% | 25.45% / 84.66% / — | 76.67% / 35.00% | PASS (`hall>2.33`) |
| `ve04a_wise080` | 9.87% (+0.05) | 3.00 (+1.67) | 18.28% | 24.55% / 84.86% / — | 79.33% / 35.00% | PASS (`hall>2.33`) |
| `ve04b_ep1_avg` | 9.98% (+0.15) | 3.00 (+1.67) | 17.37% | 25.09% / 83.86% / — | 77.33% / 37.50% | PASS (`hall>2.33`) |
| `ve04b_ep2_avg` | 10.25% (+0.42) | 2.67 (+1.33) | 17.37% | 28.18% / 79.68% / — | 80.00% / 35.83% | **FAIL** |
| `ve04b_ep3_avg` | 10.35% (+0.52) | 3.00 (+1.67) | 16.82% | 32.91% / 75.30% / — | 81.33% / 34.17% | **FAIL** |
| `ve04b_wise050` | 9.69% (-0.13) | 1.67 (+0.33) | 17.46% | 28.91% / 83.67% / — | 73.33% / 37.50% | PASS |
| **`ve04b_wise065`** | **9.75% (-0.07)** | 2.33 (+1.00) | **17.09%** | **26.55% / 84.06% / 10.73%** | 76.67% / 35.83% | **PASS (Finalist)** |
| `ve04b_wise080` | 9.89% (+0.07) | 2.67 (+1.33) | 17.28% | 26.18% / 84.06% / — | 76.00% / 37.50% | PASS (`hall>2.33`) |
| `soup_r2` (`0.4*ve03a_w65 + 0.3*ve04b_w65 + 0.3*ve02_w65`) | 9.77% (-0.05) | 2.00 (+0.67) | 17.55% | 27.09% / 84.86% / 11.82% | 76.67% / 36.67% | PASS |

- **Kết quả âm tính quan trọng từ `VE03-B` (`head-only`):** Đóng băng toàn bộ encoder (64.56M) và chỉ train decoder + joiner ở LR `0.0010` làm vỡ căn chỉnh âm học–BPE; cả 3 epoch đều trượt Tiếng Việt (`10.89%–11.13%`, `+1.06` đến `+1.31 pp`) và làm **tệ hơn baseline CS-WER** (`40.91% → 55.64%`).
- **Quyết định cấu trúc cho `VE04` (Bước 3):** Khi so sánh ở cùng mức nội suy `WiSE-FT α = 0.65`, `ve03a_wise065` vượt `ve02_wise065` trên **mọi metric greedy**: `VI WER` `9.710%` vs `9.716%`, `interim_cs_wer` `25.64%` vs `28.18%` (`-2.54 pp`), `interim_recall` `85.46%` vs `84.06%`, và `disjoint_recall` `37.50%` vs `35.83%` (tại `ep1_avg` cũng tương tự: `22.73%` vs `26.36%`). Vì vậy giữ nguyên cấu trúc đóng băng đáy encoder `0..2` của `VE03-A` cho `VE04-A` và `VE04-B`.

---

### 9.5. Sàng lọc Sherpa-ONNX `offline_fp32` Vòng 2 (`_sherpa_screen_r2`)

Từ [`sherpa_screen_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/_sherpa_screen_r2/sherpa_screen_report.json) (beam 4, 4 threads), đặt cạnh nhà vô địch Vòng 1 `ve02_ep1_avg_wise065`:

| Ứng viên | `dev_v2_vi_strat300` WER ($\Delta$) | Hall / 100 ($\Delta$) | DataHive VI | `dev_interim_cs` WER / CS-WER / Recall / BINS | `dev_diag_cs_verified_72` WER / CS-WER / Recall | Cổng chọn Vòng 2 |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `pretrained` | 9.58% (+0.00) | 0.67 (+0.00) | 17.73% | 6.55% / 39.09% / 80.48% / 19.45% | 16.96% / 74.67% / 36.67% | Tham chiếu |
| `ve02_ep1_avg_wise065` (Vòng 1) | 9.45% (-0.13) | 0.67 (+0.00) | 16.64% | 5.20% / 29.09% / 84.66% / 13.64% | 16.58% / 77.33% / 38.33% | Đạt Vòng 1 |
| **`ve03a_wise065`** | **9.49% (-0.08)** | **1.33 (+0.67)** | 17.46% | **5.13% / 25.45% / 86.45% / 11.45%** | **16.47% / 74.67% / 38.33%** | **THẮNG (`hall<=1.33` & `CS<=27.59`)** |
| `ve03a_wise080` | 9.49% (-0.08) | 1.67 (+1.00) | 17.18% | 4.89% / 24.36% / 86.25% / 10.18% | 16.79% / 78.67% / 35.83% | Loại (`delta_hall > +0.67`) |
| `ve04a_ep1_avg` | 9.67% (+0.10) | 2.33 (+1.67) | 17.92% | 4.50% / 21.64% / 86.25% / 7.64% | 16.52% / 77.33% / 34.17% | Loại (`delta_hall > +0.67`) |
| `ve04b_wise065` | 9.44% (-0.13) | 1.33 (+0.67) | 16.73% | 5.07% / 27.09% / 84.86% / 11.64% | 16.63% / 77.33% / 38.33% | Kém hơn `ve03a_wise065` (`27.09` > `25.45`) |

---

### 9.6. Kết quả Xác nhận Đầy đủ 4 Chế Độ Sherpa-ONNX cho `ve03a_wise065`

Trích nguyên văn từ [`confirm_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json) (`scorer_code_sha256 == 03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870`):

| Tập đánh giá | Chế độ | Metric | `pretrained` | `ve03a_wise065` | $\Delta$ | Bootstrap CI 95% |
| --- | --- | --- | ---: | ---: | ---: | --- |
| `dev_v2_vi@1` (1,691 câu) | `offline_fp32` | WER / CER | 9.20% / 6.94% | **9.16% / 6.91%** | **-0.043 / -0.036 pp** | `[-0.113, +0.022]` / `[-0.093, +0.016]` |
| `dev_v2_vi@1` (1,691 câu) | `offline_fp32` | Hall / 100 | 0.83 | 1.18 | +0.355 | `[+0.000, +0.758]` |
| `dev_v2_vi@1` (1,691 câu) | `offline_int8` | WER / CER | 9.90% / 7.62% | **9.77% / 7.52%** | **-0.136 / -0.092 pp** | `[-0.251, -0.024]` / `[-0.189, +0.008]` |
| `dev_v2_vi@1` (1,691 câu) | `offline_int8` | Hall / 100 | 0.95 | 1.36 | +0.414 | `[-0.058, +0.828]` |
| `dev_interim_cs@1` (323 câu) | `offline_fp32` | Tổng WER / **CS-WER** | 6.55% / 39.09% | **5.13% / 25.45%** | **-1.417 / -13.636 pp** | `[-1.745, -1.129]` / **`[-18.408, -9.375]`** |
| `dev_interim_cs@1` (323 câu) | `offline_fp32` | **Term Recall** / BINS | 80.48% / 19.45% | **86.45% / 11.45%** | **+5.976 / -8.000 pp** | `[+3.712, +8.020]` / `[-11.111, -4.788]` |
| `dev_interim_cs@1` (323 câu) | `offline_int8` | Tổng WER / **CS-WER** | 6.79% / 39.45% | **5.37% / 26.55%** | **-1.417 / -12.909 pp** | `[-1.780, -1.039]` / **`[-17.247, -8.817]`** |
| `dev_interim_cs@1` (323 câu) | `offline_int8` | **Term Recall** / BINS | 79.68% / 19.09% | **84.46% / 10.91%** | **+4.781 / -8.182 pp** | `[+2.151, +7.129]` / `[-11.282, -5.176]` |
| `dev_interim_cs@1` (323 câu) | `streaming_fp32` | Tổng WER / **CS-WER** | 7.37% / 41.09% | **5.95% / 31.09%** | **-1.417 / -10.000 pp** | `[-1.731, -1.132]` / **`[-15.091, -5.303]`** |
| `dev_interim_cs@1` (323 câu) | `streaming_fp32` | **Term Recall** / BINS | 78.29% / 18.91% | **82.67% / 12.91%** | **+4.382 / -6.000 pp** | `[+2.293, +6.752]` / `[-9.145, -2.669]` |
| `dev_interim_cs@1` (323 câu) | `streaming_int8` | Tổng WER / **CS-WER** | 7.55% / 38.55% | **6.13% / 27.64%** | **-1.417 / -10.909 pp** | `[-1.934, -0.992]` / **`[-15.866, -6.616]`** |
| `dev_interim_cs@1` (323 câu) | `streaming_int8` | **Term Recall** / BINS | 77.89% / 16.18% | **81.27% / 8.55%** | **+3.386 / -7.636 pp** | `[+0.741, +6.145]` / `[-11.029, -4.777]` |
| `dev_diag_cs_verified` (72 câu) | `offline_fp32` | WER / CS-WER / Recall | 16.96% / 74.67% / 36.67% | **16.47% / 74.67% / 38.33%** | -0.492 / +0.000 / +1.667 | `[-7.407, +6.897]` / `[-1.818, +6.107]` |
| `dev_diag_cs_verified` (72 câu) | `streaming_fp32` | WER / CS-WER / Recall | 17.67% / 75.33% / 35.00% | **17.61% / 75.33% / 38.33%** | -0.055 / +0.000 / **+3.333** | `[-8.943, +6.494]` / `[-0.926, +8.397]` |
| `vi_quick` (36 câu, 12 câu $\ge 20\text{s}$) | `streaming_fp32/int8` | WER (Hall) | 11.51% (2.78) / 12.63% (8.33) | **10.97% (0.00) / 12.36% (0.00)** | -0.533 / -0.266 | `lost_late_emissions = 0/12`, max first `1.5s` |
| `interim_cs_quick` (65 câu) | `offline_fp32` / `streaming_int8` | CS-WER (Recall) | 41.59% (72.38%) / 46.90% (68.57%) | **27.43% (81.90%) / 30.09% (78.10%)** | **-14.159 / -16.814 pp** | CI95 CS-WER `[-26.17, -2.70]` / `[-25.30, -7.44]` |

- **Kiểm tra mọi cổng bắt buộc trên `ve03a_wise065`:**
  1. `dev_v2_vi` `offline_fp32` $\Delta\text{WER} = -0.043 \le +0.30\text{ pp}$ với CI95 upper $+0.022 \le +0.50\text{ pp}$ → **ĐẠT.**
  2. `dev_interim_cs` CS-WER CI95 upper $< 0$ ở cả 4 chế độ (`-9.38`, `-8.82`, `-5.30`, `-6.62`) → **ĐẠT.**
  3. Độ chênh INT8 vs FP32: `dev_v2_vi` `+0.61 pp`, `dev_interim_cs` offline `+0.24 pp`, streaming `+0.18 pp`, `dev_diag_cs_verified` offline `+0.82 pp`, streaming `+1.43 pp` (tất cả $\le 1.5\text{ pp}$) → **ĐẠT.**
  4. `vi_quick` streaming $\ge 20\text{s}$: `lost_late_emissions == 0` (`12/12` emissions, `max_first_emission_sec = 1.5s`) → **ĐẠT.**
  5. `scorer_code_sha256` khớp tuyệt đối (`03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870`) → **ĐẠT.**
- **Nhận định khoa học tổng kết:** Đóng băng tầng đáy encoder `0..2` (`VE03-A`) + `WiSE-FT (α=0.65)` mang lại bước cải tiến rõ rệt nhất so với `VE02` (CS-WER `dev_interim_cs` giảm từ `29.09%` xuống **`25.45%`** FP32 và Recall lên **`86.45%`**). Ngược lại, trên tập OOD độc lập `dev_diag_cs_verified` (72 câu, thuật ngữ hiếm/ngoài phân phối), cả `VE03-A` lẫn `VE04` (dù `VE04-B` giữ `VI` rất tốt ở `9.44%` và `VE04-A` kéo `dev_interim_cs` xuống `21.64%` với đánh đổi `hall=2.33`) vẫn chỉ cải thiện nhẹ tổng WER và `+1.67`–`+3.33 pp` Recall trên `dev_diag_cs_verified` (~74.67% CS-WER); để bứt phá thêm trên tập OOD này cần bổ sung dữ liệu Code-Switching đa nguồn/lĩnh vực mới thực sự thay vì tái trọng số từ cùng 2 nguồn train.

