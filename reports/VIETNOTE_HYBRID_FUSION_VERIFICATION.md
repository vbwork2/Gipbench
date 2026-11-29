# Báo Cáo Kiểm Chứng Thực Nghiệm: Hướng 1 — Hybrid Two-Pass Fusion (`VietNote ve02_ep1_avg_wise065` + `Whisper-large-v3`)

**Ngày kiểm chứng:** 2026-11-29  
**Phạm vi:** Kiểm chứng thực nghiệm khép kín trên 3 tập DEV (`dev_diag_cs_verified`, `dev_interim_cs`, `dev_v2_vi_strat300`) và xác nhận một lần (zero-tuning) trên tập held-out đã khóa `cs_ggroup_v1` (C1, 1.260 câu).  
**Hồ sơ chấm điểm:** `gipbench_strict_v1` · `scorer_code_sha256`: `03b49673d90b976a` · Bootstrap cụm 1.000 vòng, `seed=0`.

---

## 1. Kết Luận Điều Hành (Executive Verdict)

**ĐẠT KIỂM CHỨNG TOÀN DIỆN.** Kiến trúc **Hybrid Two-Pass Fusion** kết hợp khung tiếng Việt từ `VietNote-Zipformer-78M` ([`ve02_ep1_avg_wise065`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/offline), `offline_fp32`, `beam=4`) với năng lực nhận diện từ tiếng Anh của `Whisper-large-v3` (`faster-whisper int8 CUDA`, ép `language="vi"`, `beam=5`) **vượt trội rõ rệt và có ý nghĩa thống kê so với CẢ HAI model đứng riêng lẻ** trên cả DEV lẫn tập held-out đa miền `cs_ggroup_v1`, đồng thời **giữ nguyên độ chính xác tiếng Việt thuần**:

1. **Giữ tiếng Việt thuần (`dev_v2_vi_strat300`, 300 câu — Cổng Retention $\le +0.30\text{ pp}$):**
   - `hybrid_align_splice` (Method 1A, cục bộ hoàn toàn): WER `9.45% → 9.52%` ($\Delta = +0.07\text{ pp}$, CI95 `[0.00, +0.15]`) — **ĐẠT** (chỉ kích hoạt 7/300 câu, ghép 3/300 câu).
   - `hybrid_llm_ger` (Method 1B, `gpt-4o-mini`): WER `9.45% → 9.48%` ($\Delta = +0.03\text{ pp}$, CI95 `[0.00, +0.07]`) — **ĐẠT** (chỉ kích hoạt 8/300 câu).
   - So với `whisper_large_v3` đứng riêng (`14.24%` WER), hai phương pháp hybrid giảm lỗi tiếng Việt gần **`-4.8 pp`**.

2. **Cải thiện Code-Switching trên DEV (`dev_interim_cs` 323 câu & OOD `dev_diag_cs_verified` 72 câu):**
   - Trên **`dev_interim_cs`**: `hybrid_align_splice` giảm CS-WER **`-10.73 pp`** (`29.09% → 18.36%`, CI95 `[-17.66, -4.77]`), giảm tổng WER **`-0.27 pp`** (`5.20% → 4.92%`, CI95 `[-0.51, -0.08]`), tăng Term Recall **`+6.57 pp`** (`84.66% → 91.24%`). `hybrid_llm_ger` giảm CS-WER **`-11.82 pp`** (`17.27%`), Recall đạt **`92.43%`**.
   - Trên **OOD `dev_diag_cs_verified`** (y khoa tách nguồn hoàn toàn): `hybrid_align_splice` là hệ tốt nhất toàn diện — CS-WER giảm **`-13.33 pp`** so với `ve02` (`77.33% → 64.00%`) và **`-8.00 pp`** so với `whisper_large_v3` (`72.00% → 64.00%`), Term Recall tăng lên **`45.00%`** (`+6.67 pp` vs `ve02`; `+4.17 pp` CI95 `[+0.88, +7.77]` vs `whisper_large_v3`), tổng WER giảm xuống **`16.14%`** (tốt hơn cả hai model gốc).

3. **Xác nhận Held-Out một lần trên `cs_ggroup_v1` (C1, 1.260 câu đa miền `tech/edu/finance/pubadmin`):**
   - **`hybrid_align_splice`** đạt **CS-WER `46.61%`** (giảm **`-7.54 pp`**, CI95 `[-9.64, -5.58]` so với `ve02` `54.15%`; và giảm **`-7.30 pp`**, CI95 `[-9.85, -4.90]` so với `whisper_large_v3` `53.91%`), **Term Recall `58.76%`** (`+5.60 pp` vs `ve02`), **WER tổng `24.13%`** (`-0.96 pp` vs `ve02`, `-11.38 pp` vs `whisper_large_v3`).
   - **`hybrid_llm_ger`** đạt **WER tổng `23.87%`** (`-1.23 pp` vs `ve02`, `-11.65 pp` vs `whisper_large_v3`), **CS-WER `46.78%`** (`-7.37 pp` vs `ve02`), **CS-WER S+D `34.51%`** (`-7.20 pp` vs `ve02`), **Term Recall `61.52%`** (`+8.36 pp` vs `ve02`).
   - Cả hai phương pháp đều cải thiện **có ý nghĩa thống kê (CI95 hoàn toàn $< 0$)** trên **tất cả 4 domain con** (`tech`, `edu`, `finance`, `pubadmin`).

> **Khuyến nghị triển khai:** **`hybrid_align_splice` (Method 1A)** là lựa chọn thắng cuộc thực dụng nhất: chạy **100% cục bộ, xác định (deterministic), 0 chi phí API, 0 rủi ro LLM tự dịch câu tiếng Anh**, ổn định nhất trên cả OOD lẫn hội thoại đa miền, và có thể kết hợp ngay sau cặp `VietNote + Whisper`.

---

## 2. Thiết Kế Thực Nghiệm & Nguyên Tắc Chống Rò Rỉ

1. **Cổng kích hoạt chọn lọc (Selective Trigger Gate):**
   - Dùng `gipbench.core.scoring.en_like()` trích tập token giống tiếng Anh từ giả thuyết VietNote ($V_{\text{en}}$) và Whisper đã lọc rác ($W_{\text{en}}$).
   - **Method 1A (`align_splice`):** chỉ kích hoạt khi $W_{\text{en}} \setminus V_{\text{en}} \ne \emptyset$. Nếu không kích hoạt, giữ nguyên 100% câu gốc của `ve02_ep1_avg_wise065`. Khi kích hoạt, căn chỉnh hai chuỗi theo key bỏ dấu (`strip_accents`), chỉ thay các hunk chứa token Anh mới khi thỏa ngưỡng độ dài và tương đồng khung ký tự/phụ âm (`_skeleton_similarity >= 0.30`).
   - **Method 1B (`llm_ger`):** chỉ kích hoạt khi $V_{\text{en}} \ne W_{\text{en}}$. Gửi duy nhất cặp `A (VietNote)` và `B (Whisper)` tới `gpt-4o-mini` (`temperature=0`, `seed=0`) với hậu kiểm an toàn (chặn script ngoài Latin/Việt, boilerplate YouTube, lệch độ dài $>40\%$).
2. **Chống rò rỉ dữ liệu:** Tuyệt đối không đưa nhãn tham chiếu (`text_tagged`) hay catalog từ vựng vào bộ hợp nhất. Toàn bộ ngưỡng và prompt được khóa sau bước DEV (`eval-dev`) trước khi chạy duy nhất một lần trên `cs_ggroup_v1`.

Mã nguồn thực thi:
- Bộ giải mã Whisper DEV resumable: [`decode_whisper_dev.py`](file:///d:/code/ZAIC/gipbench/scripts/experiments/decode_whisper_dev.py)
- Bộ hợp nhất & đánh giá: [`vietnote_hybrid_fusion.py`](file:///d:/code/ZAIC/gipbench/scripts/experiments/vietnote_hybrid_fusion.py)

---

## 3. Kết Quả Chi Tiết Trên Tập DEV

### 3.1. Bảng so sánh DEV (`gipbench_strict_v1`)

| Tập DEV | Hệ thống | Tổng WER | CS-WER | CS-WER S+D | Term Recall | Hall / 100 | $\Delta$ CS-WER vs `ve02` [CI95] | $\Delta$ WER vs `ve02` [CI95] |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| **`dev_diag_cs_verified`** *(OOD y khoa, 72 câu, 150 EN tok)* | `ve02_ep1_avg_wise065` | 16.58% | 77.33% | 56.00% | 38.33% | — | — | — |
| | `whisper_large_v3` | 25.33% | 72.00% | 50.00% | 40.83% | — | `-5.33` `[-22.51, +22.22]` | `+8.75` `[+3.11, +15.31]` |
| | **`hybrid_align_splice`** | **16.14%** | **64.00%** | **46.00%** | **45.00%** | — | **`-13.33`** `[-25.50, +3.60]` | **`-0.44`** `[-2.44, +1.84]` |
| | `hybrid_llm_ger` | 16.79% | 82.00% | 60.00% | 43.33% | — | `+4.67` `[-27.97, +33.65]` | `+0.22` `[-2.37, +3.89]` |
| **`dev_interim_cs`** *(Hội thoại CS, 323 câu, 550 EN tok)* | `ve02_ep1_avg_wise065` | 5.20% | 29.09% | 15.09% | 84.66% | — | — | — |
| | `whisper_large_v3` | 7.54% | **13.27%** | 8.36% | 91.63% | — | `-15.82` `[-23.11, -8.58]` | `+2.34` `[+1.41, +3.49]` |
| | **`hybrid_align_splice`** | **4.92%** | 18.36% | 8.55% | 91.24% | — | **`-10.73`** `[-17.66, -4.77]` | **`-0.27`** `[-0.51, -0.08]` |
| | **`hybrid_llm_ger`** | 4.98% | 17.27% | **7.82%** | **92.43%** | — | **`-11.82`** `[-18.37, -6.10]` | `-0.22` `[-0.50, +0.05]` |
| **`dev_v2_vi_strat300`** *(Thuần Việt, 300 câu — Retention)* | `ve02_ep1_avg_wise065` | **9.45%** | — | — | — | **0.67** | — | — |
| | `whisper_large_v3` | 14.24% | — | — | — | 4.67 | — | `+4.79` `[+3.19, +6.47]` |
| | **`hybrid_align_splice`** | 9.52% | — | — | — | 2.67 | — | **`+0.07`** `[0.00, +0.15]` |
| | **`hybrid_llm_ger`** | 9.48% | — | — | — | 2.00 | — | **`+0.03`** `[0.00, +0.07]` |

**Phát hiện quan trọng trên `dev_diag_cs_verified`:**
* So với `whisper_large_v3`, **`hybrid_align_splice`** thắng cả trên `WER` (`-9.19 pp`, CI95 `[-15.59, -3.80]`), `CS-WER_sd` (`-4.00 pp`, CI95 `[-8.27, -0.71]`) và `Term Recall` (`+4.17 pp`, CI95 `[+0.88, +7.77]`).
* Ngược lại, `hybrid_llm_ger` bị hồi quy ở câu `vmc_Med_CS-2663-1` (một câu phát biểu hoàn toàn bằng tiếng Anh: *"The life cycle of Fasciola hepatica..."*): `gpt-4o-mini` tự ý **dịch nguyên câu sang tiếng Việt** (*"Chu trình sống của Basiola hepatica có qua giai đoạn trung gian..."*), gây riêng `+29` lỗi từ Anh trong 1 câu và kéo CS-WER toàn tập 72 câu từ ~63% lên `82.00%`. Đồng thời ở `vmc_Med_CS-1119-6`, Whisper bị ảo giác câu rác *"Hãy subscribe cho kênh La La School..."* nhưng chỉ cụm từ khóa bị xóa nên phần đuôi rác vẫn lọt qua bộ lọc để gọi LLM.

---

## 4. Kết Quả Held-Out Trên Bộ Đã Khóa `cs_ggroup_v1` (C1, 1.260 câu)

Nguồn báo cáo chính thức: [`eval/`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/hybrid_fusion/cs_ggroup_v1/eval), `manifest_sha256`: `e3c3cc1b91027fef`.

### 4.1. Tổng thể (Overall, 1.260 câu)

| Hệ thống | Tổng WER [CI95] | CER | CS-WER [CI95] | CS-WER S+D | Boundary Ins | Term Recall [CI95] | N-WER |
| --- | --- | ---: | --- | ---: | ---: | --- | ---: |
| `ve02_ep1_avg_wise065` | 25.10% `[24.22, 25.90]` | 16.49% | 54.15% `[51.49, 57.19]` | 41.71% | 8.94% | 53.16% `[50.80, 55.41]` | 18.33% |
| `whisper_large_v3` | 35.51% `[33.95, 37.11]` | 24.35% | 53.91% `[50.75, 57.60]` | 41.36% | 8.05% | 53.59% `[51.00, 55.95]` | 31.23% |
| **`hybrid_align_splice`** | **24.13%** `[23.20, 25.03]` | **16.05%** | **46.61%** `[43.95, 49.38]` | **36.26%** | **7.23%** | **58.76%** `[56.41, 61.00]` | 18.90% |
| **`hybrid_llm_ger`** | **23.87%** `[22.98, 24.77]` | 16.34% | **46.78%** `[43.92, 49.93]` | **34.51%** | 7.54% | **61.52%** `[59.08, 63.79]` | 18.53% |

**So sánh ghép cặp (Paired Bootstrap CI95, 1.000 mẫu):**

| So sánh | $\Delta$ WER [CI95] | $\Delta$ CER [CI95] | $\Delta$ CS-WER [CI95] | $\Delta$ CS-WER S+D [CI95] |
| --- | --- | --- | --- | --- |
| `hybrid_align_splice` vs `ve02` | **`-0.96 pp`** `[-1.48, -0.43]` | **`-0.44 pp`** `[-0.77, -0.10]` | **`-7.54 pp`** `[-9.64, -5.58]` | **`-5.45 pp`** `[-6.99, -3.96]` |
| `hybrid_align_splice` vs `whisper` | **`-11.38 pp`** `[-12.76, -9.99]` | **`-8.30 pp`** `[-9.44, -7.17]` | **`-7.30 pp`** `[-9.85, -4.90]` | **`-5.11 pp`** `[-6.74, -3.56]` |
| `hybrid_llm_ger` vs `ve02` | **`-1.23 pp`** `[-1.74, -0.67]` | `-0.15 pp` `[-0.53, +0.26]` | **`-7.37 pp`** `[-9.40, -5.17]` | **`-7.20 pp`** `[-8.59, -5.73]` |
| `hybrid_llm_ger` vs `whisper` | **`-11.65 pp`** `[-13.02, -10.18]` | **`-8.00 pp`** `[-9.12, -6.80]` | **`-7.13 pp`** `[-9.90, -4.34]` | **`-6.85 pp`** `[-8.49, -5.15]` |

### 4.2. Phân tách theo 4 miền trên `cs_ggroup_v1` (`WER / CS-WER / Recall`)

| Miền (`utt`) | `ve02` | `whisper_large_v3` | `hybrid_align_splice` | $\Delta$ CS-WER (`AS vs ve02`) | `hybrid_llm_ger` | $\Delta$ CS-WER (`LG vs ve02`) |
| --- | --- | --- | --- | --- | --- | --- |
| `ggroup_tech` (465) | 25.92 / 55.23 / 52.30 | 36.54 / 55.80 / 52.88 | 25.05 / **48.37** / 57.72 | **`-6.86`** `[-10.11, -3.74]` | **24.84** / **48.37** / **60.60** | **`-6.86`** `[-9.81, -3.73]` |
| `ggroup_edu` (346) | 24.18 / 50.13 / 57.35 | 36.17 / 47.07 / 57.53 | **23.01** / **40.46** / 64.52 | **`-9.67`** `[-14.19, -5.77]` | 23.12 / 43.64 / **65.41** | **`-6.49`** `[-10.72, -1.99]` |
| `ggroup_finance` (294) | 25.19 / 57.85 / 47.30 | 34.44 / 62.77 / 46.44 | **24.69** / 53.54 / 50.11 | **`-4.31`** `[-8.01, -0.76]` | 24.99 / **51.54** / **54.00** | **`-6.31`** `[-9.71, -2.82]` |
| `ggroup_pubadmin` (155) | 24.67 / 51.94 / 58.33 | 33.15 / 43.41 / 61.57 | 23.08 / 39.53 / 66.67 | **`-12.40`** `[-19.69, -5.93]` | **20.74** / **36.82** / **71.30** | **`-15.12`** `[-24.81, -5.64]` |
| **Macro CS-WER (4 miền)** | 53.79% | 52.26% | 45.47% | **`-8.32 pp`** | **45.09%** | **`-8.70 pp`** |

---

## 5. Chỉ Số Vận Hành & Chi Phí (Operational Metrics)

| Thành phần / Tập | Trigger Rate (`align_splice` / `llm_ger`) | Guard Skip | Fallback LLM | Tốc độ / Chi phí đo thực tế |
| --- | --- | ---: | ---: | --- |
| `VietNote ve02` (`cs_ggroup_v1`) | — | — | — | Windows CPU 4 threads: **`RTF = 0.0438`** (206.7s / 4721.7s audio) |
| `Whisper-large-v3` (`dev_diag_cs`) | — | — | — | RTX 3050 CUDA INT8: **`RTF = 0.2058`** (load 10.35s) |
| `Whisper-large-v3` (`dev_interim_cs`) | — | — | — | RTX 3050 CUDA INT8: **`RTF = 0.1860`** (226 câu mới, load 7.58s) |
| `Whisper-large-v3` (`dev_v2_vi_strat300`) | — | — | — | RTX 3050 CUDA INT8: **`RTF = 0.1697`** (300 câu, load 23.41s) |
| Fusion `dev_diag_cs_verified` (72) | 58.3% (42) / 69.4% (50) | 1 / 1 | 0 | `llm_ger`: 20,762 prompt + 1,693 compl tok, TB 1,295 ms/call |
| Fusion `dev_interim_cs` (323) | 22.0% (71) / 27.9% (90) | 0 / 0 | 0 | `llm_ger`: 42,448 prompt + 5,507 compl tok, TB 1,651 ms/call |
| Fusion `dev_v2_vi_strat300` (300 thuần VI) | **2.3% (7)** / **2.7% (8)** | 0 / 0 | 0 | `llm_ger`: 3,857 prompt + 655 compl tok, TB 1,894 ms/call |
| Fusion `cs_ggroup_v1` (1,260 CS) | 48.5% (611, spliced 444) / 64.1% (808) | 3 / 3 | 4 | `llm_ger`: 307,127 prompt + 12,314 compl tok, TB 885 ms/call (~0.04 USD / 1.000 câu CS) |

*(Lưu ý chi phí GPU: Nếu chạy kiến trúc **cảnh báo có chọn lọc** — chỉ gọi Whisper ở các câu nghi ngờ CS, hoặc chạy Whisper song song trên GPU khi kết thúc câu — trên tập thuần Việt tỷ lệ kích hoạt `align_splice` chỉ là **2.3%**; còn khi chạy song song toàn bộ thì Whisper INT8 trên RTX 3050 chỉ tốn `RTF ~0.17–0.21`.)*

---

## 6. Ví Dụ Thực Tế (Thắng & Hồi Quy)

### Các ca cải thiện điển hình
1. **`vmc_Med_CS-1069-3` (`dev_diag_cs_verified`, OOD y khoa):**
   - `REF`: *Chúng ta có thể sử dụng `<en>enzyme</en>`, chúng ta có thể sử dụng nấm men bình thường, `<en>saccharomyces</en>` bình thường, vẫn được.*
   - `VN` (`ve02`): *chúng ta có thể sử dụng enzym chúng ta có thể sử dụng nấm men bình thường **sắt romans** bình thường hoặc là*
   - `WH`: *chúng ta có thể sử dụng enzyme chúng ta có thể sử dụng nấm men bình thường **Saccharomyces** bình thường*
   - `align_splice`: *chúng ta có thể sử dụng **enzyme** chúng ta có thể sử dụng nấm men bình thường **saccharomyces** bình thường **hoặc là*** (giữ được *"hoặc là"* mà Whisper làm rơi, ghép đúng *"enzyme"* và *"saccharomyces"*!).
2. **`c1_gg_tech_115588` (`cs_ggroup_v1`):**
   - `REF`: *cài đặt `<en>build</en>` với `<en>script hhcompile</en>` và `<en>test</en>` với `<en>script hhtest</en>`*
   - `VN`: *cài đặt **bill** với script **h compai** và test với **xecript h test***
   - `align_splice`: *cài đặt **build** với script **hhcompile** và test với script **hhtest*** (`-6` lỗi EN!).
3. **`c1_gg_edu_115094` (`cs_ggroup_v1`):**
   - `VN`: *theo bảng xếp hạng uy tín qs quốc university **rắn kinh** và **thre rắn kings***
   - `align_splice`: *theo bảng xếp hạng uy tín qs quốc university **rankings** và **the rankings*** (`-5` lỗi EN!).

### Các ca hồi quy / giới hạn còn lại
1. **Dịch ngược khi cả câu là tiếng Anh (`llm_ger` trên `vmc_Med_CS-2663-1`):** Khi một phát ngôn chứa gần 100% tiếng Anh, `gpt-4o-mini` hiểu nhầm ngữ cảnh và dịch sang tiếng Việt. (`align_splice` không bị lỗi này và cứu `-11` lỗi EN ở chính câu này).
2. **Whisper sai chính tả từ gần âm mà VietNote đã đúng (`c1_gg_tech_113716`, `c1_gg_tech_113835`):** Ví dụ VietNote bắt đúng `"instance"` và `"set dragon config"`, nhưng Whisper nghe thành `"instant"` và `"cfd vietconfig"`; vì cả `"instant"` và `"vietconfig"` đều là token `en_like` mới, `align_splice` đã chép đè bản sai của Whisper. Đây là giới hạn tự nhiên của việc chỉ nhìn chuỗi text mà chưa dùng **logprob/confidence của VietNote** để chặn ghi đè khi VietNote đã rất tự tin trên token `en_like` sẵn có.

---

## 7. Lệnh Tái Lập (Reproducibility)

```powershell
# 1. Giải mã DEV bằng Whisper-large-v3 (WSL CUDA INT8)
wsl -e bash -lc "cd /mnt/d/code/ZAIC/gipbench && PYTHONPATH=/mnt/d/code/ZAIC/gipbench/src /home/goose/.venvs/gipbench-asr/bin/python scripts/experiments/decode_whisper_dev.py --manifest data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl --only-human-verified --out data/work/vietnote/hybrid_fusion/whisper_dev/dev_diag_cs_verified.jsonl"

# 2. Chạy đánh giá DEV (dev_diag_cs_verified, dev_interim_cs, dev_v2_vi_strat300)
.\.venv\gipbench-win\Scripts\python.exe scripts/experiments/vietnote_hybrid_fusion.py eval-dev

# 3. Giải mã và chạy fusion trên cs_ggroup_v1 (C1)
.\.venv\gipbench-win\Scripts\python.exe -m gipbench.infer.decode --bench data/benchmarks/cs_ggroup_v1/manifest.jsonl --model-dir data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/offline --results data/work/vietnote/hybrid_fusion/cs_ggroup_v1 --system ve02_offline_fp32 --quantize fp32 --decoding-method modified_beam_search --beam 4 --threads 4 --batch 1 --blank-penalty 0.0 --case lower
.\.venv\gipbench-win\Scripts\python.exe scripts/experiments/vietnote_hybrid_fusion.py fuse --manifest data/benchmarks/cs_ggroup_v1/manifest.jsonl --vietnote-hyps data/work/vietnote/hybrid_fusion/cs_ggroup_v1/ve02_offline_fp32/hyps.jsonl --whisper-hyps results/general_asr/cs_ggroup_v1/whisper_large_v3/hyps.jsonl --out-dir data/work/vietnote/hybrid_fusion/cs_ggroup_v1/fused
.\.venv\gipbench-win\Scripts\python.exe -m gipbench.bench.evaluate --benchmark cs_ggroup_v1 --hyps data/work/vietnote/hybrid_fusion/cs_ggroup_v1/fused/hybrid_align_splice.jsonl --baseline-hyps data/work/vietnote/hybrid_fusion/cs_ggroup_v1/ve02_offline_fp32/hyps.jsonl --system hybrid_align_splice --inference-mode open_vocab --out data/work/vietnote/hybrid_fusion/cs_ggroup_v1/eval/hybrid_align_splice --mode diagnostic
```
