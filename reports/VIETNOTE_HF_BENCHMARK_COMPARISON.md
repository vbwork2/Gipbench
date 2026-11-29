# Báo Cáo Đối Chiếu Nghiên Cứu Trên 3 Bộ Benchmark Model Card HuggingFace (`FLEURS vi`, `VietMed`, `GigaSpeech2 vi`)

**Ngày hoàn thành:** 2026-11-29  
**Mục tiêu:** Đánh giá ngang bằng (apples-to-apples) giữa checkpoint gốc công bố trên [`Kaisye/VietNote-Zipformer-78M-Streaming`](file:///d:/code/ZAIC/gipbench/models/vietnote78/README.md) (`vietnote_pretrained`, revision `69eec0a8`), bản fine-tune **`ve02_ep1_avg_wise065`**, hệ thống **`hybrid_align_splice`** (Method 1A cục bộ: `ve02 + Whisper-large-v3`), cùng các hệ thống tham chiếu (`Whisper-large-v3`, `Gipformer 1.5`, `VieGem-ASR`) trên **100% ba bộ test công khai** từ model card HF:
- **`fleurs_vi`** (test, giọng đọc Wikipedia): **857 câu** (`3,004h`, `902` token `en_like`)
- **`vietmed`** (test, hội thoại y khoa đa vùng 8 kHz upsampled): **3.437 câu** (`6,022h`, `600` token `en_like`)
- **`gigaspeech2_vi`** (test, YouTube đa chủ đề): **4.422 câu** (`11,024h`, `2.857` token `en_like`)  
*(Tổng cộng: **8.716 câu / 20,050 giờ**, trích từ manifest đã khóa [`external_v1_1`](file:///d:/code/ZAIC/gipbench/configs/bench/benchmarks/external_v1_1.yaml).)*

**Hồ sơ chấm điểm:** `gipbench_strict_v1` · `scorer_code_sha256`: `03b49673d90b976a` · Bootstrap cụm 1.000 vòng (`seed=0`; `boot_unit=sentence_id` cho `fleurs_vi`, `boot_unit=speaker` cho `vietmed` & `gigaspeech2_vi`).  
**Lưu ý phương pháp luận khi so với bảng HF Model Card:** Bảng trên [`models/vietnote78/README.md`](file:///d:/code/ZAIC/gipbench/models/vietnote78/README.md#L135-L145) báo cáo **streaming** SyER với `vnasr.text.normalize_text 1.3` (`FLEURS 6.89%`, `VietMed 13.87%`, `GigaSpeech2 10.65%`, `FLEURS+VIVOS 6.88%`), còn toàn bộ cột đo lại trong báo cáo này dùng **`offline_fp32` (`beam=4`, `threads=4`)** dưới cùng chuẩn **`gipbench_strict_v1`** để đảm bảo công bằng tuyệt đối khi tính $\Delta$ và CI95 so với chính `vietnote_pretrained`. Riêng 1 câu duy nhất vượt giới hạn ~45s của offline ONNX (`e0_vietmed_utt_id_test_000865`, dài `49,0s`) được chia đoạn `20,0s` theo đúng chuẩn CLI upstream cho cả `vietnote_pretrained` lẫn `ve02_ep1_avg_wise065`.

---

## 1. Bảng Tổng Hợp Chính (WER / CER & Độ Chính Xác Từ Tiếng Anh `en_like`)

### 1.1. Tổng WER / SyER (%) và CER (%)

| Hệ thống | `FLEURS vi` (857 câu) WER [CI95] / CER | `VietMed` (3.437 câu) WER [CI95] / CER | `GigaSpeech2 vi` (4.422 câu) WER [CI95] / CER | `VIVOS` *(từ G0, 760 câu)* WER |
| --- | --- | --- | --- | ---: |
| *HF Model Card (streaming, normalizer 1.3)* | *6,89% / —* | *13,87% / —* | *10,65% / —* | *(FLEURS+VIVOS: 6,88%)* |
| `Gipformer 1.5` (68M, beam 4) | 6,21% `[5,52, 6,95]` / 3,52% | **12,43%** `[9,31, 15,20]` / **9,84%** | **6,37%** `[6,20, 6,54]` / **3,65%** | **4,51%** |
| `VieGem-ASR` (359M, greedy) | 7,36% `[6,68, 8,14]` / 4,42% | 14,83% `[11,64, 17,90]` / 11,93% | 9,50% `[9,27, 9,74]` / 5,68% | 6,68% |
| `Whisper-large-v3` (1.55B int8, ép `vi`) | 7,54% `[6,89, 8,24]` / 3,74% | 41,65% `[35,14, 48,18]` / 32,64% | 12,66% `[12,32, 13,00]` / 8,03% | 8,83% |
| `vietnote_pretrained` (gốc HF, offline FP32) | 5,56% `[4,94, 6,26]` / 3,23% | 13,56% `[10,46, 16,43]` / 10,88% | 9,62% `[9,38, 9,86]` / 5,67% | 5,54% |
| **`ve02_ep1_avg_wise065` (FT)** | 5,67% `[5,07, 6,35]` / 3,24% | 13,77% `[10,68, 16,55]` / 11,22% | 8,98% `[8,76, 9,21]` / 5,34% | 5,61% |
| **`hybrid_align_splice` (FT + Hybrid)** | **5,11%** `[4,55, 5,76]` / **2,77%** | 14,50% `[11,43, 17,24]` / 11,81% | **8,33%** `[8,14, 8,54]` / **4,99%** | 5,62% |

*(Trên `FLEURS vi`, `vietnote_pretrained` offline đạt `5,56%`, và khi kết hợp `VIVOS` `5,54%` cho mức `~5,55%`, phù hợp với nhận xét trong model card HF rằng bản offline tốt hơn streaming ~1 điểm phần trăm).*

### 1.2. Độ chính xác từ tiếng Anh / ngoại lai (`en_like` token trong reference)

Vì `external_v1_1` không gắn nhãn `<en>` thủ công, báo cáo đo chính xác theo từng token `en_like(tok)` (từ Latin không dấu không thuộc âm tiết tiếng Việt, gồm thuật ngữ chuyên ngành, tên riêng, đơn vị đo) sau căn chỉnh `gipbench_strict_v1`:

| Hệ thống | `FLEURS vi` (902 tok) `EN_acc` [CI95] / `EN_wer` | `VietMed` (600 tok) `EN_acc` [CI95] / `EN_wer` | `GigaSpeech2 vi` (2.857 tok) `EN_acc` [CI95] / `EN_wer` |
| --- | --- | --- | --- |
| `Gipformer 1.5` | 24,39% `[19,51, 29,61]` / 92,68% | 52,00% `[27,48, 68,78]` / 65,33% | 48,55% `[46,13, 50,66]` / 54,78% |
| `VieGem-ASR` | 30,16% `[25,34, 35,73]` / 85,25% | 53,50% `[32,90, 67,92]` / 64,67% | 46,10% `[43,82, 48,20]` / 63,35% |
| `Whisper-large-v3` | **50,00%** `[44,58, 55,59]` / 64,30% | 43,17% `[32,72, 62,08]` / 72,67% | **70,49%** `[68,42, 72,67]` / **32,03%** |
| `vietnote_pretrained` (gốc) | 35,59% `[30,82, 41,23]` / 74,17% | 50,67% `[28,41, 65,10]` / 76,17% | 35,00% `[32,63, 37,41]` / 108,61% |
| **`ve02_ep1_avg_wise065`** | 35,25% `[30,34, 41,11]` / 75,83% | 53,33% `[31,12, 67,35]` / 69,67% | 43,16% `[40,62, 45,52]` / 78,72% |
| **`hybrid_align_splice`** | **48,89%** `[43,33, 54,51]` / **60,31%** | **61,00%** `[47,46, 72,91]` / **57,00%** | **68,08%** `[65,95, 70,13]` / **35,46%** |

---

## 2. So Sánh Ghép Cặp Có Ý Nghĩa Thống Kê (Paired Bootstrap CI95)

| Bộ dữ liệu | So sánh ghép cặp | $\Delta$ WER [CI95] | $\Delta$ CER [CI95] | $\Delta$ `EN_acc` [CI95] | $\Delta$ `EN_wer` [CI95] |
| --- | --- | --- | --- | --- | --- |
| **`FLEURS vi`** | `ve02` vs `pretrained` | `+0,11` `[-0,02, +0,23]` | `+0,01` `[-0,08, +0,10]` | `-0,33` `[-1,88, +1,39]` | `+1,66` `[-0,71, +3,89]` |
| | **`hybrid` vs `pretrained`** | **`-0,45`** `[-0,69, -0,21]` | **`-0,46`** `[-0,65, -0,30]` | **`+13,30`** `[+9,59, +17,18]` | **`-13,86`** `[-19,43, -8,74]` |
| | `hybrid` vs `whisper` | **`-2,44`** `[-2,85, -2,05]` | **`-0,98`** `[-1,26, -0,72]` | `-1,11` `[-2,10, -0,12]` | **`-3,99`** `[-7,41, -1,25]` |
| **`VietMed`** | `ve02` vs `pretrained` | `+0,21` `[0,00, +0,37]` | `+0,34` `[+0,12, +0,54]` | **`+2,67`** `[+0,32, +4,58]` | **`-6,50`** `[-12,08, -2,25]` |
| | `hybrid` vs `pretrained` | `+0,94` `[+0,70, +1,15]` | `+0,93` `[+0,73, +1,12]` | **`+10,33`** `[+5,38, +20,15]` | **`-19,17`** `[-37,50, -11,38]` |
| | `hybrid` vs `whisper` | **`-27,15`** `[-32,64, -21,93]` | **`-20,83`** `[-25,32, -16,41]` | **`+17,83`** `[+6,53, +26,30]` | `-15,67` `[-23,30, +2,45]` |
| **`GigaSpeech2 vi`** | **`ve02` vs `pretrained`** | **`-0,64`** `[-0,74, -0,54]` | **`-0,33`** `[-0,40, -0,26]` | **`+8,16`** `[+6,75, +9,56]` | **`-29,89`** `[-33,59, -26,52]` |
| | **`hybrid` vs `pretrained`** | **`-1,28`** `[-1,44, -1,14]` | **`-0,68`** `[-0,77, -0,59]` | **`+33,08`** `[+30,28, +35,78]` | **`-73,15`** `[-78,90, -67,36]` |
| | `hybrid` vs `whisper` | **`-4,33`** `[-4,60, -4,06]` | **`-3,03`** `[-3,27, -2,82]` | `-2,42` `[-3,64, -1,32]` | `+3,43` `[+2,09, +4,99]` |

### Phân tích khoa học 3 phát hiện cốt lõi
1. **Trên lời nói tự nhiên YouTube chuẩn 16 kHz (`GigaSpeech2 vi`, 4.422 câu — hoàn toàn zero-shot với VietNote):**
   - Chỉ riêng bước **FT (`ve02_ep1_avg_wise065`)** đã giảm WER có ý nghĩa thống kê (`9,62% → 8,98%`, `-0,64 pp`), đồng thời tăng `EN_acc` từ `35,00% → 43,16%` (`+8,16 pp`) và giảm lỗi từ Anh `EN_wer` gần `30 điểm` (`108,61% → 78,72%`).
   - Khi ghép **`hybrid_align_splice`**, tổng WER tiếp tục giảm xuống **`8,33%`** (`-1,28 pp` so với gốc, tốt hơn cả `VieGem` `9,50%` và `Whisper` `12,66%`), và độ chính xác từ tiếng Anh/tên riêng tăng **gần gấp đôi** từ **`35,00% → 68,08%`** (`+33,08 pp`)!
2. **Trên giọng đọc giàu tên riêng/thuật ngữ (`FLEURS vi`, 857 câu):**
   - `ve02` giữ nguyên hiệu năng gốc (`5,67%` vs `5,56%`), còn **`hybrid_align_splice`** đạt **WER thấp nhất toàn bảng (`5,11%`)** — thắng cả `VietNote` gốc (`5,56%`), `Gipformer 1.5` (`6,21%`), `VieGem` (`7,36%`) lẫn `Whisper` (`7,54%`), trong khi `EN_acc` nhảy vọt `+13,30 pp` (`35,59% → 48,89%`).
3. **Phát hiện giới hạn quan trọng trên audio hội thoại băng hẹp 8 kHz (`VietMed`, 3.437 câu):**
   - Trên `VietMed` (audio talkshow/bệnh viện 8 kHz nhiều nhiễu), `Whisper-large-v3` bị **sụp đổ nặng** ở tiếng Việt (`WER 41,65%`, ảo giác `47,91` từ Anh/100 câu thuần Việt).
   - Nhờ bộ lọc căn chỉnh bảo thủ, `hybrid_align_splice` **chặn tới 97% mức sụp đổ của Whisper** (`41,65% → 14,50%`) và vẫn nâng độ chính xác thuật ngữ y khoa tiếng Anh lên **cao nhất toàn bảng (`61,00%`, `+10,33 pp` vs gốc)**. Tuy nhiên, một phần nhỏ ảo giác từ Whisper vẫn lọt qua khiến WER tổng nhích `+0,94 pp` (`13,56% → 14,50%`) và `Hall/100` tăng `1,17 → 3,47`.
   - Ngược lại, **`ve02_ep1_avg_wise065` đứng riêng** tăng được `EN_acc` y khoa có ý nghĩa thống kê (`50,67% → 53,33%`, `+2,67 pp`, CI `[+0,32, +4,58]`) với mức chênh WER rất nhỏ (`+0,21 pp`). Đây là bằng chứng thực nghiệm rõ ràng về **điều kiện biên chất lượng audio** khi dùng Whisper làm pass 2!

---

## 3. Phân Tích Theo Vùng Giọng Trên `VietMed` (`WER / EN_acc`)

*(Đối chiếu trực tiếp với mục "Limitations — Accents" trên model card HF của tác giả.)*

| Vùng giọng (`utt` / `en_tok`) | `Gipformer 1.5` | `VieGem-ASR` | `Whisper-large-v3` | `vietnote_pretrained` | `ve02_ep1_avg_wise065` | `hybrid_align_splice` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **North** (693 / 45) | **8,19%** / **62,22%** | 10,55% / 44,44% | 44,12% / 33,33% | 9,80% / 37,78% | 10,03% / 44,44% | 10,90% / 53,33% |
| **South East** (750 / 119) | **6,76%** / 81,51% | 9,11% / 80,67% | 32,30% / 78,15% | 7,84% / 80,67% | 8,27% / 79,83% | 8,80% / **85,71%** |
| **South West** (1.164 / 138) | **15,50%** / 24,64% | 16,61% / 28,99% | 40,16% / 41,30% | 15,97% / 26,09% | 15,82% / 28,99% | 16,75% / **47,83%** |
| **South Central Coast** (809 / 296) | **16,13%** / 51,35% | 20,47% / 55,41% | 49,95% / 31,42% | 17,92% / 52,03% | 18,42% / 55,41% | 18,96% / **58,45%** |
| **North Central Coast** (21 / 2) | 31,27% / 50,00% | 30,99% / 50,00% | 40,00% / 50,00% | **28,73%** / 50,00% | 29,01% / 50,00% | 29,01% / 50,00% |

*Nhận xét:* Độ chính xác từ tiếng Anh của `hybrid_align_splice` tăng mạnh nhất ở **South West (`26,09% → 47,83%`, `+21,74 pp`)** và **North (`37,78% → 53,33%`, `+15,55 pp`)**, đồng thời dẫn đầu trên **South East (`85,71%`)** và **South Central Coast (`58,45%`)**.

---

## 4. Kiểm Toán Giữ Tiếng Việt (`vi_only_wer`), Ảo Giác & Tỷ Lệ Kích Hoạt

| Bộ dữ liệu | Hệ thống | `vi_only_wer` | `en_hallucination_per100` | Trigger Rate / Spliced | Guard Skips |
| --- | --- | ---: | ---: | --- | ---: |
| **`FLEURS vi`** *(857)* | `vietnote_pretrained` | **2,70%** | 4,31 | — | — |
| | `ve02_ep1_avg_wise065` | 2,78% | **4,08** | — | — |
| | `Whisper-large-v3` | 5,40% | 4,76 | — | — |
| | `hybrid_align_splice` | 2,80% | 4,76 | 263 / 857 (30,7%) · spliced 249 | 0 |
| **`VietMed`** *(3.437)* | `vietnote_pretrained` | **12,80%** | **1,17** | — | — |
| | `ve02_ep1_avg_wise065` | 13,04% | 1,57 | — | — |
| | `Whisper-large-v3` | 40,91% | **47,91** | — | — |
| | `hybrid_align_splice` | 13,88% | 3,47 | 865 / 3437 (25,2%) · spliced 130 | 3 |
| **`GigaSpeech2 vi`** *(4.422)* | `vietnote_pretrained` | 8,66% | **1,11** | — | — |
| | `ve02_ep1_avg_wise065` | **8,63%** | 1,27 | — | — |
| | `Whisper-large-v3` | 14,08% | 5,63 | — | — |
| | `hybrid_align_splice` | 8,83% | 4,20 | 882 / 4422 (19,9%) · spliced 774 | 5 |

---

## 5. Ví Dụ Định Tính (Thắng Điển Hình & Giới Hạn)

### Ca cải thiện tiêu biểu
1. **`GigaSpeech2 vi` (`e0_gigaspeech2_vi_23-65`, `-16` lỗi EN):**
   - `REF`: *...HUẤN LUYỆN VIÊN ERIK TEN HAG ĐANG THIẾU TÔN TRỌNG CRISTIANO RONALDO... MU TRƯỚC MANCHESTER CITY Ở VÒNG ĐẤU PREMIER LEAGUE...*
   - `PRE`: *cựu doanh thủ **roi kin** ... **ê rích tân hắc** ... **cờ rê tản đô** ... **man chét tơ xi ti** ... **cờ rim níc**...*
   - `HYB`: *cựu doanh thủ **roy keane** ... **eric ten hag** ... **cristiano ronaldo** ... **manchester city** ... **premier league**...*
2. **`GigaSpeech2 vi` (`e0_gigaspeech2_vi_1-30`, `-15` lỗi EN):**
   - `PRE`: *...tổng thống **u cờ rai na vô lô đi mia cho len ski**...*
   - `HYB`: *...tổng thống **ukraine volodymyr zelensky**...*
3. **`FLEURS vi` (`e0_fleurs_vi_16175998870840673509.wav`, `-4` lỗi EN):**
   - `PRE`: *...thị trấn **sinh ra** ... **lawyeron***
   - `HYB`: *...thị trấn **sintra** ... **lord byron***
4. **`VietMed` (`e0_vietmed_utt_id_test_000571`, `-5` lỗi EN):**
   - `PRE`: *cần phải làm một cái **im len** nè ... răng trên cái **im lan***
   - `HYB`: *cần phải làm một cái **implant** này ... răng trên **implant***

### Ca hồi quy / nhiễu nhãn nguồn
1. **Nhiễu từ Whisper trên 8 kHz (`VietMed` `e0_vietmed_utt_id_test_002756`):** VietNote gốc nghe đúng `"natri clorua"`, còn Whisper nghe thành `"đá trị calorua"`; do `calorua` là token `en_like`, `align_splice` ghi đè thành `"đá trị calorua"`.
2. **Lỗi chính tả sẵn trong nhãn gốc YouTube (`GigaSpeech2 vi` `e0_gigaspeech2_vi_13-65`):** Nhãn gốc GigaSpeech2 ghi sai thành `"CD GROUP ... EDJSON MOBO SALE"`, trong khi `HYB` nhận đúng `"citigroup ... exxonmobil shell"` nhưng bị bộ chấm đếm là `+3` lỗi EN.

---

## 6. Tốc Độ (RTF) & Truy Xuất Nguồn Gốc

| Bộ dữ liệu | `manifest_sha256` | RTF `vietnote_pretrained` (CPU 4T) | RTF `ve02_ep1_avg_wise065` (CPU 4T) | RTF `Whisper-large-v3` (RTX 3050 int8) |
| --- | --- | ---: | ---: | ---: |
| `fleurs_vi` (857 câu, 3,004h) | `b266dddaa3e84d15` | 0,0577 | 0,0609 | 0,1210 |
| `vietmed` (3.437 câu, 6,022h) | `3c8a39c56c8a9250` | 0,0600 | 0,0639 | 0,1954 |
| `gigaspeech2_vi` (4.422 câu, 11,024h) | `af29e5f9d63d6133` | 0,0688 | 0,0590 | 0,1781 |

Artifact & mã nguồn:
- Báo cáo JSON đầy đủ: [`hf_compare_report.json`](file:///d:/code/ZAIC/gipbench/data/work/vietnote/benchmarks/hf_compare/hf_compare_report.json)
- Tách manifest & kiểm tra audio: [`prepare_hf_compare_manifests.py`](file:///d:/code/ZAIC/gipbench/scripts/experiments/prepare_hf_compare_manifests.py)
- Bộ giải mã offline resumable: [`decode_vietnote_offline.py`](file:///d:/code/ZAIC/gipbench/scripts/experiments/decode_vietnote_offline.py)
- Bộ đánh giá nghiên cứu: [`eval_hf_three_sets.py`](file:///d:/code/ZAIC/gipbench/scripts/experiments/eval_hf_three_sets.py)
