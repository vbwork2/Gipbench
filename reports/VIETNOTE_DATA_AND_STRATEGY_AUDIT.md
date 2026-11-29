# Kiểm toán Toàn diện Dữ liệu Huấn luyện và Thực thi Chiến lược — GipBench / VietNote-Zipformer-78M

- **Repository**: https://github.com/vbwork2/Gipbench
- **Nhánh kiểm tra**: `feature/zip-ft` · **Commit**: `0d7df7d510d83306069d171798ca765c6ed80a2b`
- **Mô hình nghiên cứu chính**: `Kaisye/VietNote-Zipformer-78M-Streaming` (HF revision `69eec0a86fef25639996813d3e10fbe656659650`, 77,686,775 tham số float, BPE 6,144, causal streaming Zipformer2 RNN-T, không CTC)
- **Phạm vi**: Kiểm toán chỉ đọc dựa trên mã nguồn, cấu hình, manifest, bundle Kaggle, log huấn luyện, checkpoint PyTorch và kết quả đánh giá hiện hữu trên đĩa. Không sửa code, không đổi nhánh, không chạy huấn luyện mới.

---

## A. Phán quyết Tổng quan (Executive Verdict)

| Câu hỏi cốt lõi | Phán quyết ngắn gọn | Bằng chứng quyết định |
|---|---|---|
| **1. Kho dữ liệu huấn luyện hiện tại có đủ không?** | **KHÔNG đủ cho thích nghi CS trên Kaggle; CHỈ đủ một phần ở mức thăm dò cục bộ.** | Trên Kaggle: **0.000h** CS thật có nhãn chuẩn (chỉ có 0.115h DataHive tự gán nhãn ồn). Cục bộ có **9.962h** CS thật (`vimedcss_cs@v1` 5.952h + `vss_cs@v5` 4.010h), nhưng thiếu quyền chuyển cloud, thiếu hoàn toàn tiếng Anh giọng Việt (**0.000h**) và thiếu `dev/dev_v2_cs@1` độc lập. |
| **2. Dữ liệu thiếu quan trọng nhất là gì?** | **CS nội câu đa miền có quyền rõ + Dev CS độc lập + Hội thoại VI dài (>20s) + Tiếng Anh giọng Việt.** | `vimedcss_cs@v1` 100% y khoa; `vss_cs@v5` 81.3% domain `other`; `dev/dev_v2_vi@1` có 59.6% giờ là clip >20s trong khi VIVOS/VSS/CV không có clip >20s; `L2-ARCTIC` chưa tải; `dev_v2_cs@1` mới có 72/1,500 ứng viên y khoa chưa duyệt. |
| **3. Thực tế đã upload gì lên Kaggle?** | **Chỉ 4 nguồn CC-BY-4.0 / CC0-1.0 thuần VI đọc, EN đọc và 0.485h hội thoại tự gán nhãn.** | Đã gửi 14 lượt (10 đồng bộ xong, 4 lỗi/từ chối); gói V02 163 câu VSS mới đóng gói cục bộ, chưa upload. **0.000h** ViMedCSS, **0.000h** VSS CS, **0.000h** VIVOS, **0.000h** TTS, **0.000h** `distill@v6` từng lên Kaggle. |
| **4. Mô hình thực tế đã tiêu thụ gì khi fine-tune (`VE01`)?** | **65.7% tiếng Việt đọc + 24.2% tiếng Anh audiobook + 7.7% hội thoại VI tự gán nhãn + chỉ 2.4% pseudo-CS ồn.** | Ở epoch 1 được chọn (`selected.pt`, 131 bước, **4.781h** tiếp xúc): `fleurs_vi` 2.468h (51.62%), `librispeech_en` 1.156h (24.17%), `cv_other` 0.673h (14.07%), `datahive_vi` thuần VI 0.370h (7.74%), `datahive_vi` có `<en>` **0.115h (2.41%, 68 câu, do chính VietNote tự gán nhãn)**. |
| **5. Chiến lược nào thực sự đã được kiểm thử trên VietNote?** | **Chỉ 3/30 chiến lược: Full FT cơ bản, So sánh LR (`0.0045` vs `0.0015`), và Lọc thời lượng (`20s` vs `45s`).** | Mọi chiến lược cốt lõi khác (Real CS, Replay ratio, Confusables, Rare-word, Accented EN, Mining, Distill độc lập, TTS, Freezing, Decoder+Joiner FT, bỏ `warm_step=2000`, Checkpoint avg, REA/Mechanistic trên VietNote, WiSE-FT) **chưa từng chạy trên VietNote** (mức 0–2). |
| **6. Kết quả nào có giá trị khoa học?** | **V01 parity, V02A LR stability, T4 200s memory, và việc VE01 gây tụt VI WER trên `dev_v2_vi_strat300` là vững; mọi kết luận về hiệu quả CS đều KHÔNG hợp lệ.** | `VE01` làm xấu VI WER trên tập độc lập (`+0.69 pp`, CI `[+0.42, +0.98]` FP32) và tăng ảo giác Latin (`0.67% → 3.00%`). Nhưng `VE01` **không phải thí nghiệm thích nghi CS**, còn Recall Anh tụt trên `authorized_dev` (`81.8% → 45.5%`) là lỗi đo lường do 11 câu LibriSpeech bọc toàn câu làm 1 span. |

---

## B. Kiểm kê Bộ dữ liệu (Dataset Inventory — Mục 2)

> **Quy tắc chống đếm trùng**: Tổng cục bộ duy nhất (non-eval) trên đĩa hiện là **47.453 giờ** (`44.972h` trong 13 manifest khử trùng toàn cục theo `audio_sha256` + `2.388h` `code_switch_OM` parquet + `0.093h` TTS pilots; không tính `1.428h` 3 cuộc DataHive giữ riêng cho dev và các bộ bench/dev khóa). Các release dẫn xuất trùng audio (`confusable_train@v3`, `vietnote_vimedcss_cs@v1`, `v02/tiny_163`, `fleurs@v1`, `librispeech@v1`, `cv_other_curated`) **không** được cộng thêm giờ duy nhất.

| Nguồn & Phiên bản | Mục đích gốc | Ngôn ngữ & Loại giọng | Transcript gốc & Label provenance | Câu duy nhất / Giờ duy nhất | Speaker / Nguồn | Domain & Thời lượng (P50/P90/Max, >20s) | Tần suất span Anh | Quyền & Giấy phép | Đủ chuẩn Local / Kaggle | Audit chất lượng & rò rỉ | Đã dùng train? |
|---|---|---|---|---:|---:|---|---|---|---:|---|---|
| **ViMedCSS** (`pool/vimedcss_train@v4`) | CS y khoa YouTube | VI + CS thật; tự nhiên/giảng giải | Có; `human` (gốc ViMedCSS) | 3,867 / **7.527h** *(bỏ 1 dòng trùng nội bộ)* | 1,204 video YT | `medical` 100%; 7.0/11.0/24.0s (4 câu >20s = 0.024h) | 3,035 câu CS (78.5%), 4,748 span | CC-BY-4.0 card, thiếu quyền YT gốc | **Local** (nghiên cứu) / **Không** Kaggle | Spot 150 câu (med VN WER 4.91%, 0 audio fail); **Clean** (audio_sha + acoustic) | Chưa (chỉ 1 clip 3s smoke GPU) |
| **ViMedCSS CS dẫn xuất** (`pool/vietnote_vimedcss_cs@v1`) | Lọc CS y khoa cho VietNote | 100% nội câu CS thật | Có; kế thừa `vimedcss_train@v4` | *3,035 / 5.952h (con của @v4)* | *1,000 video YT* | `medical` 100%; 7.0/11.0/24.0s (3 câu >20s = 0.018h) | 4,748 span, 1,266 term, 1.76 từ/câu | Như `vimedcss_train@v4` | **Local** / **Không** Kaggle | Spot 150 câu (7 outlier >35%); **Clean** (không reserved terms) | **Chưa** |
| **VietSuperSpeech CS** (`pool/vss_cs@v5`) | Hội thoại/video đa miền | 100% nội câu CS thật | Không gốc; `pseudo:Zipformer-30M-RNNT-6000h` + lọc `Qwen3+FW` | 1,087 / **4.010h** | 241 video YT | `other` 884, `business` 58, `ent` 42, `tech` 31; 13.6/15.0/15.0s (0 >20s) | 1,537 span, 643 term, 1.54 từ/câu | MIT card; thiếu quyền bản ghi YT | **Local** / **Không** Kaggle | Cache Qwen 1,087 + FW 317 (pair WER 12.90%), 0 duyệt tay (trừ `v02/tiny_163`); **Clean** | Chưa (GipFormer E3 có dùng bản cũ; VietNote chưa) |
| **V02 Tiny 163** (`data/work/vietnote/v02/tiny/train.jsonl`) | Cổng V02 VietNote | *Tập con 100% trùng `vss_cs@v5`* | Đã nghe duyệt người (`listen_A_reviewed.csv`) | *163 / 0.601h (con của vss_cs@v5)* | *100 video* | `other` 130, `business` 9, `tech` 7; 13.8/15.0/15.0s | 299 span, 191 term, 2.06 từ/câu | Như `vss_cs@v5` | **Local** / **Không** Kaggle | 163/163 đã nghe duyệt; **Clean** | **Đã train cục bộ** (`v02/tiny`: 489 bước) |
| **Distill VSS** (`pool/distill@v6`) | Distillation VI thuần | Thuần VI hội thoại/video | Không gốc; `distill:gip15` (greedy=beam) | 1,394 / **5.018h** | 93 video YT | `other` 1,236, `daily` 41, `ent` 38; 13.1/14.9/15.0s (0 >20s) | **0 span** (0.0%) | Như `vss_cs@v5` | **Local** / **Không** Kaggle | Không kiểm trên VietNote; **Clean** (đã tách dev_interim) | Chưa trên VietNote |
| **VIVOS train** (`pool/vivos_train@v3`) | Đọc VI chuẩn | Thuần VI giọng đọc | Có; `human:vivos_train` | 10,555 / **13.956h** | 42 speaker | `read` 100%; 4.03/8.12/17.12s (0 >20s) | **0 span** | CC-BY-NC-SA-4.0 | **Local** (NC) / **Không** Kaggle | Spot 150 câu (med VN WER 0.00%); **Clean** | Chưa trên VietNote (đã dùng ở GipFormer X0) |
| **Confusable VIVOS** (`pool/confusable_train@v3`) | Trọng số từ dễ nhầm | *100% trùng audio `vivos_train@v3`* | Có; `human:vivos_train` | *586 / 0.865h (trùng 100% VIVOS)* | *42 speaker* | `confusable` (đọc VI); 4.56/8.81/14.28s | **0 span** | CC-BY-NC-SA-4.0 | **Local** / **Không** Kaggle | Không phải confusable CS thật; **Clean** | **Chưa** |
| **Common Voice VI** (`pool/cv_other@v3` & `curated`) | Replay đọc VI | Thuần VI đọc prompt chưa vote | Có prompt; `human_prompt:cv27` | 859 / **1.035h** *(curated: 615 / 0.747h)* | 170 spk *(142 curated)* | `read` 100%; 4.07/6.23/13.72s (0 >20s) | **0 span** | CC0-1.0 | **Có** cả Local & Kaggle | Lọc 100% bằng VN+Gip15 (loại 244: 42 leak, 199 bất đồng >35%); 0 duyệt tay | **Đã train Kaggle** (`tiny-diag`, `diag-ft`, `VE01`) |
| **FLEURS VI** (`pool/vietnote_fleurs_vi@v2`) | Đọc đa vùng VI | Thuần VI đọc *(có tên riêng/loanword)* | Có; `human:upstream_read_prompt` | 2,951 / **8.918h** *(v1 0.313h là tập con)* | 0 spk ID / 1,461 prompt | `read` 100%; 10.38/15.60/42.18s (**58 câu >20s = 0.379h**) | 0 thẻ `<en>` gốc *(1,438 câu `auto_tag` có từ vay/tên)* | CC-BY-4.0 | **Có** cả Local & Kaggle | Spot 150 câu (med VN WER 1.75%, 3 outlier); **Clean**; *trùng pretraining VietNote* | **Đã train Kaggle** (`pilot`, `memory`, `tiny-diag`, `diag-ft`, `VE01`) |
| **LibriSpeech EN** (`pool/vietnote_librispeech_en@v2`) | Đối chứng EN bản ngữ | 100% EN bản ngữ đọc sách | Có; `human:upstream_aligned_audiobook` | 713 / **2.595h** *(v1 0.376h là tập con)* | 12 spk / 23 chương | `read` 100%; 14.14/15.85/17.21s (0 >20s) | Pure EN (không phải CS) | CC-BY-4.0 | **Có** cả Local & Kaggle | Spot 100 câu (med VN WER 0.00%); **Clean** | **Đã train Kaggle** (`tiny-diag`, `diag-ft`, `VE01`) |
| **DataHive VI (train)** (`datahive_train_curated.jsonl`) | Hội thoại VI tự nhiên | Hội thoại VI + ít CS tự phát | **Không có gốc**; `pseudo:vietnote78+gip15_agreed` | 5 cuộc thô **2.024h** → 826 VAD (1.040h) → **315 / 0.485h** | 10 kênh / 5 cuộc | `games` 151, `mixed` 95, `biz_fin` 69; 4.31/10.90/23.49s (8 câu >20s = 0.049h) | **68 câu (0.115h)**, 98 span, 65 term *(tự gán nhãn ồn)* | CC-BY-4.0 (có consent huấn luyện AI) | **Có** cả Local & Kaggle | Lọc tự động `pair_wer <= 0.20`, FW=0, **0 duyệt tay**; **Clean** | **Đã train Kaggle** (duy nhất ở `VE01`) |
| **DataHive VI (dev holdout)** | Dev hội thoại giữ riêng | Hội thoại VI tự nhiên | Không có gốc (18 đoạn phiếu nghe) | 3 cuộc thô **1.428h** | 6 kênh / 3 cuộc | Giữ riêng cho dev, **cấm train** | Chưa phiên âm duyệt | CC-BY-4.0 | **Không train** | Acoustic 0 khớp trên 18 đoạn; 0 duyệt tay | Không |
| **`code_switch_OM` pilot** (`train-00000.parquet`) | CS thực tế YouTube | 100% CS Việt–Anh tự nhiên | Có (`agree_3` 696, `merge_deepseek` 266, `merge_glm` 36) | 1,000 / **2.388h** *(full repo ~29.1 GB chưa tải)* | 51 video / 45 kênh YT | Marketing, CEO, IELTS, tech, podcast; 8.53/10.28/14.36s (0 >20s) | 1,000 câu, 640 `target_words` | **Chưa rõ** (`unresolved`) | **Bị chặn** (cách ly) | Chưa qua clean_pool / acoustic audit | Không |
| **VietSpeech pilot** | Social đa vùng VI | Thuần VI xã hội (0% CS gắn thẻ) | Có; `upstream_unverified` | 250 / **0.267h** *(full repo ~130.5 GB)* | 0 spk ID / 250 dòng | `social_multi_accent`; 3.50/6.19/7.97s | 0 gốc *(17 `auto_tag`)* | Apache-2.0 card (chưa rõ nguồn thu) | **Bị chặn** (cách ly) | Thiếu speaker ID & nguồn thu | Không |
| **viVoice pilot** | YouTube đa kênh | VI (gồm kênh sách nói `@VoizFM`, `@FonosVietnam`) | Có; `upstream_youtube_unverified` | 194 / **0.225h** *(full repo ~168.6 GB)* | 0 spk ID / 87 kênh | `youtube_multi_channel`; 3.41/8.11/14.76s | 0 gốc *(40 `auto_tag`)* | CC-BY-NC-SA-4.0 (gated) | **Bị chặn** (cách ly) | Chưa tách đọc vs tự nhiên & quyền kênh | Không |
| **LSVSC pilot** | Phát thanh/đọc/tin | VI chủ yếu giọng đọc/tin tức | Có; `human:upstream_lsvsc_mirror` | 120 / **0.204h** *(119 queued)* | 0 spk ID | `broadcast_mixed`; 6.01/10.27/12.74s | 0 gốc *(4 `auto_tag`)* | CC-BY-4.0 mirror | **Bị chặn** (cách ly) | 1 câu bị lọc trùng benchmark; 0 duyệt tay | Không |
| **ZeroSpeech pilot** | TTS hội thoại ngoài | **Tổng hợp** từ ZeroTTS trên text BlossomsAI | Có; `synthetic:zerotts_conditioning_text` | 235 / **0.732h** | 0 spk/voice ID trong manifest | `conversational_text`; 9.92/20.88/31.04s (**26 >20s**) | 0 thẻ gốc *(171 `auto_tag` = 0.540h, 398 span)* | CC-BY-NC-4.0; **license text nguồn BlossomsAI chưa rõ** | **Bị chặn** (cách ly) | Acoustic 0 khớp; 0 đánh giá phát âm/nghe | Không |
| **ZeroTTS / VieNeu / eSpeak pilots** | TTS nội bộ (`catalog/train-v1`) | **Tổng hợp** CS mẫu ngắn | Kịch bản `tts_script.jsonl` | 12 (**0.0077h**) + 12 (**0.0074h**) + 120 (**0.0774h**) | 1 voice / 1 preset / 3 giọng eSpeak | Đa miền (41 term); 1.45–4.34s | 100% có `<en>` | MIT / Apache-2.0 / GPL | **Chưa phát hành** | ASR triage giữ 4/12 ZeroTTS, 3/12 VieNeu, 1/120 eSpeak; **0/24 nghe mù** | Không |
| **L2-ARCTIC / CV EN / CanVEC / VietPrism / ViMD** | EN giọng Việt / EN / CS / VI | — | — | **0.000h train tải về** *(ViMD valid đang nằm trong `dev_v2_vi@1` 9.060h)* | — | — | — | Form/Gated/Author approval/NC-ND | **Chặn/Chưa tải** | VietPrism chờ tác giả; L2-ARCTIC chờ form; ViMD CC-BY-NC-ND | Không |

---

## C. Kiểm toán Năng lực & Ma trận Độ phủ Dữ liệu (Mục 3 & 4)

### 1. Kiểm toán 6 năng lực dữ liệu cốt lõi (Mục 3A–3F)

- **3A. Genuine intra-sentence CS**: Sau khi loại bỏ hoàn toàn tiếng Anh thuần (`librispeech_en@v2` 2.595h, `vimedcss` 16 câu pure EN = 0.025h), tổng CS nội câu thật trong kho chỉ nằm ở **2 nguồn cục bộ đã đăng ký (`9.962h`)** và **1 pilot cách ly (`2.388h`)**:
  - `pool/vietnote_vimedcss_cs@v1` (**5.952h**, 3,035 câu, 4,748 span = 4,482 đơn từ + 266 cụm đa từ, 1,266 thuật ngữ, TB 1.76 từ Anh/câu, vị trí giữa 94.7% / đầu 5.1% / cuối 0.2%) — **100% y khoa**.
  - `pool/vss_cs@v5` (**4.010h**, 1,087 câu, 1,537 span = 1,412 đơn từ + 125 cụm đa từ, 643 thuật ngữ, TB 1.54 từ Anh/câu, giữa 93.6% / cuối 4.9% / đầu 1.6%) — **81.3% nhãn domain `other`**.
  - `pilot/code_switch_OM` (**2.388h**, 1,000 câu, 51 video/45 kênh, 640 `target_words`, nhãn đối chiếu 3 mô hình) — giàu ngữ cảnh marketing, công việc, phỏng vấn, nhưng đang cách ly.
  - Nguồn duy nhất lên Kaggle có CS là `datahive_train_curated` (**0.115h**, 68 câu, 98 span, 65 thuật ngữ) — **tự gán nhãn bởi chính model đích (`VietNote-78M`) nên rất ồn**.
- **3B. Vietnamese retention & Lệch thời lượng/domain (X0 vs VE01)**:
  - Tập giữ tiếng Việt độc lập `dev/dev_v2_vi@1` (9.060h, 1,691 câu ViMD tự nhiên, 1,219 speaker) có phân bố **rất dài**: P50 = **19.47s**, P90 = **28.05s**, **780 câu >20s (59.6% tổng giờ)**.
  - Kho VI hiện có bị **lệch nghiêm trọng sang giọng đọc ngắn**: VIVOS (`13.956h`, P50=4.03s, 0 câu >20s, trùng pretraining VietNote), CV_other (`0.747h`, P50=4.14s, 0 câu >20s), FLEURS (`8.918h`, P50=10.38s, chỉ 58 câu >20s = 0.379h, không speaker ID, trùng pretraining VietNote). Hội thoại tự nhiên >20s khả dụng chỉ có **8 câu (0.049h)** từ DataHive curated!
  - **Đối chiếu cơ chế suy giảm**: Ở **GipFormer X0** (train VIVOS đọc ngắn + `phone_sim`), WER trên `dev_v2_vi@1` tăng `+4.07` đến `+4.83 pp` chủ yếu do **Deletion tăng vọt (+6.33 pp)** từ `<10s` (`+1.42`) đến `≥25s` (`+5.41`). Ngược lại, ở **VietNote VE01** (`dev_v2_vi_strat300`, `offline_fp32`), WER tăng `+0.69 pp` (`9.58% → 10.26%`) chủ yếu do **Substitution (+73 lỗi) và Insertion (+44 lỗi)**, trong khi Deletion trên `>20s` lại giảm nhẹ (`222 → 205`).
- **3C. Tiếng Anh giọng Việt (Vietnamese-accented English)**:
  - **0.000h** tập tiếng Anh giọng Việt tách biệt (`L2-ARCTIC` chưa tải).
  - Tiếng Anh nhúng trong câu Việt (nhiều khả năng mang phát âm Việt nhưng chưa gắn nhãn mức độ accent) chỉ tồn tại trong `vimedcss_cs@v1` (5.952h) + `vss_cs@v5` (4.010h) + `code_switch_OM` (2.388h). Tiếng Anh thuần do người Việt nói trong `vimedcss_train@v4` chỉ có **16 câu (0.025h)**. Toàn bộ 2.595h tiếng Anh trên Kaggle là **native EN audiobook (`LibriSpeech`)**.
- **3D. Từ vựng khó & Phân mảnh BPE (chỉ đo trên pool/catalog train-eligible, không chạm benchmark khóa)**:
  - `catalog/train-v1` (727 thuật ngữ: 417 `unk`, 147 `medical`, 40 `business`, 36 `entertainment`, 29 `tech`, 23 `daily`, 17 `edu`, 15 `finance`, 3 `pubadmin`): BPE VietNote (6,144) phân mảnh **TB 2.40 piece** (P50=2, P90=4, max=7, **78.1% ≥2 piece**, 0 UNK) — đỡ phân mảnh hơn GipFormer (2,000: TB 4.73, P90=7).
  - Tuy nhiên thuật ngữ y khoa trong `vimedcss_cs@v1` (1,265 term sau `vnasr.normalize_text`) vẫn phân mảnh nặng (**TB 3.91 piece, P50=3, P90=6, max=29**, 0 UNK) và **79.9% (1,011/1,265)** chỉ xuất hiện ≤4 lần (714 xuất hiện 1 lần). Trong `vss_cs@v5`, **87.9% (565/643)** xuất hiện ≤4 lần. `confusables.tsv` mới có 19 cặp; miền `tech` (0.20h), `finance` (0.10h), `edu` (0.11h), `pubadmin` (0.02h) gần như trống.
- **3E. Dữ liệu tổng hợp (Synthetic speech)**: Đã có pipeline chạy được (`ZeroTTS`, `VieNeu-TTS`, `eSpeak`), 269 kịch bản từ `catalog/train-v1`, nhưng **dữ liệu dùng được cho train = 0.000h**. `ZeroSpeech` (0.732h, trong đó 0.540h có span Anh theo `auto_tag`) thiếu thông tin voice và chưa rõ bản quyền text BlossomsAI. `ZeroTTS` (12 câu) và `VieNeu` (12 câu) có VietNote CS-WER **58.82%**, Recall Anh **40.0% / 33.3%**, **0/24 câu được người nghe duyệt**.
- **3F. Teacher-generated supervision**: DataHive curated (`0.485h`, dùng trong VE01) lấy **chính student `VietNote-78M` làm nhãn chính (`text = hyp_vn`)** lọc bằng đồng thuận với `Gip15` (`pair_wer <= 0.20`), `fw_large_v3_spot_checked = 0`, `human_reviewed = 0`, không xử lý riêng span Anh → **đã trực tiếp đưa pseudo-label sai của student vào train** (ví dụ `sharkking`, `khoking`, `spaela`, `ling`, `votte`). `vss_cs@v5` (`4.010h`, Qwen3+FW) và `distill@v6` (`5.018h`, Gip15 thuần VI) chưa hề được dùng để train VietNote.

### 2. Ma trận Độ phủ Dữ liệu Độc quyền (Authoritative Coverage Matrix — Mục 4)

> **Lưu ý chồng lấn (không cộng tổng ngang)**: `Rare English terms` và `Named entities` nằm **bên trong** `Real intra-sentence CS`; `vss_cs@v5` (4.010h) thuộc cả `Real intra-sentence CS` và `Teacher-distilled`; `datahive_train_curated` (`<en>` 0.115h + thuần VI 0.370h) cũng nằm trong `Teacher-distilled`.

| Data category | Why it matters | Collected unique hours | Eligible local hours | Eligible Kaggle hours | Uploaded hours | Actually trained hours | Quality evidence | Coverage verdict | Missing data |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| **Real intra-sentence CS** | Dạy chuyển mã trong ngữ cảnh tiếng Việt thực tế | **12.350h** *(ViMedCSS CS 5.952h + VSS CS 4.010h + OM 2.388h; chưa tính 0.115h DH tự gán nhãn)* | **9.962h** *(5.952h y khoa + 4.010h đa miền; pending YT rights)* | **0.000h** *(chỉ có 0.115h DH tự gán nhãn ồn)* | **0.115h** *(chỉ DH pseudo-CS)* | **0.115h** *(VE01 ep1; 0.348h sau 3 ep)* | ViMedCSS: spot 150 câu (med VN WER 4.91%); VSS: 163/1,087 nghe duyệt; DH: 0 duyệt tay, nhiều rác | **Available but not eligible** *(Kaggle)* / **Available but not used** *(Local)* | Quyền chuyển cloud cho VSS/ViMedCSS/OM; CS đa miền sạch (`tech`, `finance`, `edu`, `pubadmin`) |
| **Natural Vietnamese** | Giữ năng lực hội thoại tự nhiên đa vùng & câu dài (`dev_v2_vi`) | **7.738h** *(distill@v6 5.018h + DH 5 call 2.024h + pilots 0.696h)* | **5.388h** *(distill@v6 5.018h + DH curated VI 0.370h)* | **0.370h** *(DH curated VI-only)* | **0.370h** | **0.370h** *(VE01 ep1; 1.120h sau 3 ep)* | `distill@v6`: nhãn Gip15 chưa duyệt; DH: lọc pair WER ≤0.20, chỉ 8 câu >20s (0.049h) | **Available but insufficient** | Hội thoại tự nhiên nhiều vùng miền và nhiều clip dài >20s |
| **Read Vietnamese** | Replay ổn định âm học tiếng Việt | **23.909h** *(VIVOS 13.956h + FLEURS v2 8.918h + CV_other 1.035h)* | **23.621h** *(gồm VIVOS NC-SA)* | **9.665h** *(FLEURS 8.918h + CV_curated 0.747h)* | **3.117h** *(VE01; hoặc ít hơn ở pilots)* | **3.140h** *(VE01 ep1; 9.404h sau 3 ep)* | Acoustic + leak clean; spot 150 câu FLEURS/VIVOS WER 0–1.75%; **trùng pretraining VietNote** | **Sufficient for exploratory training** | Chỉ cần bổ sung nếu tách khỏi nguồn pretraining |
| **Vietnamese-accented English** | Giải quyết phát âm Anh kiểu Việt (mục tiêu chính) | **0.000h** *(độc lập; phần nhúng nằm trong Real CS)* | **0.000h** | **0.000h** | **0.000h** | **0.000h** | `L2-ARCTIC` chưa tải (bị chặn form/gated) | **Missing** | `L2-ARCTIC` Việt-L1 và từ vựng Anh đọc giọng Việt |
| **Native English** | Đối chứng âm học EN bản ngữ (ablation) | **2.595h** (`librispeech_en@v2`) | **2.595h** | **2.595h** | **1.151h** *(VE01)* | **1.156h** *(VE01 ep1; 3.462h sau 3 ep)* | Acoustic + leak clean; spot 100 câu VN WER 0.00% | **Sufficient for exploratory training** | Không khuyến nghị tỷ lệ cao khi không ghép CS (gây trôi sang EN) |
| **Rare English terms** | Cải thiện recall từ hiếm/chuyên ngành phân mảnh cao | *Nằm trong Real CS: 1,011 term ≤4 lần (ViMedCSS) + 565 (VSS)* | *Chồng lấn Real CS local* | **0.000h** *(chỉ 62 term ồn trong DH)* | *Chỉ DH ồn* | *62 term DH ồn (240 lượt/3 ep)* | 79.9% term ViMedCSS & 87.9% term VSS xuất hiện ≤4 lần; BPE mean 3.91 (y khoa) | **Available but not used** | Thuật ngữ hiếm ngoài y khoa đã duyệt nhãn |
| **Named entities** | Khắc phục lỗi tên riêng/thương hiệu | *Chồng lấn VSS/ViMedCSS/FLEURS (`en_names.tsv` 162 mục)* | *Chồng lấn Real CS local* | **0.000h** *(nguồn chuyên biệt)* | *Không tách riêng* | *Không tách riêng* | Không có release chuyên biệt hay audit tên riêng cho VietNote | **Available but insufficient** | Nguồn tên riêng/sản phẩm người Việt đọc có kiểm nhãn |
| **Confusable examples** | Giảm thay thế từ Anh–Việt đồng âm/gần âm | **0.000h CS** *(0.865h `confusable_train@v3` là 100% audio VIVOS thuần VI)* | *0.865h trùng VIVOS* | **0.000h** | **0.000h** | **0.000h** | Chỉ 19 cặp trong `confusables.tsv`; pool v3 không chứa CS | **Available but not used** *(và sai bản chất)* | Bộ audio chứa cặp từ CS dễ nhầm Việt–Anh thật |
| **External synthetic CS** | Bổ sung phủ từ vựng dài không cần thu âm | **0.732h** (`ZeroSpeech` 235 câu; **0.540h** auto-tagged CS) | **0.000h** *(cách ly)* | **0.000h** | **0.000h** | **0.000h** | 0 khớp acoustic; thiếu voice diversity; **0 duyệt phát âm**; bản quyền text BlossomsAI chưa rõ | **Available but not eligible** | Xác minh bản quyền text nguồn + kiểm phát âm + lọc chất lượng |
| **Custom-generated TTS** | Tạo CS theo `catalog/train-v1` (giọng Việt) | **0.093h** *(ZeroTTS 0.008h + VieNeu 0.007h + eSpeak 0.077h)* | **0.000h** | **0.000h** | **0.000h** | **0.000h** | VietNote CS-WER 58.82% (ZeroTTS/VieNeu); lọc tự động giữ 4/12 & 3/12; **0/24 nghe mù** | **Available but insufficient** | Duyệt mù 24 mẫu pilot trước khi quyết định sinh quy mô 1–2h |
| **Teacher-distilled data** | Tận dụng audio thô không nhãn | **9.513h** *(distill@v6 5.018h + vss_cs 4.010h + DH curated 0.485h)* | **9.513h** *(gồm DH)* | **0.485h** *(DH)* | **0.485h** *(DH)* | **0.485h** *(VE01 ep1)* | DH dùng chính student VietNote làm teacher (ồn, 0 FW, 0 human); `distill@v6` chỉ có VI | **Available but insufficient** | Teacher mạnh độc lập (Qwen3+FW) trên dữ liệu hội thoại có CS đã duyệt mẫu |
| **Mechanism-guided hard examples** | Tập trung mẫu lỗi Joiner/near-miss | **0.000h** cho VietNote *(365 span khóa thuộc Gip15)* | **0.000h** | **0.000h** | **0.000h** | **0.000h** | Chưa chạy chẩn đoán cơ chế nào trên VietNote-78M | **Missing** | Bộ instrumentation logit/rank trên VietNote + pool train sạch |

---

## D. Vòng đời Dữ liệu Thực tế: Local → Kaggle → Model Update (Mục 1 & 12D)

```mermaid
flowchart TD
  R["1. Nguồn thô & Tải về<br/>~47.45h duy nhất non-eval"] --> V["2. Kiểm tra & Tuyển lọc<br/>clean_pool (SHA/acoustic) + auto_curate"]
  V -->|"30.51h Local-only (ViMedCSS, VSS, Distill, VIVOS)<br/>3.91h Cách ly (OM, VS, VV, LSVSC, ZeroSpeech)"| B1["Khóa chuyển Cloud<br/>(0h Real CS chuẩn lên Kaggle)"]
  V -->|"12.75h CC-BY-4.0 / CC0-1.0<br/>(FLEURS v2, CV curated, LibriSpeech v2, DH curated)"| K["3. Đóng gói Kaggle (bundle.py)<br/>VE01 lấy thẳng 4.753h (1,950 câu)<br/>Bỏ qua curate.py & mix_cuts.py"]
  K -->|"ZIP SHA256 + train.jsonl khớp 100%"| L["4. Runtime CutSet & Lọc độ dài<br/>vietnote_logged_cli: 1.0-35.0s<br/>Giữ 1,949/1,950 câu (4.741h; loại 1 câu 42.18s)"]
  L --> S["5. Sampler & Augmentation ngầm<br/>DynamicBucketingSampler (max_duration=160s, 8 buckets)<br/>PerturbSpeed [0.9, 1.1] p=2/3 + SpecAugment mặc định"]
  S --> E["6. Thực tiêu thụ (VE01)<br/>Ep1: 131 bước = 4.781h (65.7% VI đọc, 24.2% EN, 7.7% VI conv, 2.4% DH CS)<br/>3 Ep: 393 bước = 14.333h (3 lượt/clip)"]
  E --> U["7. Cập nhật Mô hình<br/>Full FT 99.993% tham số, LR=0.0015, warm_step=2000<br/>simple_lm_proj dịch chuyển mạnh nhất (relL2=0.0204)"]
  U --> EV["8. Chọn & Đánh giá<br/>selected.pt = Ep1 (bỏ model_avg)<br/>Sherpa-ONNX (Win): VI WER +0.69 pp, CS-WER không ý nghĩa"]
```

<details>
<summary>Chi tiết 14 giai đoạn vòng đời dữ liệu thực tế (triển khai, đầu vào/ra, cấu hình, bằng chứng, sai khác)</summary>

| Giai đoạn | Triển khai thực tế (code) | Input → Output | Cấu hình / Sai khác thực tế |
|---|---|---|---|
| **1–2. Nguồn thô → Tải về** | `gipbench.dataset.ingest.*`, `vietnote.py` | HF/OpenSLR/Zenodo → `data/dl/*`, `data/work/vietnote/pilots/*` | Giữ ngân sách byte tải pilot; `code_switch_OM`, `VietSpeech`, `viVoice`, `LSVSC`, `ZeroSpeech` mới tải shard pilot. |
| **3. Nhãn gốc / Pseudo-label** | `vietnote_auto_curate.py` (`_build_local_teachers`) | 5 cuộc DataHive (2.024h) → 826 đoạn VAD (1.040h) → 315 đoạn (0.485h) | **Sai lệch**: `text = hyp_vn` (chính student `VietNote` gán nhãn), `fw_large_v3_spot_checked = 0` (WSL timeout/bỏ qua). |
| **4–5. Validation & Curation** | `clean_pool.py`, `vietnote_auto_curate.py` | `data/work/vietnote/curation/{audit_summary.json, *_curated.jsonl}` | Lọc trùng SHA256, dấu vân tay acoustic, `reserved_terms_v1.txt`, `pair_wer <= 0.20`; nhưng **0/315 DH và 0/615 CV được người duyệt**. |
| **6. Releases** | `register.py`, `configs/dataset/releases.yaml` | `data/releases/pool/*` | `vietnote_v03.yaml` vẫn trỏ `pool/vietnote_fleurs_vi@v1`, còn thực tế Kaggle dùng `@v2`. |
| **7–8. Mixture & Kaggle Bundle** | `model/execution/kaggle/bundle.py` (`expl_ft_inputs`, `diag_ft_inputs`, `tiny_diag_inputs`) | `train.jsonl` + `valid.jsonl` + `audio/*.flac` → `bundle.zip` | **Không gọi `mix_cuts.py` hay `curate.py`**. Ghi `target_share: 0.20` cho EN trong YAML nhưng `bundle.py` cắt cứng 1.151h → thực tế **24.17%**. |
| **9–10. Runtime CutSet & Lọc** | `icefall_diag.py`, `vietnote_logged_cli.py`, `finetune.py` | `cuts/{train,valid}.jsonl.gz` → `duration-filter.json` | Ghi đè giới hạn cứng `1–20s` của `finetune.py` thành `1–35s` (VE01) hoặc `1–45s` (`extended_45s`); ở VE01 loại 1 câu 42.18s. |
| **11–12. Sampling & Augmentation** | `vi_datamodule.py:257-324` | `DynamicBucketingSampler` + `OnTheFlyFeatures` | `--on-the-fly-feats 1` tự động chèn **`PerturbSpeed([0.9, 1.1], p=2/3)`** và **`SpecAugment`** mặc định bật (không ghi trong `vietnote_ve01_exploratory.yaml`). |
| **13. Actual Training Batches** | `LoggedBatches` trong `vietnote_logged_cli.py` | `exposure-epoch-{1,2,3}-*.jsonl` | Do `PerturbSpeed(0.9)`, `control_20s` vẫn đẩy **13 cut >20s** vào GPU; `icefall_diag.py` đếm nhầm `unique_recordings_seen` vì không bỏ `_sp*`. |
| **14–15. Model Update & Eval** | `finetune.py`, `icefall_diag.py`, `vietnote_ve01_eval.py` | `selected.pt` (ep1) → ONNX FP32/INT8 → `evaluation.json` | Cập nhật 99.993% tham số với **`warm_step=2000`**; `selected.pt` chỉ lưu `state["model"]` (không dùng `model_avg`). |

</details>

---

## E. Kiểm toán Kaggle & Thành phần Tiêu thụ Thực tế (Mục 5 & 6)

### 1. Tính toàn vẹn Bundle Local → Kaggle & Các sai lệch phát hiện
- Kiểm tra trực tiếp 7 lượt có `bundle.zip` và `output/train.jsonl` lưu cục bộ (`expl-ft`, 2×`diag-ft`, 2×`tiny-diag`, `icefall-memory`, `icefall-pilot-94a8`): **7/7 khớp chính xác 100% SHA256 của `bundle.zip` và khớp 100% thứ tự/ID câu giữa `bundle.zip/train.jsonl` và `output/train.jsonl`** (không mất file audio, không nhầm phiên bản release, không stale manifest).
- **4 lượt Kaggle thất bại** (`icefall-pilot-439a`, `5346`, `c1de`, `d442` và `tiny-diag-45a9`, `c061`) đều là lỗi hạ tầng sớm (thiếu wheel `onnxruntime`, giải nén bundle, hoặc mismatch `train.jsonl` ở bản đầu `tiny-diag`), đã được khắc phục ở các lượt kế tiếp. Gói **V02** (`gipbench-v02-e86021aba06caa64`, 163 câu VSS, `bundle.zip` 482.14 MB) chỉ mới đóng gói cục bộ, chưa từng chạy từ xa.
- **Sai lệch cấu hình vs runtime thực tế**:
  1. **Sai tỷ trọng hỗn hợp**: YAML VE01 đặt `target_share: 0.20` cho `librispeech_en`, nhưng thực tế mô hình tiêu thụ **24.17%** (`1.156h / 4.781h` ở ep1).
  2. **Augmentation ngầm**: `PerturbSpeed` làm biến tốc **65.7%** số cut ở VE01 (`3,845 / 5,847` cut; cụ thể `_sp0.9`: 1,972, `_sp1.1`: 1,873, gốc: 2,002), và trong `diag-ft control_20s` kéo **13 lượt cut vượt qua ngưỡng lọc 20s** (0.0764h).
  3. **Bug báo cáo `unique_recordings_seen`**: `icefall_diag.py` ghi `4,115` cho VE01 trong khi số bản ghi duy nhất thực tế là **1,949** (lặp đúng 3 lần/bản ghi qua 3 epoch).

### 2. So sánh Dữ liệu Đầu vào vs Tiêu thụ Thực tế (Measured Exposure)

| Thí nghiệm (Run ID) | Input (câu / giờ) | Sau lọc (câu / giờ) | Bước / Epoch | Tổng giờ tiêu thụ (unique / lặp) | Thành phần nguồn tiêu thụ (% giờ thực) | Thành phần ngôn ngữ (% giờ thực) | Phân bố dải thời lượng (`<10s` / `10–20s` / `>20s`) | CS tiêu thụ (lượt / span / term) |
|---|---:|---:|---:|---:|---|---|---|---|
| **VE01 — Epoch 1 (đã chọn)** (`gipbench-expl-ft-d477aaa0766addac`) | 1,950 / 4.753h | 1,949 / 4.741h *(loại 1 câu 42.18s)* | **131** / Ep 1 | **4.781h** *(1,949 rec, 1×/rec, 65.8% `_sp`)* | `fleurs_vi` **51.6%** · `libri_en` **24.2%** · `cv_other` **14.1%** · `datahive` **10.1%** | VI đọc **65.7%** · EN bản ngữ **24.2%** · VI conv pseudo **7.7%** · **CS pseudo-ồn 2.4%** (0.115h) | 37.1% / 56.6% / **6.3%** (46 lượt >20s = 0.301h) | 68 lượt / 98 span / 65 term *(tự gán nhãn)* |
| **VE01 — Tổng 3 Epoch** | 1,950 / 4.753h | 1,949 / 4.741h | **393** / 3 Ep | **14.333h** *(1,949 rec, 3×/rec, 65.8% `_sp`)* | `fleurs_vi` **51.6%** · `libri_en` **24.2%** · `cv_other` **14.1%** · `datahive` **10.2%** | VI đọc **65.6%** · EN bản ngữ **24.2%** · VI conv pseudo **7.8%** · **CS pseudo-ồn 2.4%** (0.348h) | 37.6% / 56.4% / **6.1%** (134 lượt >20s = 0.870h) | 204 lượt / 294 span *(240 rare ≤4)* / 65 term |
| **diag-ft `control_20s`** (`gipbench-diag-ft-7ba9aab6431ab46b`) | 615 / 1.727h | 580 / 1.501h *(loại 35 câu >20s)* | 171 / 3 Ep *(ep1: 57)* | **4.602h** *(ep1: 1.533h, 580 rec, 3×/rec)* | `fleurs_vi` **66.0%** · `libri_en` **18.1%** · `cv_other` **15.9%** | VI đọc **81.9%** · EN bản ngữ **18.1%** · **CS 0.0%** | 34.4% / 63.9% / **1.7%** *(13 lượt >20s do `_sp0.9`!)* | **0** / **0** / **0** |
| **diag-ft `extended_45s`** (`gipbench-diag-ft-feb9d119b2393aef`) | 615 / 1.727h | 615 / 1.727h *(giữ đủ 35 câu >20s)* | 203 / 3 Ep *(ep1: 67)* | **5.234h** *(ep1: 1.748h, 615 rec, 3×/rec)* | `fleurs_vi` **70.4%** · `libri_en` **15.6%** · `cv_other` **14.0%** | VI đọc **84.4%** · EN bản ngữ **15.6%** · **CS 0.0%** | 30.6% / 57.7% / **11.7%** *(91 lượt >20s = 0.611h)* | **0** / **0** / **0** |
| **tiny-diag Arm A & B** (`9428a945` / `21f9a9af`) | 163 / 0.531h | 163 / 0.531h *(8.1–16.0s)* | **489** / 3 pass | **1.593h** *(163 rec, 3×/rec, không `_sp`)* | `fleurs_vi` **68.2%** · `libri_en` **22.3%** · `cv_other` **9.5%** | VI đọc **77.7%** · EN bản ngữ **22.3%** · **CS 0.0%** | 100% trong dải 8.1–16.0s | **0** / **0** / **0** |
| **local `v02/tiny` (không hợp Cloud)** | 163 / 0.601h | 163 / 0.601h *(10–15s)* | **489** / 3 pass | **1.804h** *(163 rec, 3×/rec)* | `vss_cs` **100.0%** | **Real CS 100.0%** | 100% trong dải 10–15s | 489 lượt / 897 span / 191 term |

---

## F. Ma trận Thực thi Chiến lược Nghiên cứu (Mục 7)

> **Thang trạng thái**: `0 = Idea only` · `1 = Implemented` · `2 = Configured` · `3 = Executed` · `4 = Evaluated against a valid control` · `5 = Demonstrated measurable benefit`. **Không lấy kết quả GipFormer để tính cho VietNote.**

| Nhóm | Chiến lược | Mã / Cấu hình liên quan | Trạng thái **VietNote** | Trạng thái **GipFormer** | Bằng chứng & Kết luận khoa học |
|---|---|---|---:|---:|---|
| **Data** | Real CS adaptation | `vietnote_v03.yaml`, `e4_x3.yaml` | **0–2** *(chưa chạy thật)* | **3** (`e3_v1` trên dev nhiễm) | `local v02/tiny` chỉ là memorization 163 câu (`WER 7.19%→7.89%`, trượt). Chưa từng đánh giá Real CS adaptation trên VietNote. |
| **Data** | Vietnamese replay (tỷ lệ) | `vietnote_strategies.yaml` (`V04`), `e4_x0.yaml` | **0** *(V04 chưa chạy)* | **4** (`X0` fails ΔWER +4.07..+4.83) | `VE01` chỉ thử 1 hỗn hợp cố định không đối chứng tỷ lệ replay và làm tụt VI WER. |
| **Data** | Duration-balanced sampling | `vietnote_logged_cli.py`, `diag-ft` (`V04b`) | **4** *(mức kỹ thuật `diag-ft`)* | **0** | `diag-ft` `extended_45s` vs `control_20s`: cả hai gần như hòa tại Ep1 trên `authorized_dev` (`7.89%` vs `7.62%` FP32; `>20s` D=17 ở cả hai). Chưa kiểm với CS thật. |
| **Data** | Confusable examples | `pool/confusable_train@v3`, `V06` | **0** *(V06 chưa chạy)* | **1–2** *(pool trùng VIVOS)* | `confusable_train@v3` là 586 câu VIVOS thuần VI (0 CS); chưa từng đưa vào train VietNote. |
| **Data** | Rare-word targeting | `catalog/train-v1`, `mix_plan.py` | **0** | **1** | Chưa có cơ chế oversampling hay lọc từ hiếm chạy ở runtime VietNote. |
| **Data** | Accent adaptation (Việt-L1 EN) | `vietnote_sources.yaml` (`l2_arctic`), `V08` | **0** | **0** | `0.000h` dữ liệu Việt-L1 EN tải về. |
| **Data** | Hard-example mining | `vietnote_strategies.yaml` (`V05b`) | **0** | **1** *(phase 2/4 `fpt_*`)* | Chỉ mới khóa span cho GipFormer (`phase2_span_lock.jsonl`), chưa từng dùng để chọn dữ liệu train. |
| **Data** | Teacher distillation | `vietnote_auto_curate.py`, `distill@v6`, `V07` | **3** *(tự gán nhãn DH ở `VE01`)* | **2** | `VE01` dùng 0.485h DataHive tự gán nhãn bởi chính VietNote (ồn); `distill@v6` (5.018h Gip15) chưa dùng. Chưa có đối chứng `V07`. |
| **Data** | External TTS (`ZeroSpeech`) | `pilot/zerospeech`, `V09` | **0** | **0** | Đã tải 0.732h nhưng cách ly; **0.000h** từng đưa vào train. |
| **Data** | Custom TTS (`ZeroTTS`/`VieNeu`) | `vietnote_neural_tts.py`, `V10`, `e4_x5.yaml` | **1** *(pilot 24 câu)* | **1** | Sinh thử 24 câu (0.015h), **0/24 nghe duyệt**, **0.000h** từng đưa vào train. |
| **Fine-tune** | Conventional full fine-tuning | `vietnote_icefall.py`, `icefall_diag.py` (`VE01`) | **4** *(trên VI độc lập)* | **4** (`A4`, `E3`, `X0`) | Trên VietNote (`VE01`), full FT 99.993% tham số với hỗn hợp đọc+24% EN làm tụt VI WER (`+0.69 pp`) và tăng ảo giác Latin. |
| **Fine-tune** | Learning-rate adaptation | `vietnote_v02a_validation.yaml` (`tiny-diag` A vs B) | **5** *(ổn định tiny-set)* | **2** (`e4_x0_lr1e4_vi` chỉ stage 0) | `tiny-diag` chứng minh LR `0.0045` làm hỏng nặng (`4.86%→9.75%`, grad max 13,547) còn `0.0015` ổn định (`4.86%→1.78%`). |
| **Fine-tune** | Encoder freezing | `patch_finetune.py` (`--freeze-modules`), `V12` | **0** *(không có trong `finetune.py`)* | **4** (`X0` khóa stages 0–1; `R3` tiny) | Chỉ `patch_finetune.py` (GipFormer) hỗ trợ `--freeze-modules`; nhánh VietNote không đóng băng tensor nào. |
| **Fine-tune** | Encoder-only fine-tuning | `vietnote_strategies.yaml` (`V12`) | **0** | **0** | Chưa triển khai hay chạy thử. |
| **Fine-tune** | Predictor & joiner fine-tuning | `e4_x2.yaml`, `vietnote_strategies.yaml` (`V11`) | **0** | **2** (`e4_x2` chưa chạy) | Ý tưởng xuất phát từ chẩn đoán GipFormer (`X2`); chưa bao giờ chạy trên cả GipFormer lẫn VietNote. |
| **Fine-tune** | Partial encoder adaptation | `vietnote_strategies.yaml` (`V12`) | **0** | **0** | Chưa chạy trên mô hình nào. |
| **Fine-tune** | Loss warm-up modifications | `finetune.py:914-927` (`warm_step=2000`) | **0** *(vẫn mặc định 2000)* | **4** (`R3-B` `warm_step=0` trên tiny) | **Lệch quan trọng**: `VE01` chỉ chạy 131–393 bước nhưng vẫn để `warm_step=2000`, dồn ~86% trọng số vào `simple_loss`. |
| **Fine-tune** | Checkpoint averaging | `finetune.py` (`model_avg`, `average_period=200`) | **0** *(bị bỏ khi xuất)* | **0** *(thay bằng WiSE)* | `icefall_diag.py:229` chỉ lưu `epoch-1.pt["model"]` vào `selected.pt`, vứt bỏ `model_avg` (và ep1 mới 131 < 200 bước). |
| **Mech** | REA / Token-rank / Near-miss / Cascade / Blank-dominance / Guided selection / Parameter edit | `src/gipformer_mech/*`, `scripts/03..10_*.py`, `V05` | **0** *(chưa có code cho VietNote)* | **4–5** *(chẩn đoán thành công; các phép sửa tĩnh đều TRƯỢT ở Pha 3–6)* | Xác lập bug sau-encoder trên **GipFormer-1.5** (50.1% near-miss + 30.1% chain); mọi sửa tĩnh (hotword, blank penalty, tắt unit, trigger, null-edit) đều trượt. **Chưa hề chạy trên VietNote-78M.** |
| **Weights** | WiSE-FT (`interpolate_ckpt.py`) | `src/gipbench/model/select/interpolate_ckpt.py`, `V13` | **0** | **3** (`e3_v1` có thư mục `wise`) | Code sẵn sàng nhưng **chưa từng chạy thử trên bất kỳ checkpoint VietNote nào** (kể cả `VE01`). |
| **Weights** | Checkpoint interp / Soups / Task vectors / Selective merging | `vietnote_strategies.yaml` (`V13`) | **0** | **0** | Chỉ mới là mục tiêu thiết kế trong registry. |

---

## G. Bằng chứng Thực thi ở Mức Mô hình & Phân tích VE01 (Mục 8 & 9)

### 1. Kiểm chứng Cập nhật Trọng số (`pretrained.pt` vs Checkpoint đã lưu — Mục 8)
- **Kiến trúc & Siêu tham số xác minh từ `train.log` và `state_dict`**:
  - Checkpoint gốc: `models/vietnote78/pytorch/pretrained.pt` (SHA256 `90f840fd8d4939bd394be6968fe2965100192411e6ffb97959da332d0d7cd9d3`), `77,686,775` tham số float.
  - Tokenizer: `bpe.model` (SHA256 `0534a242...`), 6,144 subword, `blank_id=0`, `unk_id=2`.
  - Optimizer & Scheduler: `ScaledAdam`, `Eden(lr_batches=100000, lr_epochs=100)`, FP32 (`use_fp16=0`), `prune_range=5`, `simple_loss_scale=0.5`, `warm_step=2000`, `average_period=200`, `SpecAugment=True`, `PerturbSpeed=True` (khi `--on-the-fly-feats 1`).
- **Đối chiếu tensor trực tiếp trên đĩa**: Ở cả **5/5** checkpoint đọc được (`VE01 selected.pt`, `diag-ft control_20s`, `diag-ft extended_45s`, `FLEURS pilot ep2`, `local v02 tiny`), **77,681,015 / 77,686,775 (99.993%)** tham số thay đổi; chỉ 16 tensor `encoder.encoders.*.bypass_scale` (5,760 tham số = 0.007%) đứng yên. **Không có module nào bị đóng băng.**
- **Phân bố độ lớn cập nhật (`relL2`) của `VE01` (`selected.pt`, Epoch 1, 131 bước)**:
  - **`simple_lm_proj` lớn nhất toàn mạng**: `relL2 = 0.02039` (`L2 = 108.24`, `maxAbs = 0.664`)
  - **`joiner`**: `relL2 = 0.01342` (`L2 = 71.48`, `maxAbs = 0.468`)
  - **`encoder.stage0..5` & `encoder_embed`**: `relL2 = 0.00840 – 0.00894` (tất cả đều dịch chuyển đồng đều ~0.85%)
  - **`simple_am_proj`**: `relL2 = 0.00839` (`L2 = 44.64`)
  - **`decoder (predictor)`**: `relL2 = 0.00572` (`L2 = 14.19`)
  - **Cơ chế ẩn đằng sau sự lệch trọng số này**: Tại bước 131 với `warm_step = 2000`, công thức trong `finetune.py:917-927` tính `simple_loss_scale = 0.9672` và `pruned_loss_scale = 0.1590` → ~86% gradient đến từ loss xấp xỉ tuyến tính (`simple_lm_proj` + `simple_am_proj`) thay vì Joiner RNN-T thật.

### 2. Giải mã Chính xác VE01 đã Kiểm chứng Điều gì (Mục 9)
- **VE01 có phải thí nghiệm thích nghi CS Việt–Anh không?** → **KHÔNG.** Thực chất đây là **continued training song ngữ đơn ngữ** (65.7% VI đọc + 24.2% EN bản ngữ + 7.7% VI hội thoại tự gán nhãn + chỉ **2.4% / 0.115h** pseudo-CS tự gán nhãn ồn).
- **Những gì vắng mặt hoàn toàn trong VE01**: Không có CS thật có nhãn người (`0h`), không có tiếng Anh giọng Việt (`0h`), không có TTS (`0h`), không có confusables (`0h`), không có teacher độc lập (`0h` FW/Qwen3), không có mechanism-guided sampling, không đóng băng encoder, không WiSE-FT, không tắt `warm_step=2000`.
- **Tách rạch ròi Kết quả đã xác lập vs Giả thuyết chưa kiểm chứng**:
  1. **Suy giảm VI WER (Đã xác lập)**: Trên `dev_v2_vi_strat300` (300 câu độc lập), VE01 tăng WER ở cả `offline_fp32` (`9.58% → 10.26%`, Δ **+0.69 pp**, CI `[+0.42, +0.98]`) và `offline_int8` (`10.42% → 11.16%`, Δ **+0.75 pp**, CI `[+0.30, +1.21]`). Lỗi tăng chủ yếu ở **Substitution (`616 → 689`) và Insertion (`546 → 590`)**, trái ngược với GipFormer X0 tăng Deletion.
  2. **Ảo giác Latin trên câu thuần Việt (Đã xác lập hiện tượng; Giả thuyết về nguyên nhân)**: `en_hallucination_per100` tăng từ `0.67% → 3.00%` (CI `[+0.33, +5.08]`, từ 2 lên 9 token trên 6/300 câu; ví dụ: `mập mạp → mp`, `héc ta → hecta`, `saoka → sok`). *Giả thuyết hợp lý (chưa kiểm chứng tách biến)*: 24.2% LibriSpeech EN kết hợp `simple_lm_proj` cập nhật mạnh đã nâng tiên nghiệm token Latin khi âm học tiếng Việt không rõ.
  3. **Sụp đổ Recall Anh trên `authorized_dev` (Đã chứng minh là lỗi đo lường)**: Recall rơi từ `81.82% → 45.45% → 27.27% → 18.18%` qua 3 epoch. Kiểm tra trực tiếp `valid.jsonl` cho thấy **cả 11 span của `authorized_dev` chính là 11 câu LibriSpeech tiếng Anh nguyên câu bọc thẻ `<en>...</en>`** (~36 từ/span), nên chỉ một lỗi chính tả (`material → matterials`, `quietly → quitely`) làm trượt cả câu; riêng ở Epoch 3 model bắt đầu chèn chữ Việt vào câu tiếng Anh (`"clawed at the nhiêu"`, `"the f khu vực your family"`).
  4. **Thay đổi CS-WER trên `dev_interim_cs@1` (Không có ý nghĩa thống kê)**: `offline_fp32` `39.09% → 37.82%` (Δ `-1.27 pp`, CI **`[-5.98, +3.67]`** cắt qua 0; `term_recall` `80.48% → 80.48%` Δ `0.00`), trong khi WER chung vẫn tăng có ý nghĩa (`+0.36 pp`, CI `[+0.12, +0.64]`). **Vì `VE01` thiếu dữ liệu CS thật, kết quả này không thể dùng để kết luận thích nghi CS có hiệu quả hay không.**

---

## H. Đánh giá Độ đủ Dữ liệu, Đơn giản hóa Quy trình & Kế hoạch Thu nhận (Mục 10, 11, 12H)

### 1. Phán quyết 10 Câu hỏi về Độ đủ Dữ liệu (Mục 10)

| # | Câu hỏi | Kết luận | Bằng chứng trực tiếp |
|---:|---|---|---|
| 1 | Đủ dữ liệu cho fine-tuning CS thăm dò có ý nghĩa? | **Partial** | **Local: Có** (`9.962h` CS thật từ ViMedCSS CS + VSS CS); **Kaggle: Không** (`0.000h` CS thật chuẩn được phép upload). |
| 2 | Đủ dữ liệu cho thích nghi CS thực tế chuẩn (confirmatory V03)? | **No** | Thiếu cả 2 điều kiện của `vietnote_v03.yaml`: `dev/dev_v2_cs@1` chưa tồn tại (72/1,500 câu, 0/4 domain, 0/100 spk) và quyền chuyển cloud cho VSS/ViMedCSS chưa hoàn tất. |
| 3 | Có đủ replay tiếng Việt để đo lường khả năng giữ tiếng Việt (retention)? | **Partial** | Có `23.6h` giọng đọc + `5.39h` hội thoại local, nhưng lệch nặng sang câu đọc ngắn (trùng pretraining VietNote) và thiếu clip hội thoại tự nhiên >20s khớp `dev/dev_v2_vi@1`. |
| 4 | Có đủ tiếng Anh giọng Việt để nghiên cứu thích nghi phát âm? | **No** | **0.000h** dữ liệu Việt-L1 EN tách biệt (`L2-ARCTIC` chưa tải). |
| 5 | Có đủ ví dụ từ khó để đánh giá chiến lược hướng dữ liệu? | **Partial** | Có `1,265` thuật ngữ y khoa trong `vimedcss_cs@v1` và `643` trong `vss_cs@v5` cục bộ, nhưng `79.9–87.9%` chỉ xuất hiện ≤4 lần và gần như trống miền `tech`/`finance`/`edu`/`pubadmin`; `0h` được phép lên Kaggle. |
| 6 | Có dữ liệu tổng hợp dùng được để kiểm chứng TTS augmentation? | **No** | `0.000h` đã duyệt. `ZeroTTS` (12 câu) + `VieNeu` (12 câu) mới đạt recall 33–40%, **0/24 nghe mù**; `ZeroSpeech` (0.732h) chưa rõ bản quyền text BlossomsAI. |
| 7 | Có đủ nhãn teacher đã xác minh để kiểm chứng distillation? | **No** | DataHive (0.485h) tự gán nhãn bằng chính student VietNote (ồn, 0 duyệt tay); `distill@v6` (5.018h) chỉ có thuần VI từ GipFormer-1.5. |
| 8 | Có đủ dữ liệu đánh giá độc lập cho từng năng lực mục tiêu? | **Partial** | **Có** cho VI retention (`dev/dev_v2_vi@1`, 1,691 câu ViMD); **Không** cho CS đa miền (`dev/dev_v2_cs@1` chưa có; `dev_interim_cs@1` chỉ có 323 câu cùng nguồn VSS với train). |
| 9 | Hạng mục nào bị chặn thật bởi dữ liệu/pháp lý vs chính sách nội bộ dư thừa? | **Tách rạch** | **Chặn thật**: `dev_v2_cs@1` (thiếu audio đa miền), `L2-ARCTIC` (chưa tải), quyền chuyển cloud cho VSS/ViMedCSS/`code_switch_OM`, duyệt nghe TTS. **Chặn hành chính nội bộ dư thừa**: `readiness.py:61-95` đòi file JSON duyệt tay **100% từng dòng** và `speakers_verified=True` ngay cả cho `fleurs_vi@v2` (CC-BY-4.0, không có speaker ID upstream), mâu thuẫn với `vietnote_curation_policy.yaml` vốn cho phép `existing_supervised` dùng audit tự động + spot-check. |
| 10 | Chiến lược quan trọng nào chưa từng được kiểm thử khoa học vì thiếu dữ liệu? | **6 nhánh** | (1) Accented EN (`L2-ARCTIC`), (2) Confusables CS (`0h`), (3) Custom/External TTS (`0h`), (4) Teacher distillation độc lập có CS (`0h` ngoài VSS chưa dùng), (5) Rare-word/domain balancing ngoài y khoa, (6) Mọi tuyên bố tổng quát hóa V03–V15 (do thiếu `dev_v2_cs@1`). |

### 2. Đơn giản hóa Quy trình Nghiên cứu (Mục 11)
Hiện tại hệ thống bị phân mảnh qua `readiness.py` (cổng hành chính quá chặt làm `vietnote_v03.yaml` bị kẹt 0.000h và còn trỏ nhầm `fleurs@v1` + `LR=0.0045` + `memory_selected` không tồn tại), hai giao thức song song `V02` vs `V02A`, và hai đường ống train tách rời (`bundle.py + icefall_diag.py` không dùng `mix_cuts.py` vs `vietnote_icefall.py` bị khóa bởi `readiness.py`). **Quy trình 7 bước tối giản đề xuất** (chỉ giữ kiểm soát khoa học thiết yếu: leak gate, hash manifest, replay/baseline control, paired bootstrap):

1. **Data reservoir**: Giữ 1 bảng nguồn chuẩn phân tách đúng 2 cờ: `local_train_ok` và `kaggle_cloud_ok`. Áp dụng `vietnote_curation_policy.yaml` đúng như thiết kế (không bắt duyệt tay 100% dòng `existing_supervised`).
2. **Data capability audit**: Kiểm tra tự động 1 lần: khử trùng SHA256/acoustic, đếm giờ theo ngôn ngữ (`vi_read`, `vi_conv`, `intra_cs`, `native_en`), độ dài (`>20s`), và đếm CS thật.
3. **Training mixture**: Bắt buộc mọi thí nghiệm dùng chung `mix_cuts.py` (hoặc sampler có trọng số tường minh) để loại bỏ lệch tỷ lệ giữa YAML và batch thực tế.
4. **Registered strategy**: 1 config YAML duy nhất cho mỗi biến số thay đổi (`base_lr`, `warm_step`, `freeze_modules`, `mix`), không cần 2 tầng registry `V02`/`V02A`/`V03` trùng lặp.
5. **Execution (Local hoặc Kaggle)**: Chung 1 CLI (`vietnote_logged_cli.py`) hỗ trợ cả `--warm-step` và `--freeze-modules`, luôn ghi `duration-filter.json` và `exposure-*.jsonl` đã fix lỗi đếm `unique_recordings` (bỏ `_sp*`).
6. **Evaluation**: Tự động chấm trên `dev_v2_vi@1` (VI retention, không dùng `authorized_dev` 11 câu EN làm thước đo CS) và `dev_interim_cs@1` (tạm thời) / `dev_v2_cs@1` (khi sẵn sàng), kèm WiSE-FT sweep.
7. **Research decision**: Quyết định theo paired bootstrap CI95 (giữ VI ΔWER ≤ +0.3 pp + giảm CS-WER).

### 3. Kế hoạch Thu nhận Dữ liệu Thiếu Trọng yếu (Mục 12H)

| Dữ liệu thiếu | Vì sao cần | Nguồn hiện có liên quan | Giờ khả dụng hiện tại | Khoảng trống thiếu | Hành động thu nhận / tuyển lọc cần làm |
|---|---|---|---:|---|---|
| **1. Real intra-sentence CS đa miền (phi y khoa) có quyền rõ** | Là dữ liệu cốt lõi duy nhất thiếu trên Kaggle và mất cân bằng domain | `vss_cs@v5`, `code_switch_OM`, `VietPrism` | **4.01h** VSS (local) + **2.39h** OM (cách ly) | **0h** trên Kaggle; thiếu `tech`, `finance`, `edu`, `pubadmin` | Xác minh quyền bản ghi/cloud cho `vss_cs@v5` và `vimedcss_cs@v1`; kiểm tra nguồn video + đối chiếu transcript `code_switch_OM`; theo dõi xin phép `VietPrism`. |
| **2. Independent CS Dev (`dev/dev_v2_cs@1`)** | Hiện không có thước đo tổng quát hóa ngoài nguồn train | Ứng viên y khoa (72 câu), `code_switch_OM`, DataHive holdout | **0.145h** ứng viên chưa duyệt | Cần ≥1,500 câu, ≥4 domain, ≥100 speaker xác minh | Tách theo kênh/người nói từ phần còn lại của `code_switch_OM` + 3 cuộc DataHive holdout + nguồn CS mới; chỉ nghe duyệt người phần dev/test. |
| **3. Hội thoại tiếng Việt tự nhiên câu dài (>20s)** | Đóng khoảng trống độ dài & phong cách nói so với `dev_v2_vi@1` (59.6% >20s) | DataHive 5 train calls, `distill@v6`, `VietSpeech`/`viVoice` | **0.370h** Kaggle (chỉ 0.049h >20s) | Thiếu hàng chục giờ hội thoại tự nhiên dài | Khai thác lại VAD DataHive theo đoạn 15–30s với teacher mạnh (`Qwen3+FW`); thẩm định quyền kênh hội thoại thực trong `viVoice` / `VietSpeech` (loại sách nói). |
| **4. Tiếng Anh giọng Việt (`L2-ARCTIC`)** | Kiểm chứng giả thuyết thích nghi phát âm (V08) tách khỏi ngữ cảnh câu | `l2_arctic` / `KoelLabs/L2Arctic` | **0.000h** | Toàn bộ tập Việt-L1 | Nộp form xin quyền tải L2-ARCTIC tập trung vào người nói Việt-L1. |
| **5. Quyết định mở rộng TTS (`ZeroTTS`/`VieNeu`)** | Chỉ mở rộng nếu chất lượng phát âm CS đạt ngưỡng | `tts/zerotts_pilot`, `tts/vieneu_pilot` | **0.015h** (24 câu) | Chưa có đánh giá người nghe | Hoàn tất chấm mù `blind_review.csv` 24 câu hiện có; nếu đạt tiêu chí `naturalness >= 3/5` mới sinh mở rộng từ `catalog/train-v1`. |

---

## I. Đề xuất Đúng 1 Thí nghiệm Kế tiếp Tối giản (Mục 12I)

**Tên thí nghiệm đề xuất**: **`VE02` — Controlled Real-CS Adaptation (Local Exploratory, Sửa Confound của VE01)**

| Hạng mục | Đặc tả cụ thể |
|---|---|
| **Research question** | Khi loại bỏ các yếu tố gây nhiễu của VE01 (**bỏ 24% LibriSpeech EN thuần**, giữ `warm_step=0` thay vì 2,000, giảm `base_lr` xuống `0.0005` hoặc `0.0010`) và huấn luyện trực tiếp trên **CS thật hiện có cục bộ**, VietNote-78M có giảm được `CS-WER` trên `dev_interim_cs@1` mà vẫn giữ được tiếng Việt (`ΔVI WER ≤ +0.3 pp` trên `dev_v2_vi@1`) — và `WiSE-FT` (`α ∈ {0.25, 0.5, 0.75}`) có cải thiện biên đánh đổi Pareto giữa VI và CS không? |
| **Required data** | **100% đã có sẵn cục bộ**, sạch với 6 bench khóa và `dev_interim_cs@1` / `dev_v2_vi@1`: `pool/vietnote_vimedcss_cs@v1` (5.952h), `pool/vss_cs@v5` (4.010h), `pool/vietnote_fleurs_vi@v2` (8.918h), `cv_other_curated` (0.747h), `datahive_train_curated` thuần VI (0.370h). |
| **Actual proposed mixture** | **~10 giờ/epoch** tạo tường minh qua `mix_cuts.py` (không dùng implicit mux/cắt tay lệch tỷ lệ): **40% Real CS** (`2.0h` `vss_cs@v5` + `2.0h` `vimedcss_cs@v1`) + **60% Real VI replay** (`4.88h` `fleurs_vi@v2` ưu tiên toàn bộ 58 clip >20s + `0.75h` `cv_other_curated` + `0.37h` `datahive_vi` thuần VI); **0% LibriSpeech EN**, **0% DataHive `<en>` tự gán nhãn ồn**. `max_utt_duration=35.0`, `use_fp16=0`, `warm_step=0`, 2 epoch, seed 0. |
| **Controlled baseline** | Official `VietNote-Zipformer-78M` pretrained (matched Sherpa-ONNX beam 4 FP32 & INT8 offline/streaming), đối chiếu trực tiếp với `VE01` (`selected.pt`). |
| **Strategy being tested** | **Real CS adaptation + Balanced VI replay + Loss-warmup fix (`warm_step=0`)**, kèm hậu kiểm **WiSE-FT** (`interpolate_ckpt.py`, 0 chi phí train thêm). |
| **Evaluation criteria** | (1) Trên `dev/dev_v2_vi@1` (độc lập, ưu tiên toàn bộ 1,691 câu): `ΔVI WER ≤ +0.3 pp` (CI95 upper ≤ +0.5 pp), `en_hallucination_per100` không tăng có ý nghĩa, không mất late-emission trên ≥20s streaming; (2) Trên `dev/dev_interim_cs@1` (chẩn đoán): CI95 của `ΔCS-WER < 0` và `term_recall` tăng (ghi nhận rõ tính thăm dò cho tới khi có `dev_v2_cs@1`). |
| **Remaining blockers** | (1) Chạy **cục bộ** trên RTX 3050 4 GiB: cần khôi phục GPU WSL (`wsl --shutdown` nếu NVML lỗi) và giới hạn `max_duration ≈ 32–48s` FP32/FP16; nếu muốn đẩy **Kaggle T4**, cần xác nhận quyền cloud cho `vss_cs@v5` và `vimedcss_cs@v1`. (2) Cần truyền/hỗ trợ tham số `warm_step=0` khi gọi `finetune.py` (kiểm tra trước khi chạy). |

---

## J. Giới hạn Bằng chứng (Evidence Limitations — Mục 12J)

1. **Lượt Kaggle thất bại không có output cục bộ**: 4 lượt `icefall-pilot` lỗi/từ chối và 2 lượt `tiny-diag` lỗi đầu tiên (`45a9`, `c061`) không có thư mục `output/`; trạng thái dựa trên `run.json` và `reports/vietnote_status.md`.
2. **Gói V02 chưa từng chạy từ xa**: `gipbench-v02-e86021aba06caa64` mới chuẩn bị `bundle.zip` (482.14 MB) cục bộ.
3. **Checkpoint Windows/WSL unpickle**: `data/work/vietnote/v02/official_pilot/exp/epoch-1.pt` chứa `PosixPath` từ WSL nên không mở trực tiếp bằng Python Windows mặc định; đã đọc kiểm tra được 5/6 checkpoint VietNote còn lại (gồm toàn bộ các lượt Kaggle chính `VE01`, `diag-ft`, `FLEURS pilot`, `icefall 1-step`, và `local v02/tiny`).
4. **Thiếu artifact Colab của GipFormer X0**: `checkpoint-2400.pt`, `finetune.log` và TensorBoard của `X0 seed 0` gốc nằm trên Colab/Drive (chỉ xác minh qua ONNX artifact & lần tái lập cục bộ trong `RESEARCH_RECOVERY.md`).
5. **Chưa có kiểm duyệt người nghe trên các tập lọc tự động**: `human_reviewed_rows = 0` đối với `datahive_train_curated`, `cv_other_curated`, `fleurs_vi@v2`, `librispeech_en@v2`, `vimedcss_cs@v1`, `ZeroSpeech`, `ZeroTTS`, `VieNeu-TTS`.
6. **Pretraining VietNote upstream không công khai đầy đủ**: Chỉ xác nhận có FLEURS và VIVOS train trong pretraining theo model card; không thể tách rạch mức độ ghi nhớ sẵn của model gốc trên các tập này.

---

## Phụ lục Bằng chứng Chi tiết (Appendix)

### Phụ lục 1. Kiểm kê Toàn bộ Lượt Kaggle (`data/work/vietnote/kaggle/`)

| Run ID | Experiment | Commit | Bundle SHA256 (prefix) | Bundle MB | Output Synced | Ghi chú thực tế |
|---|---|---|---|---:|---:|---|
| `gipbench-expl-ft-d477aaa0766addac` | `expl-ft` (**VE01**) | `a91d95ad` | `6e2d5fe9b503b477` | 276.14 | Yes (16 files) | 1,950→1,949 câu, 3 ep (393 bước, 14.333h), chọn ep1 (`ed20f430...`) |
| `gipbench-diag-ft-7ba9aab6431ab46b` | `diag-ft` (`control_20s`) | `a91d95ad` | `7abe027a5ef795ac` | 102.33 | Yes (16 files) | 615→580 câu, 3 ep (171 bước, 4.602h), chọn ep1 (`3a1a2b71...`) |
| `gipbench-diag-ft-feb9d119b2393aef` | `diag-ft` (`extended_45s`) | `a91d95ad` | `7abe027a5ef795ac` | 102.33 | Yes (16 files) | 615→615 câu, 3 ep (203 bước, 5.234h), chọn ep1 (`dd2622ee...`) |
| `gipbench-tiny-diag-9428a945dd969784` | `tiny-diag` (Arm A, LR 0.0045) | `a91d95ad` | `fd56713a79ed4153` | 28.98 | Yes (10 files) | 163 câu, 489 bước, 1.593h; WER 4.86%→9.75% (trượt) |
| `gipbench-tiny-diag-21f9a9afb2cc438c` | `tiny-diag` (Arm B, LR 0.0015) | `a91d95ad` | `fd56713a79ed4153` | 28.98 | Yes (10 files) | 163 câu, 489 bước, 1.593h; WER 4.86%→1.78% (ổn định) |
| `gipbench-icefall-memory-e6be6ca486125e1d` | `icefall-memory` | `3a3540a1` | `995b7cdd688b3512` | 28.21 | Yes (6 files) | FLEURS 200s FP32 probe (3 bước, max clip 33.24s, peak 9.52 GiB) |
| `gipbench-icefall-pilot-94a84b5d2b072dcb` | `icefall-pilot` | `3a3540a1` | `f975c2f055ec0b23` | 3.54 | Yes (15 files) | FLEURS 4 train + 32 valid (8 bước + resume + ONNX export) |
| `gipbench-icefall-08d6b53fd3e63175` | `icefall` (1-step probe) | `9d92488b` | — | 0 | Yes (6 files) | 1 bước synthetic audio trên T4 (`77,686,775` params) |
| `gipbench-synthetic-7c0d1eabd90c49c4` | `synthetic` | `9d92488b` | — | 0 | Yes (2 files) | Kiểm chứng k2 + Lhotse chirp trên T4 |
| `gipbench-smoke-256230eae499a2ca` | `smoke` | `9d92488b` | — | 0 | Yes (1 file) | Kiểm chứng CUDA matmul trên T4 |
| `gipbench-tiny-diag-45a956` / `c0614c` | `tiny-diag` (lỗi sớm) | `a91d95ad` | `3abfa8e900c7d142` | 0 | No | Thất bại trước khi tạo bundle thành công |
| `gipbench-icefall-pilot-439a`/`5346`/`c1de`/`d442` | `icefall-pilot` (lỗi/từ chối) | `3a3540a1` | `f975c2f055ec0b23` | 0 | No | Thiếu wheel ORT hoặc lỗi giải nén; đã xử lý ở `94a84b5d` |
| `gipbench-v02-e86021aba06caa64` | `V02` (chuẩn bị cục bộ) | `3a3540a1` | `3dd78830cf5faf9c` | 482.14 | No | Chưa upload (chờ văn bản quyền cloud cho 163 câu VSS) |

### Phụ lục 2. So sánh Tensor-by-Tensor: `pretrained.pt` vs Các Checkpoint VietNote

*(Đo bằng PyTorch trực tiếp trên `models/vietnote78/pytorch/pretrained.pt` với `77,686,775` tham số float; ở mọi checkpoint đều có **77,681,015 / 77,686,775 (99.993%)** tham số thay đổi, chỉ 16 tensor `bypass_scale` giữ nguyên).*

| Module (Số tham số float) | VE01 Ep1 (`selected.pt`, 131 bước) `relL2` / `L2` | diag-ft `control_20s` Ep1 (57 bước) `relL2` / `L2` | diag-ft `extended_45s` Ep1 (67 bước) `relL2` / `L2` | FLEURS pilot Ep2 (8 bước) `relL2` / `L2` | Local `v02/tiny` (489 bước, LR 0.0045) `relL2` / `L2` |
|---|---:|---:|---:|---:|---:|
| `encoder_embed` (611,953) | 0.00851 / 1.15 | 0.00538 / 0.73 | 0.00522 / 0.71 | 0.00071 / 0.10 | 0.05822 / 7.87 |
| `encoder.stage0` (2,118,978) | 0.00844 / 1.64 | 0.00496 / 0.96 | 0.00529 / 1.03 | 0.00075 / 0.15 | 0.06204 / 12.03 |
| `encoder.stage1` (3,906,660) | 0.00840 / 2.05 | 0.00493 / 1.20 | 0.00517 / 1.26 | 0.00077 / 0.19 | 0.06250 / 15.22 |
| `encoder.stage2` (11,754,487) | 0.00856 / 3.26 | 0.00493 / 1.88 | 0.00533 / 2.03 | 0.00082 / 0.31 | 0.06316 / 24.04 |
| `encoder.stage3` (30,502,796) | 0.00845 / 5.71 | 0.00496 / 3.35 | 0.00545 / 3.68 | 0.00084 / 0.57 | 0.06266 / 42.36 |
| `encoder.stage4` (11,754,487) | 0.00891 / 3.74 | 0.00504 / 2.12 | 0.00565 / 2.37 | 0.00090 / 0.38 | 0.06295 / 26.44 |
| `encoder.stage5` (3,906,660) | 0.00894 / 2.20 | 0.00500 / 1.23 | 0.00559 / 1.38 | 0.00093 / 0.23 | 0.06029 / 14.84 |
| `decoder(predictor)` (3,149,824) | 0.00572 / 14.19 | 0.00270 / 6.70 | 0.00309 / 7.67 | 0.00016 / 0.40 | 0.04383 / 108.75 |
| `joiner` (3,677,184) | 0.01342 / 71.48 | 0.00732 / 38.97 | 0.00846 / 45.07 | 0.00107 / 5.69 | 0.06006 / 319.87 |
| `simple_am_proj` (3,151,872) | 0.00839 / 44.64 | 0.00580 / 30.86 | 0.00647 / 34.42 | 0.00074 / 3.95 | 0.03200 / 170.28 |
| `simple_lm_proj` (3,151,872) | **0.02039 / 108.24** | **0.01136 / 60.29** | **0.01273 / 67.57** | **0.00133 / 7.08** | **0.14286 / 758.53** |

### Phụ lục 3. Bằng chứng Chất lượng Nhãn DataHive `<en>` (VE01) vs CS Thật

- **Trích nguyên văn nhãn từ `datahive_train_curated.jsonl` (đã nạp vào VE01)**:
  - `datahive_vi_000001_ch0_0004` (`pairWER=0.1818`): `"thằng yên ta <en>ling</en> và chuẩn bị hút lúa"` *(nhận dạng sai thành từ rác `<en>ling</en>`)*
  - `datahive_vi_000001_ch0_0020` (`pairWER=0.1944`): `"nó sẽ <en>sharkking</en> ra đồng <en>ilg</en> á"` *(rác tự gán nhãn `sharkking`, `ilg`)*
  - `datahive_vi_000001_ch0_0023` (`pairWER=0.1875`): `"người ta ra <en>khoking</en> là nó phải tính hết"` *(Gip15 nghe là `ĐÃ KHÓA`, VietNote tự gán thành `<en>khoking</en>`)*
  - `datahive_vi_000001_ch0_0027` (`pairWER=0.1064`): `"cái thằng thằng <en>spaela</en> đó đó"` *(rác tự gán nhãn `spaela`)*
  - `datahive_vi_000006_ch0_0026` (`pairWER=0.1818`): `"còn <en>votte</en> là con gì đây"` *(rác tự gán nhãn `votte`)*
- **Trích mẫu CS thật từ các nguồn đang bị giữ cục bộ / cách ly**:
  - `vimedcss_cs@v1` (`vmc_Med_CS-10-1`): `"Khi mà bị viêm tuyến <en>Bartholin</en> thì chị em đã cảm giác là sưng đau, rát, khó chịu rồi."`
  - `vss_cs@v5` (`vss_0030660`): `"chào bích và chào các khán giả của chương trình <en>first lady</en> cảm ơn bích và <en>vietcetera</en>..."`
  - `code_switch_OM` (`-3qi4MYmCDM_39010_44850`): `"Nên là chị hopefully là những cái kinh nghiệm và trải nghiệm của chị thì có thể help"` (`agree_3` giữa YouTube + v5 + Gemini).

### Phụ lục 4. Bằng chứng Trực tiếp về Lỗi VE01 (`dev_v2_vi_strat300` & `authorized_dev`)

- **Ảo giác Latin trên câu thuần Việt `dev_v2_vi_strat300` (`offline_fp32`, 2 câu gốc → 6 câu ở VE01)**:
  - `e0_vimd_valid_17_0279.wav`: REF `"để nó mập mạp"` → PRE `"để nó mập mạp"` → VE01 `"để nó mp"` (`hyp_latin_extra: 0 → 1`)
  - `e0_vimd_valid_63_0245.wav`: REF `"bốn ngàn héc ta"` → PRE `"bốn ngàn héc ta"` → VE01 `"bốn ngàn hecta"` (`0 → 1`)
  - `e0_vimd_valid_77_0268.wav`: REF `"bốn mươi sáu tạ trên héc ta"` → VE01 `"bốn mươi sáu tạ hecta"` (`hyp_latin_extra: 0 → 3`)
  - `e0_vimd_valid_83_0225.wav`: PRE `"tại saoka"` → VE01 `"ngọt sok"` (`1 → 2`)
- **Lỗi đo lường Recall Anh trên `authorized_dev` (11 câu LibriSpeech toàn câu)**:
  - `vn_librispeech_06999c490971e3a85462`: EP0 `"mid thighs"` → EP1 `"mid thi"` (rớt cả span 46 từ) → EP3 `"clawed at the nhiêu about him ... midthes"` (chèn từ tiếng Việt `"nhiêu"`).
  - `vn_librispeech_2aff76b33a8da38231fd`: EP0/EP1 đúng `"flycatcher family"` → EP3 `"the f khu vực your family"` (chèn cụm tiếng Việt `"khu vực"` vào giữa câu tiếng Anh).

### Phụ lục 5. Thống kê Phân mảnh BPE VietNote (6,144) vs GipFormer (2,000) trên Catalog/Pool Train

| Tập từ vựng | Số thuật ngữ | Phân bố tần suất (`≤4 lần` / `=1 lần`) | Mean pieces (VN / Gip15) | P50 / P90 / Max (VietNote) | Tỷ lệ `≥2` / `≥3` piece (VN) | Số từ `<unk>` (VN) |
|---|---:|---|---:|---:|---:|---:|
| `catalog/train-v1` | 727 | — | **2.40** / 4.73 | 2 / 4 / 7 | 78.1% / 38.1% | 0 |
| `vimedcss_cs@v1` *(sau `vnasr.normalize_text`)* | 1,265 | **79.9%** (1,011) / 714 | **3.91** / — | 3 / 6 / 29 | 90.8% / 72.0% *(trước norm)* | **0** *(116 trước norm do viết hoa/ký tự)* |
| `vss_cs@v5` | 643 | **87.9%** (565) / 348 | **1.92** / — | 2 / 3 / 7 | 59.9% / 22.4% | 1 |
| `datahive_train_curated` (`<en>`) | 65 | **95.4%** (62) / 49 | **1.89** / — | 2 / 3 / 4 | 55.4% / 27.7% | 0 |

---

### Liên kết Tài liệu Nguồn trong Kho Lưu trữ
- [configs/dataset/vietnote_sources.yaml](file:///d:/code/ZAIC/gipbench/configs/dataset/vietnote_sources.yaml) · [configs/dataset/vietnote_curation_policy.yaml](file:///d:/code/ZAIC/gipbench/configs/dataset/vietnote_curation_policy.yaml) · [configs/dataset/releases.yaml](file:///d:/code/ZAIC/gipbench/configs/dataset/releases.yaml)
- [configs/research/vietnote.yaml](file:///d:/code/ZAIC/gipbench/configs/research/vietnote.yaml) · [configs/research/vietnote_strategies.yaml](file:///d:/code/ZAIC/gipbench/configs/research/vietnote_strategies.yaml) · [configs/model/experiments/vietnote_ve01_exploratory.yaml](file:///d:/code/ZAIC/gipbench/configs/model/experiments/vietnote_ve01_exploratory.yaml)
- [src/gipbench/model/execution/kaggle/bundle.py](file:///d:/code/ZAIC/gipbench/src/gipbench/model/execution/kaggle/bundle.py) · [src/gipbench/model/execution/kaggle/icefall_diag.py](file:///d:/code/ZAIC/gipbench/src/gipbench/model/execution/kaggle/icefall_diag.py) · [src/gipbench/model/readiness.py](file:///d:/code/ZAIC/gipbench/src/gipbench/model/readiness.py)
- [scripts/dataset/vietnote_auto_curate.py](file:///d:/code/ZAIC/gipbench/scripts/dataset/vietnote_auto_curate.py) · [scripts/diagnostics/vietnote_logged_cli.py](file:///d:/code/ZAIC/gipbench/scripts/diagnostics/vietnote_logged_cli.py)
- [reports/vietnote_status.md](file:///d:/code/ZAIC/gipbench/reports/vietnote_status.md) · [RESEARCH_RECOVERY.md](file:///d:/code/ZAIC/gipbench/RESEARCH_RECOVERY.md) · [TODO_rea.md](file:///d:/code/ZAIC/gipbench/TODO_rea.md)
