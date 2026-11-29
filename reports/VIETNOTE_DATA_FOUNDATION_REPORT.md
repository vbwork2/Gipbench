# Báo cáo Nền tảng Dữ liệu & Đơn giản hóa Nghiên cứu — VietNote-Zipformer-78M

- **Kho mã nguồn**: `https://github.com/vbwork2/Gipbench` · **Nhánh**: `feature/zip-ft`
- **Tài liệu kiểm toán nền**: [VIETNOTE_DATA_AND_STRATEGY_AUDIT.md](file:///d:/code/ZAIC/gipbench/reports/VIETNOTE_DATA_AND_STRATEGY_AUDIT.md)
- **Chỉ mục kho dữ liệu hợp nhất**: [corpus_manifest_index.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/corpus_manifest_index.json)
- **Báo cáo sửa giám sát & đánh giá teacher**: [supervision_fix_report.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/supervision_fix_report.json) · [teacher_eval.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/teacher_eval.json)

---

## 1. Trả lời Trực diện 8 Câu hỏi Trọng tâm

### 1.1. Hiện có những dữ liệu cốt lõi nào? (Đo bằng giờ duy nhất đã khử trùng `audio_sha256`)

Tổng kho dữ liệu huấn luyện (non-eval) hợp nhất dưới [data/work/vietnote/corpus/pools](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/pools) cộng với kho đọc VIVOS cục bộ đạt **42.147 giờ duy nhất** đã tải, kiểm tra âm học, rò rỉ (`clean_pool` + dấu vân tay âm thanh) và từ khóa cấm (`reserved_terms_v1.txt`). Tách rạch ròi theo tình trạng sử dụng:

| Nhóm trạng thái | Giờ duy nhất | Thành phần chính |
|---|---:|---|
| **Khả dụng cục bộ — Lõi (`core_*`)** | **22.488h** | Real CS: `core_real_cs_vimedcss` (**5.952h**), `core_real_cs_vss` (**4.010h**), `core_real_cs_datahive_verified` (**0.026h**). Hội thoại VI: `core_vi_conv_distill_vss` (**5.018h**), `core_vi_conv_vietspeech` (**1.794h**), `core_vi_conv_vivoice` (**1.490h**), `core_vi_conv_datahive` (**0.195h**). Đọc VI replay chuẩn: `core_vi_read_replay_4h` (**4.002h**). |
| **Khả dụng cục bộ — Toàn bộ (`local_usable`)** | **39.666h** | Gồm **22.488h** lõi + `pool/vivos_train@v3` (**13.956h**, đọc VI CC-BY-NC-SA) + `control_native_en_librispeech` (**2.595h**, đối chứng EN) + `strategy_accented_en_l2arctic` (**0.627h**, EN giọng Việt). |
| **Đủ chuẩn Kaggle — Lõi (`kaggle_core`)** | **4.224h** | `core_vi_read_replay_4h` (**4.002h**) + `core_vi_conv_datahive` (**0.195h**) + `core_real_cs_datahive_verified` (**0.026h**). |
| **Đủ chuẩn Kaggle — Toàn bộ (`kaggle_all`)** | **6.818h** | `kaggle_core` (**4.224h**) + `control_native_en_librispeech` (**2.595h**, **không** dùng làm CS). |
| **Cách ly chờ bản quyền / duyệt (`quarantined`)** | **2.482h** | `strategy_quarantine_cs_om` (**1.735h**, 730 câu CS đa miền chưa rõ license) + `strategy_external_synth_zerospeech` (**0.732h**, BlossomsAI text license chưa rõ) + `strategy_custom_tts_pilot` (**0.015h**, 24 mẫu chờ nghe duyệt). *(Chưa cộng `0.289h` 10 kênh OM giữ riêng cho dev).* |
| **Bị chặn / Chờ xin phép (`blocked/pending`)** | **0.000h** | `VietPrism` (chờ tác giả), `CanVEC` (tác giả chặn audio), `ViMD` (CC-BY-NC-ND, giữ riêng cho `dev_v2_vi@1`). |

*(14.936/14.936 tệp audio trong toàn bộ manifest pool và eval kiểm tra tồn tại trên đĩa: **0 tệp thiếu**).*

### 1.2. Dữ liệu quan trọng nào vẫn còn thiếu?
1. **Real intra-sentence CS đa miền có quyền chuyển cloud (Kaggle)**: Hiện trên Kaggle chỉ có **0.026h** (11 câu) CS thật sạch từ DataHive; toàn bộ **9.962h** CS thật hiện có (`ViMedCSS CS` 5.952h + `VSS CS` 4.010h) và **1.735h** `code_switch_OM` đang bị khóa chuyển cloud do thiếu quyền bản ghi YouTube gốc hoặc license chưa rõ.
2. **Hội thoại tiếng Việt tự nhiên clip dài (`>20s`)**: Đã giữ lại **15 đoạn train `>20s`** (0.018h sạch sau lọc đồng thuận) từ DataHive và **34 đoạn `>20s`** (0.214h) từ FLEURS trong `core_vi_read_replay_4h`, nhưng vẫn thiếu nguồn hội thoại tự nhiên dài nhiều vùng miền để khớp phân bố `dev/dev_v2_vi@1` (59.6% giờ `>20s`).
3. **Tập phát triển CS độc lập chuẩn khẳng định (`dev/dev_v2_cs@1`)**: Đã dựng được tập chẩn đoán tách nguồn [dev_diag_cs_source_disjoint.jsonl](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl) (**202 câu / 0.455h**: 72 câu y khoa đã duyệt + 121 câu OM 10 kênh tách riêng + 9 câu DataHive dev CS), nhưng vẫn còn thiếu quy mô tối thiểu **≥1,500 câu, ≥4 domain, ≥100 speaker xác minh** của `dev/dev_v2_cs@1`.

### 1.3. Dữ liệu mới nào thực sự đã được thu nhận, chuẩn hóa và tích hợp?
1. **`strategy_accented_en_l2arctic`** (`KoelLabs/L2Arctic`, `CC-BY-NC-4.0`): tải và trích xuất thành công toàn bộ người nói Việt-L1 (`HQTV`, `PNV`, `THV`, `TLV` — scripted + spontaneous), sau kiểm tra âm học & khử trùng còn **574 câu / 0.627h** (0.017h `>20s`), gắn đúng `utterance_type: "en_only"` (không bọc `<en>`).
2. **`core_vi_conv_vietspeech`** (`NhutP/VietSpeech`, `Apache-2.0` card): mở rộng từ 0.267h lên **1,639 câu / 1.794h** (`1,635` nguồn, spot-audit 30 câu: Qwen3 WER 9.30%, Whisper large-v3 WER 8.03%).
3. **`core_vi_conv_vivoice`** (`capleaf/viVoice`, `CC-BY-NC-SA-4.0`): mở rộng từ 0.224h lên **1,113 câu / 1.490h** (`136` kênh), **đã lọc bỏ 558 câu từ kênh sách nói** (`@VoizFM`, `@FonosVietnam`, v.v.); spot-audit 30 câu đạt Qwen3 WER 7.87%, Whisper large-v3 **WER 1.97%**.
4. **`strategy_quarantine_cs_om` & `dev_diag_cs_om_holdout`** (`nhatminh/code_switch_OM`): giải nén 1,000 bản ghi FLAC 16kHz, khử trùng chồng lấn với bench khóa, `vss_cs@v5` và `vimedcss_cs@v1`, phân tách theo kênh thành **730 câu / 1.735h** cách ly huấn luyện và **121 câu / 0.289h** (10 kênh độc lập) làm ứng viên dev chẩn đoán.
5. **Phân đoạn lại DataHive (`train` & `dev` tách biệt hoàn toàn)**: 5 cuộc train → **844 đoạn (1.144h, 15 đoạn `>20s`)**; 3 cuộc dev giữ riêng (`vi_000002/004/008`) → **654 đoạn (1.049h, 17 đoạn `>20s`)**, tuyệt đối không lọt vào train.

### 1.4. Dữ liệu nào thực sự được phép đưa lên Kaggle?
- **Tổng hợp pháp lên Kaggle**: **6.818 giờ duy nhất** (`kaggle_all`), trong đó **4.224 giờ dữ liệu lõi (`kaggle_core`)** được đóng gói sẵn và kiểm tra toàn vẹn vào [bundle.zip](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/kaggle_authorized_corpus/bundle.zip) (**223.08 MB**, `1,762` câu train + `104` câu dev sạch, `0` tệp thiếu, **chưa upload và chưa chạy train**):
  - `core_vi_read_replay_4h`: **4.002h** (`FLEURS vi_vn` 3.339h gồm toàn bộ clip train `>20s` ≤35s + `cv_other_curated` 0.663h tách nguồn/speaker khỏi `authorized_dev`, `CC-BY-4.0 / CC0-1.0`).
  - `core_vi_conv_datahive`: **0.195h** (`127` câu hội thoại thuần VI từ 5 cuộc train DataHive, `CC-BY-4.0` có consent huấn luyện AI).
  - `core_real_cs_datahive_verified`: **0.026h** (`11` câu CS thật DataHive xác minh đồng thuận span Anh giữa Qwen3 và Whisper large-v3, `CC-BY-4.0`).
  - *(Ghi chú: `control_native_en_librispeech` 2.595h `CC-BY-4.0` hợp chuẩn Kaggle nhưng **không** đưa vào baseline vì không phải CS).*

### 1.5. Giám sát (Supervision) và Giao thức Đánh giá nào đã thực sự được sửa?
1. **Đánh giá năng lực CS của hai teacher độc lập trên `interim_cs_quick` (65 câu CS đã nghe duyệt)**:
   - `Qwen3-ASR-0.6B`: WER **6.89%**, N-WER **5.84%**, nhưng **CS-WER = 41.59%**, Term Recall **72.38%**.
   - `faster-whisper large-v3`: WER **7.28%**, N-WER **7.08%**, nhưng **CS-WER = 14.16%**, Term Recall **88.57%**.
   - **Kết luận**: `Qwen3-ASR` tốt hơn ở tiếng Việt, còn `Whisper large-v3` vượt trội rõ rệt ở nhận dạng span tiếng Anh trong chuyển mã.
2. **Loại bỏ hoàn toàn tự gán nhãn ồn trên DataHive (`VietNote-78M` = 0 câu)**:
   - Xóa sạch **68 câu `<en>` ồn (0.115h)** do chính VietNote tự gán nhãn trong bản cũ (`<en>ling</en>`, `<en>sharkking</en>`, `<en>khoking</en>`, `<en>spaela</en>`, `<en>static</en>`, `<en>fair</en>`).
   - Thay bằng lọc đồng thuận hai teacher độc lập (`Qwen3-ASR-0.6B` + `Whisper large-v3`), yêu cầu span Anh chuẩn hóa của **cả hai teacher khớp hệt nhau**: thu được **127 câu thuần VI (0.195h)** + **11 câu CS sạch (0.026h, 12 span)**, và chuyển **313 câu** lệch/chỉ 1 teacher nghe ra từ Anh vào hàng đợi rà soát chọn lọc [datahive_en_selective_review.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/review/datahive_en_selective_review.csv).
3. **Kiểm toán tách biệt span Anh trên các tập CS hiện có**:
   - `core_real_cs_vimedcss` (50 câu spot-audit): ngữ cảnh y khoa hiếm khiến Qwen3 đạt N-WER 15.23% / CS-WER 92.50% (Recall 32.39%), Whisper large-v3 đạt N-WER 14.11% / CS-WER 68.75% (Recall 38.03%) → giữ nhãn `human:vimedcss` gốc.
   - `core_real_cs_vss` (1,087 câu): kiểm toán theo span tách ra **163 câu** đã duyệt tay (`tiny163`), **663 câu** `Qwen3` xác nhận đúng toàn bộ span tham chiếu, **1 câu** cả Qwen3+FW khớp hệt span trên phần còn lại, và **423 câu** lệch span/một phần.
4. **Sửa lỗi giao thức đánh giá `en_only` vs `intra_sentence_cs`**:
   - Cập nhật [vietnote_diag_ft_eval.py](file:///d:/code/ZAIC/gipbench/scripts/diagnostics/vietnote_diag_ft_eval.py) và [vietnote.py](file:///d:/code/ZAIC/gipbench/src/gipbench/dataset/ingest/vietnote.py) để câu thuần tiếng Anh (`LibriSpeech`, `L2-ARCTIC`) được phân loại `en_only` và **không** bị bọc `<en>...</en>` thành span CS; giữ nguyên 100% 6 tệp `SCORER_FILES` (`scorer_code_sha256 = 03b49673...`).
   - Chạy kiểm thử [test_vietnote_eval_protocol.py](file:///d:/code/ZAIC/gipbench/tests/test_vietnote_eval_protocol.py) (**3/3 pass**) và chấm lại dữ liệu `VE01 authorized_dev` đã lưu ([ve01_authorized_dev_rescore_fixed.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/ve01_authorized_dev_rescore_fixed.json)): `n_span = 0`, tách sạch `vi_only` WER (`9.72% → 10.55%`) và `en_only` WER (`0.75% → 1.75%`).

### 1.6. Thí nghiệm thích nghi Real-CS đầu tiên sẽ dùng dữ liệu nào?
Sử dụng hỗn hợp đối chứng minh bạch tại [conventional_real_cs_local](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/conventional_real_cs_local) (**4,841 câu / 10.004 giờ duy nhất / 1 epoch ảo**, đã dựng Lhotse `train_cuts.jsonl.gz` qua `mix_cuts.py` với `max_views=1`):
- **40.0% Real intra-sentence CS (`4.001h`)**: `core_real_cs_vss` (**1.989h**, ưu tiên `tiny163` + xác nhận span) + `core_real_cs_vimedcss` (**1.985h**) + `core_real_cs_datahive_verified` (**0.026h**). Tổng **1,535 câu CS, 2,415 span Anh, 1,095 thuật ngữ duy nhất**.
- **20.0% Natural VI conversation (`2.001h`)**: `core_vi_conv_datahive` (**0.195h**) + `core_vi_conv_vietspeech` (**1.083h**) + `core_vi_conv_vivoice` (**0.723h**).
- **40.0% Reliable VI read replay (`4.002h`)**: `core_vi_read_replay_4h` (**3.339h** FLEURS + **0.663h** CV_other curated).
- **0.0% LibriSpeech native EN**, **0.0% DataHive tự gán nhãn ồn**, **0 rò rỉ** với 6 bench khóa & mọi tập dev, **0 từ khóa cấm**.

### 1.7. Những pool chuyên biệt theo chiến lược nào đã sẵn sàng?
| Pool chiến lược | Giờ / Câu | Chồng lấn audio với pool lõi | Tình trạng & Ghi chú |
|---|---:|---|---|
| `strategy_accented_en_l2arctic` | **0.627h** (574) | Không (mới hoàn toàn) | **Sẵn sàng cục bộ** (`CC-BY-NC-4.0`, `en_only`, 4 speaker Việt-L1) |
| `strategy_rare_terms_entities` | **2.389h** (977) | Trùng audio với `vimedcss_cs` + `vss_cs` | **Sẵn sàng cục bộ** (term tần suất ≤4 & BPE ≥3 hoặc tên riêng `en_names.tsv`) |
| `strategy_confusables_cs` | **3.910h** (1,397) | Trùng audio với `vimedcss_cs` + `vss_cs` | **Sẵn sàng cục bộ** (thay thế `confusable_train@v3` vốn không chứa CS) |
| `strategy_distilled_cs_independent` | **0.030h** (12) | Trùng `datahive_cs` (11) + `vss_cs` (1) | **Sẵn sàng (nhỏ)** — cần chạy `fw_large_v3` bổ sung trên 663 câu VSS còn lại nếu muốn mở rộng |
| `strategy_quarantine_cs_om` | **1.735h** (730) | Không | **Cách ly** (chờ xác minh license & quyền video YT; dev tách riêng 0.289h) |
| `strategy_external_synth_zerospeech` | **0.732h** (235) | Không | **Cách ly** (chờ license text BlossomsAI & đánh giá phát âm) |
| `strategy_custom_tts_pilot` | **0.015h** (24) | Không | **Bị chặn mở rộng** (Whisper CS-WER 58.82%, Qwen3 CS-WER 105.88%; chờ 24/24 nghe mù) |
| `control_native_en_librispeech` | **2.595h** (713) | Không | **Chỉ dùng đối chứng/ablation** (đã gỡ nhãn `<en>` bọc toàn câu) |

### 1.8. Những hành động từ con người nào vẫn còn cần thiết?
1. **Quyết định/thủ tục quyền cloud cho dữ liệu CS thật (để đưa lên Kaggle)**: hoặc hoàn tất ghi nhận quyền bản ghi/chuyển cloud cho `vss_cs`/`vimedcss_cs`/`code_switch_OM`, hoặc triển khai **kế hoạch thu thập tự nguyện có đồng thuận** (Mục 4 bên dưới).
2. **Nghe duyệt mù 24 mẫu TTS pilot**: hoàn tất [zerotts blind_review.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/tts/zerotts_pilot/blind_review.csv) và [vieneu blind_review.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/tts/vieneu_pilot/blind_review.csv) trước khi sinh thêm synthetic TTS.
3. **Nghe duyệt người 130 câu dev CS chẩn đoán chưa duyệt & mở rộng `dev_v2_cs@1`**: rà soát [dev_diag_cs_human_verify.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_human_verify.csv) và [datahive_en_selective_review.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/review/datahive_en_selective_review.csv) (ưu tiên `dev` trước, giữ nguyên tắc không bắt buộc nghe duyệt 100% tập train).
4. **Theo dõi xin phép `VietPrism`**: vẫn giữ `pending_author_approval`.

---

## 2. Bảng Hỗn hợp Huấn luyện Đề xuất (Thí nghiệm Real-CS Đầu tiên)

*(Hỗn hợp mục tiêu cục bộ [conventional_real_cs_local](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/conventional_real_cs_local/verification.json): tổng **10.004 giờ duy nhất**, sai lệch ≤ 0.01 pp so với tỷ lệ công bố **40% Real CS / 20% VI Conv / 40% VI Read / 0% Native EN**).*

| Dataset / Pool | Loại giọng (`speech category`) | Giờ duy nhất | Chất lượng nhãn (`label quality`) | Đủ chuẩn Cloud (Kaggle) | Tỷ lệ lấy mẫu đề xuất |
|---|---|---:|---|---|---:|
| `core_real_cs_vss` (`vss_cs@v5`) | Real intra-sentence CS đa miền (YouTube) | **1.989h** | Khá (ưu tiên 163 câu người duyệt + 663 Qwen3 span-verified) | **Không** (chờ quyền YT) | **19.9%** |
| `core_real_cs_vimedcss` (`vimedcss_cs@v1`) | Real intra-sentence CS y khoa (YouTube) | **1.985h** | Cao (`human:vimedcss`, spot-audit 150 câu med WER 4.91%) | **Không** (chờ quyền YT/cloud) | **19.8%** |
| `core_real_cs_datahive_verified` | Real intra-sentence CS hội thoại tự phát | **0.026h** | Sạch (đồng thuận tuyệt đối span Anh Qwen3 + Whisper large-v3) | **Có** (`CC-BY-4.0`) | **0.3%** |
| `core_vi_conv_vietspeech` | Hội thoại VI tự nhiên đa vùng miền | **1.083h** | Khá (`upstream`, spot-audit 30 câu Whisper WER 8.03%) | **Không** (chờ provenance) | **10.8%** |
| `core_vi_conv_vivoice` | Hội thoại VI đa kênh (đã lọc bỏ sách nói) | **0.723h** | Cao (`upstream`, spot-audit 30 câu Whisper WER **1.97%**) | **Không** (`CC-BY-NC-SA`) | **7.2%** |
| `core_vi_conv_datahive` | Hội thoại VI tự nhiên (kênh caller/callee) | **0.195h** | Cao (đồng thuận Qwen3 + Whisper large-v3, `pair_wer <= 0.20`) | **Có** (`CC-BY-4.0`) | **2.0%** |
| `core_vi_read_replay_4h` (`FLEURS` + `CV_other`) | Đọc VI chuẩn (gồm 34 clip `>20s`, 0.214h) | **4.002h** | Cao (`human` FLEURS + CV27 lọc 2 teacher; spot WER 4.69%) | **Có** (`CC-BY-4.0` / `CC0`) | **40.0%** |
| **Tổng hỗn hợp Real-CS (`conventional_real_cs_local`)** | **40.0% CS + 20.0% VI Conv + 40.0% VI Read** | **10.004h** | **0 tự gán nhãn VietNote · 0 rò rỉ bench/dev** | **4.224h** lên thẳng Kaggle | **100.0%** |

---

## 3. Đơn giản hóa Quản trị Nghiên cứu (4 Giai đoạn)

1. **Giai đoạn 1 — Data Foundation *(Hiện tại — Đã cơ bản hoàn tất cho thí nghiệm thăm dò cục bộ)***:
   - Duy nhất 1 chỉ mục nguồn [corpus_manifest_index.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/corpus_manifest_index.json) tách bạch 2 cờ `local_train_ok` và `kaggle_cloud_ok`.
   - Áp dụng nhất quán chính sách phân tầng nguồn gốc (`vietnote_curation_policy.yaml`): chỉ yêu cầu kiểm tra tự động + spot-audit đại diện cho `existing_supervised`, **bỏ cổng hành chính dư thừa** trong [readiness.py](file:///d:/code/ZAIC/gipbench/src/gipbench/model/readiness.py#L61-L95) vốn đòi hỏi tệp JSON duyệt tay 100% từng dòng và `speakers_verified=True` cho cả `FLEURS` không có speaker ID upstream; **giữ nguyên 100%** kiểm tra bản quyền/quyền chuyển cloud, cổng chống rò rỉ (`clean_pool` + acoustic + `reserved_terms`), và ngưỡng khẳng định `dev_v2_cs@1` (≥1,500 câu, ≥4 domain, ≥100 speaker).
2. **Giai đoạn 2 — Conventional CS Fine-tuning**:
   - Chạy **1 thí nghiệm có kiểm soát duy nhất** trên `conventional_real_cs_local` (10.004h/epoch, `warm_step=0`, `base_lr=0.0005–0.0010`, 0% LibriSpeech, đối chứng với `VietNote-78M` pretrained & `VE01`), kèm quét `WiSE-FT` (`α ∈ {0.25, 0.5, 0.75}`).
3. **Giai đoạn 3 — Controlled Strategy Experiments**:
   - Đánh giá tách biến từng pool chiến lược đã chuẩn bị riêng: Accented EN (`strategy_accented_en_l2arctic`), Rare-term/Entity oversampling (`strategy_rare_terms_entities`), Confusables CS (`strategy_confusables_cs`), Encoder freezing / Predictor+Joiner FT, và chỉ mở rộng TTS/Distillation nếu vượt ngưỡng pilot.
4. **Giai đoạn 4 — Final Evaluation**:
   - Chốt công thức đơn giản nhất đạt chuẩn trên `dev_v2_vi@1` + `dev_v2_cs@1` (paired cluster bootstrap CI95), sau đó mới mở khóa chấm 1 lần trên 6 benchmark khóa.

---

## 4. Kế hoạch Thu thập Dữ liệu CS Có Đồng thuận (Mở khóa Kaggle Cloud)

Vì mọi nguồn YouTube (`VSS`, `ViMedCSS`, `code_switch_OM`) đều vướng quyền chuyển cloud, để có **≥ 4–8 giờ Real CS sạch hợp lệ cho Kaggle**:
1. **Đặt thu âm tự phát có consent (`DataHive Custom Collection` hoặc tuyển 30–50 cộng tác viên song ngữ Việt–Anh)**:
   - Giao thức: hội thoại 2 người tự nhiên theo cặp chủ đề (`tech`, `finance`, `business`, `edu`, `daily`, `medical`) trên 2 kênh tách biệt, mỗi người ký văn bản đồng ý phân phối nghiên cứu + train cloud (`CC-BY-4.0`), ghi âm 16 kHz+ FLAC/WAV, thời lượng lượt tự nhiên 5–30s (bao gồm clip `>20s`).
   - Mục tiêu pilot: **4–6 giờ** từ ≥40 người nói để tách tối thiểu **2h** bổ sung cho `dev_v2_cs@1` (tách speaker hoàn toàn) và **4h** train sạch lên Kaggle.
2. **Quy trình giám sát tiết kiệm công người**: chạy VAD + 2 teacher (`Whisper large-v3` làm chính cho CS + `Qwen3-ASR` cho tiếng Việt), chỉ chuyển người rà soát 100% phần `dev_v2_cs@1` và các câu lệch span Anh trên phần `train`.

---

## 5. Phán quyết Sẵn sàng (Readiness Verdict)

- **Thử nghiệm thích nghi Real-CS có ý nghĩa đầu tiên ở quy mô CỤC BỘ (Local GPU / máy nghiên cứu đã cấp quyền)**: **SẴN SÀNG NGAY (`READY`)**. Đã có sẵn hỗn hợp **10.004h** (`4.001h` CS thật đa miền + `2.001h` hội thoại VI + `4.002h` đọc VI, 0% EN bản ngữ gây nhiễu, 0% pseudo-CS ồn, 0 rò rỉ), kèm tập đánh giá chẩn đoán tách nguồn (`dev_v2_vi@1`, `dev_interim_cs@1`, `dev_diag_cs_source_disjoint`, `dev_diag_datahive_conv_vi`) và giao thức chấm tách biệt `en_only` vs `intra_sentence_cs`.
- **Thử nghiệm thích nghi Real-CS trên KAGGLE CLOUD**: **CHƯA SẴN SÀNG CHO MỤC TIÊU CS (`BLOCKED ON CLOUD RIGHTS FOR REAL CS`)**. Bundle Kaggle đã dựng sẵn sạch 100% (`4.224h`, `bundle.zip` 223.08 MB) nhưng chỉ chứa **0.026h (0.62%)** CS thật hợp chuẩn cloud; **không** được đánh tráo LibriSpeech EN bản ngữ thay cho CS thật. Cần hoàn tất quyền chuyển cloud hoặc thu thập 4h CS có đồng thuận trước khi chạy thích nghi CS trên Kaggle.
