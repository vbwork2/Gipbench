# Báo cáo Chốt Quyền Truy cập Dữ liệu & Phương án Thí nghiệm Real-CS Đầu tiên — VietNote-78M

- **Kho mã nguồn**: `https://github.com/vbwork2/Gipbench` · **Nhánh**: `feature/zip-ft`
- **Tài liệu nền giữ nguyên**: [VIETNOTE_DATA_FOUNDATION_REPORT.md](file:///d:/code/ZAIC/gipbench/reports/VIETNOTE_DATA_FOUNDATION_REPORT.md) · [corpus_manifest_index.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/corpus_manifest_index.json)
- **Hồ sơ mới đã tạo**:
  - Sổ quyền huấn luyện & cloud: [training_access_rights.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/training_access_rights.json)
  - Kiểm toán dev CS 202 câu & hàng đợi DataHive: [dev_diag_cs_quality_audit.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_quality_audit.json) · [dev_diag_cs_human_verify.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_human_verify.csv)
  - Kết quả đo thực nghiệm GPU cục bộ RTX 3050: [rtx3050_probe_report.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/rtx3050_probe_report.json)
  - Cấu hình fine-tuning chuẩn (chưa chạy): [vietnote_ve02_real_cs.yaml](file:///d:/code/ZAIC/gipbench/configs/model/experiments/vietnote_ve02_real_cs.yaml)

---

## 1. Kho dữ liệu khả dụng cuối cùng theo nhóm (`audio_sha256` duy nhất)

*(Bảo toàn nguyên vẹn hỗn hợp 10.004h và các pool chiến lược tách biệt; 0 nhân bản audio.)*

| Nhóm dữ liệu | Giờ duy nhất | Thành phần | Ghi chú sử dụng |
|---|---:|---|---|
| **Real intra-sentence CS (Lõi)** | **9.988h** | `core_real_cs_vimedcss` (**5.952h**), `core_real_cs_vss` (**4.010h**), `core_real_cs_datahive_verified` (**0.026h**) | Chỉ **0.026h** đủ chuẩn Kaggle; **9.962h** vướng quyền ghi âm YouTube gốc |
| **Hội thoại VI tự nhiên (Lõi)** | **8.497h** | `core_vi_conv_distill_vss` (**5.018h**), `core_vi_conv_vietspeech` (**1.794h**), `core_vi_conv_vivoice` (**1.490h**, đã lọc bỏ 558 câu sách nói), `core_vi_conv_datahive` (**0.195h**) | Chỉ **0.195h** (DataHive) đủ chuẩn Kaggle |
| **Đọc VI chuẩn replay (Lõi)** | **4.002h** | `core_vi_read_replay_4h` (`FLEURS vi_vn` **3.339h** gồm 34 clip `>20s` + `CV27 other` **0.663h**) | **100% đủ chuẩn Kaggle & cục bộ** |
| **Pool chiến lược & đối chứng (Tách riêng)** | **3.222h** *(không trùng lõi)* + **6.329h** *(lọc trùng audio với lõi)* | Mới/tách biệt: `control_native_en_librispeech` (**2.595h**, đối chứng EN), `strategy_accented_en_l2arctic` (**0.627h**, `en_only` 4 speaker Việt-L1). Giao thoa audio với lõi: `strategy_confusables_cs` (**3.910h**), `strategy_rare_terms_entities` (**2.389h**), `strategy_distilled_cs_independent` (**0.030h**) | **Không** trộn vào baseline conventional đầu tiên |
| **Kho đọc VI bổ sung cục bộ** | **13.956h** | `pool/vivos_train@v3` (`CC-BY-NC-SA-4.0`) | Dùng cục bộ phi thương mại |
| **Cách ly (`Quarantined`)** | **2.482h** | `strategy_quarantine_cs_om` (**1.735h**, train), `strategy_external_synth_zerospeech` (**0.732h**), `strategy_custom_tts_pilot` (**0.015h**, 24 mẫu chưa nghe) | **0.000h** trong mọi tập train |
| **Bị chặn / Chờ duyệt** | **0.000h** | `VietPrism` (`pending_author_approval`), `CanVEC` (tác giả chặn audio), `ViMD` (chỉ giữ cho `dev_v2_vi@1`) | Chưa sử dụng |

---

## 2. Số giờ thực sự đủ chuẩn Kaggle vs Huấn luyện cục bộ

### 2.1. Option A — Kaggle Cloud (`kaggle_core` vs `kaggle_all`)
- **Dữ liệu lõi sạch, hợp chuẩn cloud**: **`4.2239h`** (`DataHive CS` **0.0264h** + `DataHive VI` **0.1952h** + `FLEURS/CV27 read VI` **4.0023h**).
- **Tổng hợp chuẩn Kaggle (kể cả đối chứng)**: **`6.8184h`** (thêm `2.5945h` LibriSpeech `CC-BY-4.0` — chỉ là EN bản ngữ, không phải CS). Ngoài ra có **`0.6267h`** `L2-ARCTIC` (`CC-BY-NC-4.0`) hợp pháp tải/xử lý cloud phi thương mại có ghi nguồn, nhưng là `en_only` và dính điều khoản `NC`.
- **Thực chất CS trên Kaggle**: Chỉ có **`0.0264h`** (11 câu) — **thiếu hụt `3.9736h`** so với mục tiêu pilot `4.0h`.
- **Quyết định gói Kaggle**: **KHÔNG** nộp [bundle.zip](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/kaggle_authorized_corpus/bundle.zip) (`4.224h` với chỉ `0.026h` CS) làm thí nghiệm thích nghi CS vì không có giá trị khoa học cho CS. Tìm kiếm mở rộng trên HuggingFace (`doof-ferb/LSVSC`, `leduckhai/VietMed`, `speechcolab/gigaspeech2`, `sarulab-speech/yodas2_sidon`, `LEMAS-Project`, `vlsp2020_vinai_100h`, `VNAVC`) cũng xác nhận **chưa có** bộ Real-CS Việt–Anh `CC-BY-4.0/CC0` thu âm trực tiếp có đồng thuận nào (`>=1h`) ngoài DataHive.

### 2.2. Option B — Huấn luyện cục bộ (trong hỗn hợp `10.0039h` & toàn kho)
Việc tránh đưa lên cloud **không** tự động hợp thức hóa quyền huấn luyện cục bộ. Tách bạch rõ mức pháp lý trong hỗn hợp **`10.0039h`**:
- **`4.2239h` (`42.2%`) sạch hoàn toàn (nguồn cấp 1 có đồng thuận + `CC-BY-4.0`/`CC0-1.0`)**: `core_vi_read_replay_4h` (**4.0023h**) + `core_vi_conv_datahive` (**0.1952h**) + `core_real_cs_datahive_verified` (**0.0264h**).
- **`5.7801h` (`57.8%`) có license nghiên cứu trên card, NHƯNG quyền bản ghi YouTube/MXH gốc chưa được giải quyết**: `vss_cs` (**1.9894h**) + `vimedcss_cs` (**1.9847h**) + `vietspeech_conv` (**1.0834h**) + `vivoice_conv` (**0.7226h**). *(Không chứa `code_switch_OM` vốn bị cách ly hoàn toàn vì không có license).*
- Toàn kho cục bộ (`local_usable`): **`39.6656h`** (chỉ **`18.1803h`** sạch quyền nguồn cấp 1 gồm `4.2239h` lõi + `13.9564h` VIVOS `CC-BY-NC-SA-4.0` + `0.6267h` L2-ARCTIC `CC-BY-NC-4.0` nếu tính phi thương mại + `2.5945h` LibriSpeech).

---

## 3. Phân tích quyền & bằng chứng còn thiếu (4 trục pháp lý)

*(Lưu ý: Đặt dataset Kaggle ở chế độ **Private** không miễn trừ bản quyền YouTube hay điều khoản ToS của Kaggle vốn yêu cầu người tải lên phải sở hữu quyền lưu trữ/phân phối hợp lệ.)*

| Nguồn dữ liệu | Quyền bản ghi gốc (Recording rights) | License trên Dataset Card | Quyền train cục bộ (Local) | Quyền chuyển Cloud (Kaggle) | Bằng chứng / Giấy phép còn thiếu |
|---|---|---|---|---|---|
| **`VietSuperSpeech`** | Chưa rõ (crawl từ các kênh YouTube bên thứ 3) | README ghi `MIT` (YAML card trống) | Chỉ nghiên cứu nội bộ; **rủi ro quyền gốc YouTube** | **Chặn** (`NO`) | Chấp thuận chủ kênh/YouTube hoặc thẩm định pháp lý tổ chức về khai thác dữ liệu nghiên cứu |
| **`ViMedCSS`** | Chưa rõ (crawl >13.000 video y khoa YT; bộ từ điển Meddict thuộc VinUni) | `CC-BY-4.0` + cảnh báo: *"verify usage rights before redistribution or commercial use"* | Chỉ nghiên cứu học thuật; người dùng tự chịu trách nhiệm xác minh quyền audio | **Chặn** (`NO`) | Xác nhận bằng văn bản từ tác giả về phạm vi quyền audio YouTube và phép đưa lên cloud |
| **`VietSpeech`** | Chưa rõ (gated, gom từ *"variety of social resources"*, không có consent form) | `Apache-2.0` (gated) | Tạm dùng nghiên cứu; **thiếu provenance nguồn gốc** | **Chặn** (`NO`) | Tài liệu nguồn gốc từ MMLab-UIT chứng minh quyền thu/chia sẻ audio sang nền tảng thứ 3 |
| **`viVoice`** | Chưa rõ (gated, cắt từ 186 kênh YouTube; đã loại sách nói) | `CC-BY-NC-SA-4.0` (`research purposes only`) | Nghiên cứu phi thương mại + `ShareAlike` (còn rào YT gốc) | **Chặn** (`NO`) | Giới hạn `NC-SA`; cần quyền từ chủ kênh YouTube nếu muốn rời máy cục bộ |
| **`code_switch_OM`** | Chưa rõ (stream AAC từ kênh YT gaming/tài chính) | **Không có license (`unresolved`)** | **Cấm / Cách ly (`0h` trong train)** | **Chặn** (`NO`) | Cần tác giả cấp license chuẩn + quyền chủ kênh YouTube + rà soát nhãn |
| **`L2-ARCTIC`** | **Đã có consent** (Texas A&M PSI Lab thu trực tiếp 4 người nói Việt-L1) | `CC-BY-NC-4.0` | **Hợp lệ phi thương mại** (`en_only`, không phải CS) | **Hợp lệ phi thương mại nếu ghi nguồn** *(nhưng loại khỏi CS bundle vì 0h CS + `NC`)* | Xin phép riêng Texas A&M chỉ khi dùng mục đích thương mại |
| **`VietPrism`** | Chờ tác giả | Hạn chế (chờ cấp phép) | **Pending author approval** | **Pending author approval** | Văn bản đồng ý của tác giả (`pending_author_approval`) |

---

## 4. Chất lượng tập dev chẩn đoán CS (`202` câu / `0.4551h`) & DataHive Review Queue

Kết quả chạy `Qwen3-ASR-0.6B` + `faster-whisper large-v3` trên **202/202** câu [dev_diag_cs_source_disjoint.jsonl](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl) ([dev_diag_cs_quality_audit.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_quality_audit.json)):

| Phân nhóm trong dev | Số câu (Giờ) | Duyệt người | Qwen3 WER / N-WER / CS-WER / Recall | Whisper large-v3 WER / N-WER / CS-WER / Recall | Nhận xét & xử lý |
|---|---:|---:|---|---|---|
| `vimedcss_medical_candidates` | 72 (0.1453h) | **72** (`100%`) | 19.91% / 15.26% / 72.00% / 35.83% | 24.29% / 20.14% / 70.67% / 40.83% | **Giữ nguyên 100%**: từ y khoa khó khiến cả 2 teacher đều rớt mạnh, không được bác bỏ theo đồng thuận teacher |
| `code_switch_om_holdout` (`om:agree_3`) | 87 (0.2058h) | 0 | 12.91% / 8.78% / 45.00% / 62.40% | **9.45% / 8.21% / 19.12% / 81.40%** | Chất lượng cao, Whisper khớp span rất sát |
| `code_switch_om_holdout` (`merge_deepseek` / `merge_glm`) | 34 (0.0832h) | 0 | 22.14% / — / — | ~25.7% / — / **CS-WER 41–53%** / Recall 54–56% | Có câu Whisper ảo giác `"Hãy subscribe kênh Ghiền Mì Gõ"` (3 câu) hoặc sai span |
| `datahive_dev_cs` | 9 (0.0208h) | 0 | **0.00% / 0.00% / 0.00% / 100.0%** | 21.24% / 21.70% / 14.29% / 100.0% | Sạch `CC-BY-4.0`, cần người xác nhận |
| **Tổng cộng (`130` câu chờ duyệt)** | **202 (0.4551h)** | **72** | **51.98%** Term Recall (275/529 span) | **65.41%** Term Recall (346/529 span) | Không xem đồng thuận teacher là ground truth |

Phân tầng rà soát người trong [dev_diag_cs_human_verify.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_human_verify.csv) (đối với **130 câu `human_verified=False`**, `0.3099h`):
- **Tier 1 (`tier1_dual_teacher_span_agree`)**: **28 câu** (`0.0678h`: 23 OM + 5 DataHive) — cả 2 teacher khớp 100% span & WER thấp (kiểm tra nhanh).
- **Tier 2 (`tier2_whisper_span_agree`)**: **37 câu** (`0.0887h`, OM) — Whisper khớp 100% span, Qwen3 ghi phiên âm Việt hóa.
- **Tier 3 (`tier3_needs_human_listening`)**: **65 câu** (`0.1534h`: 61 OM + 4 DataHive) — **bắt buộc nghe duyệt trực tiếp** trước khi dùng chọn checkpoint.

**Tiềm năng cứu vãn thêm Real-CS hợp chuẩn Kaggle từ DataHive ([datahive_en_selective_review.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/review/datahive_en_selective_review.csv))**:
Trong `313` câu (`0.5294h`) đang cách ly ngoài tập train, có **`137` câu (`0.2250h`)** `Whisper large-v3` nghe ra span tiếng Anh, trong đó **`20` câu (`0.0487h`)** có `teacher_pair_wer <= 0.25` và **`41` câu (`0.0923h`)** có `teacher_pair_wer <= 0.35`. Đủ nhỏ để rà tay nhanh nếu muốn mở rộng thêm `CC-BY-4.0` CS, nhưng tuyệt đối chưa đưa vào train trước khi duyệt.

---

## 5. Môi trường thực thi & Kết quả Probe thực nghiệm RTX 3050

- **Kiến trúc công thức gốc**: `finetune.py` bước optimizer trực tiếp từng batch (**không** hỗ trợ `gradient_accumulation` nếu không viết lại vòng lặp). Chúng tôi giữ nguyên framework Icefall và chỉ thêm cờ tùy chọn tương thích ngược `--warm-step`, `--log-interval`, `--max-steps` vào [vietnote_logged_cli.py](file:///d:/code/ZAIC/gipbench/scripts/diagnostics/vietnote_logged_cli.py).
- **Kết quả đo live 12 bước trên RTX 3050 Laptop (4,096 MiB, WSL2 CUDA 13.2, `torch 2.15.0+cu132`, `k2 1.24.4`)** với chính tập `10.004h` (`4,841/4,841` cuts giữ trọn vẹn đến `30.12s`, `warm_step=0`, `PerturbSpeed` + `SpecAugment`) trong [rtx3050_probe_report.json](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/rtx3050_probe_report.json):

| Cấu hình thử nghiệm | Trạng thái (`12` bước) | Peak Alloc / Reserved VRAM | Tốc độ (s/bước) | Audio TB/batch | Ước tính / 1 epoch (`10.0h`) | Nhận định |
|---|---|---:|---:|---:|---:|---|
| `fp32_dur32_utt32` (`fp32`, `max_dur=32`) | **Pass** (hữu hạn 12/12) | `2175.2 / 2932.0 MB` | `1.198s` | `24.72s` | `1,457` bước · **`29.1 phút`** | An toàn tuyệt đối nếu tránh FP16 |
| `fp16_dur32_utt32` (`fp16`, `max_dur=32`) | **Pass** (`grad_scale=2.0`) | `2095.2 / 2662.0 MB` | `0.992s` | `25.25s` | `1,427` bước · **`23.6 phút`** | Ổn định, tiết kiệm VRAM nhất |
| **`fp16_dur48_utt32` (`fp16`, `max_dur=48`)** | **Pass** (`grad_scale=2.0`, 0% clip) | **`2561.7 / 3132.0 MB`** | **`1.198s`** | **`39.01s`** | **`923` bước · `18.4 phút`** | **Khuyến nghị tối ưu (dư ~964 MB VRAM vật lý)** |
| `fp16_dur64_utt32` (`fp16`, `max_dur=64`) | Pass nhưng tràn RAM host | `2955.2 / 4488.0 MB` | `1.397s` | `48.07s` | `749` bước · `17.4 phút` | **Không dùng** (`reserved > 4096 MB` tràn WDDM shared memory) |

- **Môi trường khuyến nghị**: **Option B — RTX 3050 Cục bộ (`fp16`, `max_duration=48`)** (~**55.2 phút cho 3 epochs**), với dự phòng an toàn tuyệt đối **`fp32`, `max_duration=32`** (~87 phút/3 epochs). **Option A — Kaggle** bị khóa do thiếu dữ liệu Real-CS hợp chuẩn cloud.

---

## 6. Hỗn hợp huấn luyện & Cấu hình Fine-tuning chuẩn (Chưa chạy)

### 6.1. Hỗn hợp cụ thể được bảo toàn ([conventional_real_cs_local](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/mixtures/conventional_real_cs_local/verification.json))
- **Tổng**: **`10.0039h`** (`4,841` câu, `1,535` câu CS, `2,415` span Anh, `1,095` thuật ngữ duy nhất, `max_sec=30.12s`, 0 rò rỉ bench/dev, 0 từ khóa cấm).
- **Thành phần**: **39.99% Real CS** (`4.0005h`: VSS CS 1.9894h + ViMedCSS CS 1.9847h + DataHive CS 0.0264h) + **20.00% Hội thoại VI** (`2.0011h`: VietSpeech 1.0834h + viVoice 0.7226h + DataHive VI 0.1952h) + **40.01% Đọc VI replay** (`4.0023h`: FLEURS 3.3391h + CV27 0.6632h) + **0% LibriSpeech** + **0% nhãn ồn DataHive**.

### 6.2. Cấu hình thí nghiệm đối chứng chuẩn ([vietnote_ve02_real_cs.yaml](file:///d:/code/ZAIC/gipbench/configs/model/experiments/vietnote_ve02_real_cs.yaml))
- **Checkpoint gốc**: `models/vietnote78/pytorch/pretrained.pt` (fine-tuning toàn phần; **không** TTS, **không** distillation, **không** selective freezing, **không** REA, **không** weight-space intervention).
- **Siêu tham số**: `use_fp16: true`, `max_duration: 48`, `gradient_accumulation: 1`, `optimizer: ScaledAdam`, `base_lr: 0.0005`, `warm_step: 0` (qua `--warm-step 0`, giữ `simple_loss_scale=0.5`, `pruned_loss_scale=1.0`), `lr_batches: 100000`, `lr_epochs: 100`, `num_buckets: 8`, `num_epochs: 3`, `save_every_n: 450`, `seed: 0`.
- **Lọc thời lượng & Augmentation**: `min_utt_duration: 1.0`, `max_utt_duration: 32.0` (giữ 100% clip `>20s`); `on_the_fly_feats: true` → `PerturbSpeed(factors=[0.9, 1.1], p=2/3)`, `enable_spec_aug: true` (`time_warp_factor=80`, `num_frame_masks=10`, `features_mask_size=27`, `num_feature_masks=2`, `frames_mask_size=100`), `enable_musan: false`.
- **Quy tắc chọn checkpoint**: Giữ `dev/dev_v2_vi@1` (`ΔVI WER <= +0.30 pp`), chọn CS trên `dev/dev_interim_cs@1` (323 câu) + phần đã xác minh của `dev_diag_cs_source_disjoint` (chấm tách biệt `intra_sentence_cs` với `vi_only` / `en_only` trên offline & streaming FP32/INT8); **cấm tuyệt đối** đụng các benchmark khóa.

---

## 7. Hành động cần thiết từ người dùng

1. **Chốt quyết định pháp lý cục bộ (`5.7801h`)**: Xác nhận liệu có chấp thuận sử dụng nghiên cứu nội bộ cục bộ phần `vss_cs + vimedcss_cs + vietspeech + vivoice` dù quyền bản ghi YouTube/MXH gốc chưa được giải tỏa hoàn toàn hay không.
2. **Duyệt tay 65 câu `tier3` (và kiểm nhanh 65 câu `tier1/2`)** trong [dev_diag_cs_human_verify.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/eval/dev_diag_cs_human_verify.csv) (~15–20 phút nghe) trước khi dùng tập dev chẩn đoán 202 câu này để chọn checkpoint.
3. **Để mở khóa Kaggle (`>= 4h` Real CS)**: Triển khai thu âm song ngữ tự nguyện có văn bản đồng thuận (hoặc hoàn tất giấy phép chuyển cloud từ chủ nguồn + theo dõi đơn xin `VietPrism`); có thể rà nhanh `20–41` câu DataHive trong [datahive_en_selective_review.csv](file:///d:/code/ZAIC/gipbench/data/work/vietnote/corpus/review/datahive_en_selective_review.csv) để lấy thêm ~0.05–0.09h CS sạch `CC-BY-4.0`.

---

## 8. Phán quyết Trực diện (GO / NO-GO)

- **Option A — Chạy thích nghi Real-CS trên Kaggle Cloud**: **`NO-GO`** (chỉ có `0.0264h` Real-CS đủ chuẩn cloud, thiếu `3.9736h`; cấm chạy gói `4.224h` làm thí nghiệm CS).
- **Option B — Chạy thí nghiệm Real-CS đầu tiên trên RTX 3050 Cục bộ**: **Về kỹ thuật & hỗn hợp dữ liệu = SẴN SÀNG (`fp16`, `max_duration=48`, 55 phút/3 epochs)**, nhưng **Phán quyết thực thi ngay = `NO-GO (CHỜ CHỐT 2 CỔNG CON NGƯỜI)`**:
  1. **Chỉ chuyển thành `GO` ngay lập tức** sau khi bạn xác nhận **(a)** cho phép chạy nghiên cứu nội bộ cục bộ trên phần `5.7801h` nguồn YouTube/MXH và **(b)** hoặc hoàn tất nghe duyệt 65 câu `tier3` trong `dev_diag_cs_human_verify.csv`, hoặc đồng ý chọn checkpoint tạm thời trên `dev/dev_interim_cs@1` + `72` câu `vimedcss` đã duyệt người trong lúc hoàn thiện phần còn lại của tập dev chẩn đoán.
