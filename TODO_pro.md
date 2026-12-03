# TODO_pro: nâng độ chính xác VietNote cho tiếng Việt phổ thông, code-switching và giọng vùng miền

Cập nhật: 30/11/2026 · Nhánh `feature/zip-ft` @ `b8ffd8f` · Model chính: VietNote-Zipformer-78M. Hai bản FT đang có: **Full FT** = `ve02_ep1_avg_wise065`, **Upper FT** = `ve03a_wise065` (đóng băng `encoder_embed` + stack 0–2).

Nguồn số liệu: [kết quả FT](reports/VIETNOTE_CS_FT_RESULTS.md) · [hybrid](reports/VIETNOTE_HYBRID_FUSION_VERIFICATION.md) · [G0/C0/C1](reports/VIETNOTE_FULL_BENCHMARK_REPORT.md) · [3 bộ HF](reports/VIETNOTE_HF_BENCHMARK_COMPARISON.md) · [bản thảo đã sửa (seen/unseen, S+D)](reports/paper_orchestra/benchmark_comparison/vietnote_finetune_cs_vi_revised.md) · [vùng giọng, đo 30/11](data/work/vietnote/analysis/region_dev_v2_vi/report.md).

Quan hệ với file khác: [TODO.md](TODO.md) (đường tới FT đáng tin, nền GipFormer) và [TODO_rea.md](TODO_rea.md) (cơ chế GipFormer) giữ nguyên. File này là danh sách việc cho VietNote từ 30/11.

Cách dùng: làm từ trên xuống. **P0** là tuần 1, không cần dữ liệu mới hay nhiều ngày GPU. Tick `[x]` khi đạt dòng **Xong khi**. **👤** là việc chỉ bạn quyết định hoặc làm được. Dòng **Code** ghi file và lệnh để giao cho agent; trước khi giao, đọc mục 2 (luật mới) và mục 9 (instruction cho agent).

> **Chốt 01/12 theo đề xuất (bạn xác nhận).** Hạn chót **≤ 1 tuần (tới 07/12/2026)**. Bàn giao: **(1) một model CPU/on-device** (VietNote đơn lẻ) và **(2) hệ tốt nhất, cho phép hybrid với Whisper trên GPU**. Nghe duyệt khoảng **50 câu/ngày**, nên tuần này chỉ kịp 130 câu dev CS v0. Các cổng ở Phụ lục A, vai trò `code_switch_OM` (chỉ đánh giá) và bảng mục 11 đã chốt. Ngoài phạm vi tuần này: dev CS v1 (≈ 600 câu), C2, thu âm, dữ liệu giọng mới. Mọi số CS trên dev mới vì vậy chỉ mang tính gợi ý, ghi rõ trong báo cáo. Kế hoạch theo ngày ở **mục 10**.

---

## 0 · Hiện trạng (đọc 2 phút)

### 0.1 Bảng số chính

Offline FP32, modified beam search beam 4, 4 luồng, batch 1, profile `gipbench_strict_v1`. "—" là chưa đo.

| Hệ | G0 WER | C1 WER | C1 CS-WER | C1 CS-WER (S+D) | C1 Term recall | C0 tách video CS-WER | dev_v2_vi WER | VietMed WER | GigaSpeech2 WER |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gipformer 1.5 | 15.21 | 24.66 | 70.25 | 56.37 | 39.57 | 105.88 | — | 12.43 | 6.37 |
| Whisper large-v3 | 27.55 | 35.51 | 53.91 | 41.36 | 53.59 | 90.12 | — | 41.65 | 12.66 |
| VietNote Base | 17.94 | 25.87 | 54.59 | 40.58 | 53.82 | 82.35 | 9.20 | 13.56 | 9.62 |
| Full FT | 17.60 | 25.10 | 54.15 | 41.71 | 53.16 | 80.00 | 9.14 | 13.77 | 8.98 |
| Upper FT | 17.68 | 25.06 | 53.29 | 41.60 | 52.83 | 80.94 | 9.16 | 13.91 | 9.05 |
| Hybrid `align_splice` (Full FT + Whisper) | 17.46 | 24.13 | 46.61 | 36.26 | 58.76 | 67.53 | — | 14.50 | 8.33 |

Trên các tập dev dùng để chọn model:

| Hệ | `dev_interim_cs` CS-WER (cùng nguồn VSS với train) | `dev_diag_cs_verified` 72 câu CS-WER (tách nguồn) | Token Latin phát sinh / 100 câu thuần Việt (`dev_v2_vi_strat300`) |
| --- | ---: | ---: | ---: |
| Base | 39.09 | 74.67 | 0.67 |
| Full FT | 29.09 | 77.33 | 0.67 |
| Upper FT | 25.45 | 74.67 | 1.33 |
| Whisper large-v3 | 13.27 | 72.00 | 4.67 |
| Hybrid `align_splice` | 18.36 | 64.00 | 2.67 |

### 0.2 Sáu kết luận đã có bằng chứng

1. **FT 10 giờ thắng lớn trên dev cùng nguồn nhưng không chuyển được sang miền mới.** Trên C1, CI của ΔCS-WER chứa 0. CS-WER (S+D) tăng (Full FT +1.13 [+0.03, +2.09]). Term recall giảm (Upper FT −1.00 [−2.05, 0.00]). Upper FT giảm 68 lỗi chèn nhưng tăng 33 lỗi xoá. 81% lượt thuật ngữ của C1 (1 713/2 105) chưa gặp trong dữ liệu FT; nhóm này mất 23 lượt đúng. Nhóm đã gặp chỉ được +2 lượt trên C1, trong khi được +18 trên dev. Chọn checkpoint trên `dev_interim_cs` là chọn theo thiên lệch nguồn.
2. **Lợi ích CS thật nằm ở hybrid với Whisper.** So với Base: C1 CS-WER −7.98 [−10.38, −5.66], Term recall +4.9; C0 tách video −14.82 [−25.89, −5.77]; G0 WER −0.48. Cái giá: Whisper RTF ≈ 0.2 trên GPU. Token Latin phát sinh trên lát G0 thuần Việt tăng 3.03 → 4.51 / 100 câu. VietMed (audio 8 kHz) WER +0.94, vì Whisper sụp ở băng hẹp. Bộ ghép chỉ nhìn chữ, nên đôi khi chép đè từ đúng của VietNote bằng bản sai của Whisper (`instance` → `instant`).
3. **Tiếng Việt phổ thông: FT giữ được nhưng chưa kéo lên.** G0 −0.34, `dev_v2_vi` −0.06, GigaSpeech2 −0.64 (cải thiện thật). Y khoa xấu đi: VietMed +0.21 / +0.35, C0 S+D +1.5 / +1.9 điểm. VietNote còn kém Gipformer 1.5 trên mọi bộ phổ thông, trừ FLEURS (FLEURS nằm trong dữ liệu pretrain của VietNote). Gipformer có thể trùng nguồn với G-Group (`known_possible`), nên khoảng cách trên G0 bị phóng đại một phần.
4. **Giọng vùng miền (đo 30/11, mục 6 và Phụ lục B).** Trên `dev_v2_vi@1` (ViMD valid, 1 691 câu): Trung 11.45%, Nam 9.20%, Bắc 7.47%. Khoảng cách Trung − Bắc là +3.98 [+2.95, +4.97] (CI theo cụm người nói), Nam − Bắc là +1.73 [+0.81, +2.87]. FT không thu hẹp khoảng cách (Upper FT còn +3.82). Khoảng 2/3 khoảng cách Trung − Bắc đến từ lỗi thay thế (51.3 so với 24.8 lỗi trên 1 000 token). Lỗi chỉ sai thanh và lỗi sai nguyên âm ở giọng Trung nhiều gấp khoảng 3 lần giọng Bắc. Nếu bỏ qua cả lỗi do nhãn gõ thiếu dấu lẫn biến thể vùng (`tui/tôi`, `ngàn/nghìn`), khoảng cách vẫn còn +3.79. Vậy khoảng cách này không giải thích được bằng nhãn thiếu dấu hay các biến thể đã liệt kê. Chất lượng thu theo tỉnh và các quy ước nhãn khác vẫn còn mở (mục 3.4). VietMed đi cùng chiều: Tây Nam Bộ 15.97, Duyên hải Nam Trung Bộ 17.92, Bắc 9.80.
5. **C1, C0, G0 và ba bộ HF đã bị "nhìn" nhiều lần.** Đã chấm VE02, VE03-A, hai hybrid, phân tích seen/unseen và theo domain. Từ nay các bộ này chỉ dùng để chẩn đoán và báo cáo nối tiếp, không dùng để chọn hay tuyên bố tổng quát hoá mới (luật L1).
6. **Hạ tầng cho bước tiếp đã có sẵn, kiểm 30/11:**
   - sherpa-onnx 2.0.1 offline trả `tokens`, `timestamps`, `ys_log_probs` và nhận `lm`, `lm_scale`, `lodr_fst`, `hotwords_file`.
   - [decode.py](src/gipbench/infer/decode.py) đã có hotwords, từ gây nhiễu và `--save-logprobs`.
   - [run_vietnote_cs_ft.py](scripts/dataset/run_vietnote_cs_ft.py) có các lệnh `train/wise/soup/screen/confirm`.
   - Một lượt train 10 giờ × 3 epoch mất khoảng 25 phút trên RTX 3050.

### 0.3 Bộ nào còn "sạch" với VietNote

| Bộ | Trạng thái | Dùng để |
| --- | --- | --- |
| `dev_interim_cs@1` (VSS, 323 câu) | cùng nguồn với train | chỉ chẩn đoán kỹ thuật, không chọn |
| `dev_diag_cs_source_disjoint` (202 câu, 130 chưa nghe duyệt) | tách nguồn, nhỏ | 121 câu OM và 9 câu DataHive là nền cho `dev_cs_select` / `dev_cs_report` (mục 3.1). 72 câu ViMedCSS cùng dataset với train, nên chỉ là lát chẩn đoán y khoa (L1) |
| `dev_v2_vi@1` (ViMD valid) | dev độc lập, đã dùng chọn VE02/VE03 | tách `select` / `report` theo cụm người nói (mục 3.4) |
| G0, C1, C0, FLEURS / VietMed / GigaSpeech2 test | **đã nhìn** | báo cáo nối tiếp, phân tích lỗi; không chọn, không claim mới |
| E0: ViMD test, Bud500, LSVSC, Speech-MASSIVE, PhoAudiobook | **sạch**: chưa từng chấm VietNote | test cuối cho phổ thông và giọng vùng; không mở trước mục 8.3. Dùng split train của nguồn nào thì E0 test của nguồn đó thành in-domain (L1). Chốt 01/12: ViMD test, Bud500, Speech-MASSIVE và PhoAudiobook phải giữ ngoài phân phối |
| E0: CV17 test | trùng 1 024 clip và 143 người nói với CV27 của G0 | không coi là độc lập |
| C2 `cs_fresh_v1` (chưa có) | sẽ khoá trước khi ai nhìn | test cuối cho CS (mục 3.2); gồm ≥ 2 dataset, ít nhất 1 dataset không có trong `dev_cs_select` |

---

## 1 · Chẩn đoán: bảy giả thuyết và phép thử phân biệt

| Mã | Giả thuyết | Bằng chứng hiện có | Phép thử phân biệt | Mục |
| --- | --- | --- | --- | --- |
| H1 | Dev cùng nguồn làm chọn sai checkpoint và α | Thuật ngữ đã gặp: +18 lượt đúng trên dev, chỉ +2 trên C1. VE04-A kéo `dev_interim_cs` xuống 21.64 nhưng tập 72 câu tách nguồn đứng yên | Chọn lại các checkpoint đã có (VE02/03/04, các α) trên `dev_cs_select`. Nếu thứ hạng đổi thì xác nhận H1 | 3.1, 3.9 |
| H2 | **Lệch phân phối** (lối nói hội thoại G-Group, kênh thu, người nói) là nguyên nhân chính, không phải thiếu từ vựng | Nhóm đã gặp gần như không cải thiện trên C1; tăng trọng số từ hiếm không giúp tập tách nguồn | Cùng 2 giờ thêm vào: nhánh A là CS hội thoại phi y khoa gán nhãn hợp nhất; nhánh B là tăng mẫu từ hiếm/dễ nhầm từ VSS và ViMedCSS. Đo recall thuật ngữ đã gặp và chưa gặp trên `dev_cs_report`. A tăng cả hai còn B không tăng thì H2 đúng | 4.1, 4.2 |
| H2′ | Thiếu độ phủ thuật ngữ (81% chưa gặp) | Unseen chiếm 81% lượt trên C1 | Nhánh biasing và TTS chỉ nên tăng recall nhóm chưa gặp; đo riêng | 4.4 |
| H3 | Sau FT, bộ giải mã "bảo thủ" trên miền mới: chèn ít đi, xoá nhiều hơn | C1: I −68, D +33 (Upper FT) | Đo rank của piece đúng và xác suất blank tại các span bị xoá (Base so với FT) trên `dev_cs_select`. Thử WiSE theo tầng (α riêng cho decoder/joiner) | 4.6 |
| H4 | Nhãn ViMedCSS train khác quy ước GIPBench, nên FT học sai cách viết thuật ngữ y khoa | Nhãn gốc và nhãn GIPBench của C0 khác nhau ở 339/658 câu; FT làm S+D trên C0 tăng | Kiểm 200 câu train. FT với nhãn đã chuẩn hoá so với nhãn gốc, cùng giờ và seed | 4.3 |
| H5 | Khoảng cách tiếng Việt phổ thông so với Gipformer là do lượng và độ đa dạng dữ liệu nói tự nhiên (FT mới có khoảng 6 giờ VI) | Gipformer tốt hơn trên GigaSpeech2, VietMed, CV27, VIVOS | Nhãn giả nhiều teacher trên 20–30 giờ VI tự nhiên. Đo trên `dev_v2_vi_report`, DataHive dev, lát thời lượng | 3.5, 5.1 |
| H6 | Lỗi giọng Trung/Nam là âm học (thanh, nguyên âm), do thiếu dữ liệu có giọng vùng trong hỗn hợp FT | Mục 0.2 ý 4; VietSpeech/viVoice không có nhãn vùng | (a) Gipformer có khoảng cách vùng nhỏ hơn không? Nếu có thì chưng cất được. (b) So 3 giờ cân bằng vùng với 3 giờ ngẫu nhiên, cùng số giờ | 3.4, 6.3 |
| H7 | Lỗi của hybrid đến từ cổng chỉ nhìn chữ (không có độ tin cậy, không có thời gian, không biết băng tần) | `instance` → `instant`; VietMed +0.94; token Latin phát sinh 3.03 → 4.51 | `conf_splice` (mục 3.8) so với `align_splice` trên cùng dev | 3.8 |

---

## 2 · Instruction mới (luật làm việc, áp dụng từ 30/11)

- **L1 · Vai trò của từng bộ đánh giá.** Chọn checkpoint, α, ngưỡng và cấu hình giải mã **chỉ** trên `*_select`. Mỗi ứng viên đã chốt đọc `*_report` đúng một lần. G0, C1, C0 và ba bộ HF là "đã nhìn": vẫn báo để nối tiếp nhưng không chọn trên đó và không dùng làm bằng chứng tổng quát hoá mới. Bộ sạch (mục 0.3) chỉ mở ở mục 8.3, với recipe đã đóng băng.
  - Một **dataset** (không chỉ một kênh hay một video) không được vừa nằm trong train vừa nằm trong dev hay test dùng để quyết định. `dev_interim_cs` đã tách video với VSS train mà vẫn báo quá lạc quan; tách kênh trong cùng một đợt thu thập là cùng kiểu lỗi đó. Chốt 01/12: `code_switch_OM` chỉ dùng đánh giá (dev và C2), không train. Hệ quả cho dữ liệu hiện có:
    - 72 câu ViMedCSS validation và `dev_interim_cs` (VSS) cùng dataset với train, nên chỉ là lát chẩn đoán, không nằm trong `dev_cs_select` / `dev_cs_report`.
    - DataHive chỉ làm được dev hay C2 nếu các hỗn hợp từ VE05 trở đi bỏ 0,22 giờ DataHive train, thay bằng cùng số giờ VI hội thoại nguồn khác.
  - Dùng split train của một nguồn thì bộ test E0 của nguồn đó chuyển thành in-domain. Chốt 01/12: giữ ngoài phân phối **E0 ViMD test** (nhãn vùng), **E0 Bud500 test** (phổ thông, lời nói tự nhiên), cùng Speech-MASSIVE và PhoAudiobook (giọng đọc). Vì vậy không dùng ViMD train và Bud500 train. LSVSC train được phép dùng, khi đó LSVSC test thành in-domain.
- **L2 · Metric quyết định.**
  - CS: **Term recall tách đã gặp / chưa gặp** và **CS-WER (S+D)**. CS-WER gộp và tỉ lệ chèn ở ranh giới chỉ là phụ. Cổng chặn: `en_hallucination_per100` trên câu thuần Việt và `vi_only_wer`.
  - Phổ thông: WER, `vi_only_wer`, xoá theo dải thời lượng.
  - Giọng vùng: WER theo vùng và các khoảng cách Trung − Bắc, Nam − Bắc, CI bootstrap theo cụm người nói.
  - Không chọn bằng CS-WER gộp một mình. Bản thảo đã sửa cho thấy chỉ số này giảm được trong khi Term recall cũng giảm.
- **L3 · Đăng ký trước.** Mỗi thí nghiệm có `configs/research/pro/<id>.yaml`, ghi:
  - giả thuyết (mã H ở mục 1) và biến được thay đổi;
  - manifest và SHA của hỗn hợp, cùng nhánh đối chứng;
  - metric quyết định, ngưỡng và seed.
  
  Commit file này trước khi chạy. Không sửa ngưỡng sau khi đã thấy số.
- **L4 · Seed.** Ứng viên vào vòng chốt chạy ít nhất 3 seed (0, 1, 2). Báo mean ± sd và CI ghép cặp. Một seed chỉ đủ để sàng lọc.
- **L5 · Cấu hình giải mã cố định khi so cặp.**
  - VietNote: sherpa-onnx 2.0.1, `modified_beam_search`, beam 4, 4 luồng, batch 1, `blank_penalty` 0, cùng một máy. Ghi `hyps_sha256`. Đã đo: đổi số luồng làm đổi hyps INT8, đổi kích thước batch cũng làm đổi hyps.
  - Whisper: faster-whisper large-v3 INT8, beam 5, `language="vi"`.
- **L6 · Quyền dữ liệu.** Hai cờ `local_train_ok` và `kaggle_cloud_ok` tách biệt. Không đưa YouTube hay dữ liệu mạng xã hội chưa có quyền lên cloud. Nguồn mới phải qua `clean_pool` cùng dấu vân tay âm học so với mọi bench khoá và dev, qua `reserved_terms_v1`, và qua leak gate ở stage 0.
- **L7 · Scorer khoá.** Không sửa 6 file scorer (`scorer_code_sha256 = 03b49673d90b976a…`). Metric và lát mới viết ở module riêng, đọc `utt_scores.jsonl` (mục 3.3).
- **L8 · Hybrid.** Không dùng nhãn tham chiếu hay catalog của bench trong bộ ghép. Ngưỡng khoá trên `dev_cs_select`. Luôn báo thêm lát thuần Việt (token Latin phát sinh) và lát băng hẹp. Báo riêng hệ một model và hệ hybrid, không trộn vào cùng một bảng xếp hạng.
- **L9 · Dừng khi hỏng cổng.** Cổng hỏng thì dừng, ghi lý do vào registry và phân tích lỗi. Không thử thêm biến thể cho tới khi qua.
- **L10 · Giao việc cho agent.** Dùng khối ở mục 9. Agent làm xong thì audit: đọc diff, chạy lại test, kiểm phạm vi và đường dẫn máy, rồi mới báo xong.

---

## 3 · P0 · Tuần 1: hạ tầng đánh giá và chẩn đoán rẻ

### 3.1 Dev CS tách nguồn để chọn và để báo cáo (H1)

- [ ] 👤 Nghe duyệt 130 câu còn lại của tập chẩn đoán: [dev_diag_cs_human_verify.csv](data/work/vietnote/corpus/eval/dev_diag_cs_human_verify.csv), bằng [review_bench.html](src/gipbench/dataset/label/review_bench.html).
- [x] Bản v0 (01/12, [split_dev_pro.py](scripts/dataset/split_dev_pro.py) `cs`): `data/work/vietnote/pro/dev/dev_cs_v0_select.jsonl` (77 câu, 8 nguồn) và `dev_cs_v0_report.jsonl` (53 câu, 5 nguồn), cùng `dev_med_diag72.jsonl`; mỗi file có `.lock.json` (sha256, thống kê). Nhãn chưa nghe duyệt, nên chỉ là khói.
- [x] Nguồn gốc nhãn OM (01/12, thẻ dữ liệu): nhãn ghép từ phụ đề tự động YouTube, một ASR nội bộ "v5" và Gemini; DeepSeek hoặc GLM hợp nhất khi lệch (`agree_3`, `merge_deepseek`, `merge_glm`). **Không dùng Whisper**, nên chấm hybrid Whisper trên OM không vòng lặp. Chưa có người nghe lại; thẻ không ghi license. Kho có 49,7 nghìn câu, 793 video, 288 kênh. Riêng 9 câu DataHive có nhãn tạm do Qwen3 và Whisper làm, phải nghe duyệt trước khi chấm hybrid.
- [ ] 👤 Bản v1: chọn có tải thêm shard `code_switch_OM` hay không. OM chỉ dùng **đánh giá cục bộ**; license chưa rõ, xem mục 7. Lấy các kênh chưa dùng, nhắm ≥ 600 câu, ≥ 3 domain ngoài y khoa, ≥ 40 nguồn. Mạng khoảng 0.17 MB/s, nên 1 GB mất khoảng 1,6 giờ. Nghe duyệt toàn bộ phần dev. Theo L1, khi OM đã nằm trong dev thì không đưa OM vào bất kỳ hỗn hợp train nào.
- **Code:** script mới `scripts/dataset/build_dev_cs_pro.py`.
  - Đọc ứng viên. Khoá nhóm là `source_key()` trong [decontam.py](src/gipbench/core/decontam.py) hoặc `speaker_cluster` ([cluster_speakers.py](src/gipbench/dataset/label/cluster_speakers.py) cho nguồn không có ID người nói).
  - Chia theo nhóm với seed 0.
  - Chạy `python -m gipbench.dataset.release.leak_audit --fail-on critical` với mọi pool trong các hỗn hợp VE02–VE05 và mọi bench khoá.
  - Đăng ký bằng `python -m gipbench.dataset.release.register dev/dev_cs_select@1` và `dev/dev_cs_report@1`.
- **Xong khi:** hai release có `manifest_sha256`, 0 cảnh báo critical, và hai nửa không chung nguồn nào. Với v1, mỗi nửa có ≥ 250 câu và ≥ 400 token Anh.

### 3.2 Test CS sạch C2 `cs_fresh_v1`

- [ ] 👤 Chọn nguồn C2, tách hẳn khỏi `dev_cs_*`. Có ba lựa chọn: (a) các kênh OM khác; (b) 3 cuộc DataHive dev, sau khi gán nhãn, với điều kiện hỗn hợp train từ VE05 bỏ DataHive (L1); (c) thu âm có đồng thuận (mục 7), phần C2 không bao giờ vào train. Không ai được nhìn hyps trên C2 trước khi khoá.
- [ ] C2 gồm ≥ 2 dataset và báo theo từng dataset. Ít nhất một dataset (DataHive dev hoặc thu âm có đồng thuận) không có mặt trong `dev_cs_select`: chọn trên dev OM rồi test trên kênh OM khác vẫn có thể thổi phồng kết quả.
- **Code:** dùng [build_bench.py](src/gipbench/dataset/release/build_bench.py) và [validate.py](src/gipbench/dataset/release/validate.py). Thêm `configs/bench/benchmarks/cs_fresh_v1.yaml` theo mẫu [cs_ggroup_v1.yaml](configs/bench/benchmarks/cs_ggroup_v1.yaml), với `evidence_level: locked`, `boot_unit` là nguồn, `require_audio_sha: true`.
- **Xong khi:** C2 đã khoá với ≥ 500 câu, ≥ 4 domain, ≥ 30 nguồn, và chưa chấm hệ nào.

### 3.3 Lát đánh giá mới, không sửa scorer

- [x] **Code (01/12):** [slices.py](src/gipbench/bench/slices.py) và [test_slices.py](tests/bench/test_slices.py). Lexicon FT dựng thẳng bằng `--ft-manifest` (không cần script riêng). **Kiểm nghiệm đạt:** khớp chính xác Bảng 11 (Dev 234→252 / 279 và 170→182 / 223; C1 301→303 / 392 và 832→809 / 1 713). Kết quả ở `data/work/vietnote/pro/slices/accept_*`. Mô tả ban đầu:

  ```bash
  python -m gipbench.bench.slices --utt-scores <eval>/utt_scores.jsonl --manifest <manifest> \
      [--baseline <eval_base>/utt_scores.jsonl] [--ft-lexicon <mix>/ft_lexicon.txt] \
      --by region,province,domain,channel,band --iters 1000 --seed 0 --out <dir>
  ```

  - Term recall đã gặp / chưa gặp: đọc trường `spans` trong `utt_scores.jsonl`, đối chiếu với lexicon FT.
  - Lexicon FT: script mới `scripts/dataset/ft_lexicon.py`. Lấy span `<en>` của hỗn hợp train, chuẩn hoá bằng chính `Catalog.apply` của scorer.
  - WER, S/D/I và CS-WER (S+D) theo vùng, tỉnh, domain, kênh (`channel` đã có trong G0) và dải thời lượng.
  - CI theo cụm (`unit`).
  - Ra `slices.json` và `slices.md`.
- [ ] Gắn `slices` vào [sherpa_screen_candidates.py](scripts/dataset/sherpa_screen_candidates.py) và lệnh `confirm` của [run_vietnote_cs_ft.py](scripts/dataset/run_vietnote_cs_ft.py), để mọi lượt sàng lọc ra cùng một bảng.
- **Xong khi:** chấm lại hyps cũ và ra đúng Bảng 11 của bản thảo đã sửa:
  - Dev: đã gặp 279 lượt (234 → 252), chưa gặp 223 lượt (170 → 182).
  - C1: đã gặp 392 lượt (301 → 303), chưa gặp 1 713 lượt (832 → 809).

### 3.4 Giọng vùng: số nền và tách dev (H6)

- [x] [vietnote_region_breakdown.py](scripts/diagnostics/vietnote_region_breakdown.py) (30/11) ghi ra `data/work/vietnote/analysis/region_dev_v2_vi/{summary.json,report.md}`. Hyps đầu vào:
  - `data/work/vietnote/runs/_pretrained_sherpa_cache/dev_v2_vi_offline_fp32.jsonl`
  - `data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/ve02_ep1_avg_wise065/dev_v2_vi_offline_fp32.jsonl`
  - `data/work/vietnote/runs/ve03a_wise065/confirm/ve03a_wise065/dev_v2_vi_offline_fp32.jsonl`
  
  Kết quả ở Phụ lục B.
- [x] Gipformer 1.5 trên `dev_v2_vi@1` (01/12; INT8, beam 4, 4 luồng, RTF 0,031). Hyps ở `data/work/vietnote/pro/gip15/dev_v2_vi/hyps.jsonl`, bảng ở `data/work/vietnote/analysis/region_dev_v2_vi_gip15/`.
  - Tổng 8.81 (VietNote Base 9.20). Theo vùng: Bắc 7.40 (7.47), Trung 10.54 (11.45), Nam 8.93 (9.20).
  - Khoảng cách Trung − Bắc của Gipformer là **+3.14 [+2.10, +4.12]**, so với +3.98 của VietNote. Gipformer hơn VietNote chủ yếu ở giọng Trung.
  - Kết luận: H6(a) được ủng hộ một phần. Chưng cất từ Gipformer (5.1) có cơ sở để giúp giọng Trung, nhưng cả hai model đều còn khoảng cách lớn.
- [ ] Whisper (WSL GPU, có word timestamps, RTF khoảng 0,37, nên khoảng 3 giờ; **đang chạy 01/12**), ghi ra `data/work/vietnote/pro/whisper/dev_v2_vi_words.jsonl`. Xong thì chạy lại script vùng với `--system whisper=…`. Một lượt này dùng chung cho 3.4, 3.6 và 3.8.
- [x] Ma trận nhầm thanh (01/12, có sẵn trong script vùng). Giọng Trung nhầm nhiều nhất huyền→nặng (18), sắc→ngang (14), huyền→ngang (11), nặng→huyền (9). Giọng Nam: huyền→nặng (12), nặng→huyền (5), hỏi→ngã (5). Giọng Bắc thấp và rải rác (huyền→ngang 8, sắc→ngang 7).
- [ ] 👤 Nghe 10 câu tệ nhất của Bình Thuận (18.30%, 29 câu) và Quảng Ngãi (13.94%) để tách lỗi do chất lượng audio khỏi lỗi do giọng.
- [x] Tách `dev_v2_vi@1` (01/12, `split_dev_pro.py vi`): `data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl` (850 câu, 4,52 giờ, 602 cụm) và `dev_v2_vi_report.jsonl` (841 câu, 4,54 giờ, 617 cụm), không chung cụm nào, cân bằng vùng × dải thời lượng. Lưu dạng manifest làm việc có `.lock.json`, chưa đăng ký release.
  - **Code:** `scripts/dataset/split_dev_by_cluster.py`, đăng ký bằng `register`.
- **Xong khi:** có bảng vùng cho 5 hệ (Base, Full FT, Upper FT, Gipformer, Whisper), có ma trận thanh, và hai nửa dev đã đăng ký.

### 3.5 Phân loại lỗi tiếng Việt phổ thông trên dev: lỗi cách viết hay lỗi âm học (H5)

- [x] [viet_syllable.py](src/gipbench/core/viet_syllable.py) và [test_viet_syllable.py](tests/core/test_viet_syllable.py) (01/12). Script vùng import lại; số liệu không đổi.
- [x] [vietnote_error_taxonomy.py](scripts/diagnostics/vietnote_error_taxonomy.py) (01/12). Kết quả trên `dev_v2_vi_select` (VietNote Base so với Gipformer, lỗi trên 1 000 token), ở `data/work/vietnote/analysis/taxonomy_dev_v2_vi_select/`:
  - Xoá: 24,5 so với 9,8. Chèn: 31,8 so với 47,5. Thay thế: 33,8 so với 27,6. Lỗi xoá cao đều ở mọi dải thời lượng.
  - Lỗi của cả hai hệ dồn vào từ đệm và hư từ (`cái`, `là`, `thì`, `mà`): VietNote xoá `cái` 239 lần, chèn 353 lần; Gipformer chèn `cái` 571 lần. Vậy nhãn ViMD ghi từ đệm không nhất quán, và phần này là nhiễu quy ước, không phải âm học.
  - Ngoài từ đệm, VietNote có nhiều lỗi xoá đơn lẻ hơn (940 so với 415 chuỗi xoá dài 1 token). Đây là lý do thử `blank_penalty` ở 3.7.
  
  Mô tả ban đầu của mục: script mới `scripts/diagnostics/vietnote_error_taxonomy.py`. Chạy trên `dev_v2_vi_select` và [dev_diag_datahive_conv_vi.jsonl](data/work/vietnote/corpus/eval/dev_diag_datahive_conv_vi.jsonl). Phân lỗi thành các lớp:
  - số và đơn vị (chữ số so với chữ);
  - từ mượn viết kiểu Việt so với kiểu Anh (`ô kê` / `ok`);
  - biến thể vùng;
  - nhãn thiếu dấu;
  - các lớp âm tiết: thanh, nguyên âm, âm đầu, âm cuối;
  - chèn hoặc xoá ở 2 token đầu hoặc cuối câu (endpoint);
  - xoá theo dải thời lượng.
  
  So VietNote với Gipformer trên cùng dev.
- **Xong khi:** có `reports/pro/general_error_taxonomy.md` cho biết phần lớn chênh lệch VietNote − Gipformer trên dev nằm ở lớp nào. Nếu lỗi cách viết chiếm nhiều thì sửa ở bước chuẩn hoá đầu ra hoặc ITN, rẻ hơn FT.

### 3.6 Trần của việc ghép nhiều hệ (oracle), chỉ trên dev

- [ ] **Code:** script mới `scripts/diagnostics/oracle_combination.py --manifest <dev> --system vn=… --system gip=… --system wh=… --system hyb=… --out …`. Với mỗi câu, chọn hyp ít lỗi nhất. Báo WER và CS-WER oracle, tỉ lệ câu mỗi hệ thắng, và ma trận thắng theo cặp.
- **Xong khi:** biết trần của ghép VietNote + Gipformer (cho tiếng Việt) và VietNote + Whisper (cho CS) trên `dev_v2_vi_select` và `dev_cs_select`. Trần thấp thì bỏ hướng ROVER.

### 3.7 Quét cấu hình giải mã, chỉ CPU

- [ ] Quét trên `dev_v2_vi_select` và `dev_cs_select`. [decode_vietnote_offline.py](scripts/experiments/decode_vietnote_offline.py) đã có các tham số này; thêm `scripts/experiments/sweep_decode.py` để lặp và chấm bằng `slices`.
  - beam ∈ {4, 8, 12}
  - `blank_penalty` ∈ {0, 0.5, 1.0}
  - `--chunk-sec` ∈ {20, 30} so với nguyên câu (`--max-single-sec`)
- **Xong khi:** đổi cấu hình mặc định nếu cải thiện ≥ 0.1 điểm ở cả hai dev, RTF tăng không quá 1,5 lần và token Latin phát sinh không tăng. Nếu không đạt thì giữ beam 4.
- (01/12, ve03a, `dev_v2_vi_select`) `blank_penalty` 0,5: tỉ lệ xoá −0,46 [−0,54; −0,38], tỉ lệ chèn +0,48 [+0,41; +0,56], WER +0,11 [+0,01; +0,21]; cả 3 vùng đều tệ hơn. Penalty chỉ đổi lỗi xoá thành lỗi chèn, không giảm tổng. Không đạt, nên bỏ `blank_penalty` 1,0 (đánh đổi đơn điệu). Beam 8: WER −0,004 [−0,058; +0,052], RTF 0,045 → 0,057. **Kết luận 3.7: giữ beam 4, `blank_penalty` 0.** Lỗi xoá của VietNote không sửa được ở bước giải mã.

### 3.8 Hybrid v2: cổng theo độ tin cậy và thời gian (H7), cải tiến nhanh nhất cho CS

- [x] Token info (01/12): script riêng [decode_vietnote_tokens.py](scripts/experiments/decode_vietnote_tokens.py), dùng đúng adapter của `confirm`; không sửa `decode.py`. **Parity: 0 câu khác** so với hyps cũ (Base, Full FT, Upper FT × dev_v2_vi 1 691 + dev_interim_cs 323). Ra `data/work/vietnote/pro/tokens/<model>/`.
- [x] [decode_whisper_dev.py](scripts/experiments/decode_whisper_dev.py) thêm `--word-timestamps` (words và segments) và `--bandlimit-hz` (01/12). Whisper trên `dev_v2_vi@1` xong (RTF 0,32).
- [x] [audio_bandwidth.py](scripts/diagnostics/audio_bandwidth.py) (01/12): tự kiểm cho audio đã lọc 4 kHz ra 3,94–4,03 kHz, audio gốc ViMD 6–8 kHz.
- [ ] Hiện chưa có dev băng hẹp: VietMed test là "đã nhìn", còn ViMD nhiều khả năng là băng rộng.
  - Ngay: dựng bản giả lập `dev_v2_vi_select_8k` và `dev_cs_select_8k` (resample 16k → 8k → 16k) bằng script mới `scripts/dataset/make_bandlimited_dev.py`.
  - 👤 Bản thật: tải VietMed dev sau khi kiểm license, đăng ký `dev/dev_narrowband@1`. Cho tới lúc đó, các cổng băng hẹp chỉ đo trên bản giả lập và ghi rõ như vậy.
- [x] (01/12) Lõi đặt ở [infer/hybrid.py](src/gipbench/infer/hybrid.py), để nhãn giả dùng lại được; bộ chạy là [hybrid_v2.py](scripts/experiments/hybrid_v2.py); test ở [test_hybrid.py](tests/infer/test_hybrid.py) (9 test). `fuse_align_splice` mới khớp 0 / 395 câu khác với kết quả cũ.
  - Cổng phía Việt trên `dev_v2_vi_select` (khung ve02): `align_splice` làm token Latin phát sinh 0,94 → 2,82 / 100 câu. Các ngưỡng `tau_vvi` đã đăng ký không đạt luật.
  - Nguyên nhân là dạng viết của Whisper (UBND, TP, kg, hectare, II) và từ mượn có chính tả Việt chuẩn (vắc xin).
  - Bản sửa đổi ghi trong [hybrid_conf_splice.yaml](configs/research/pro/hybrid_conf_splice.yaml) chọn **cổng dạng viết**: 0,94 → 1,29, ΔWER +0,01 [0,00; +0,02]; base 0,82 → 1,18; ve03a 1,06 → 1,41. Xác nhận trên `dev_v2_vi_report` còn chờ.
- [x] (01/12) Độ nhạy phía Anh, khung ve03a, Whisper có word timestamps trên 202 câu chẩn đoán (ra `data/work/vietnote/pro/hybrid_v2/en_diag_ve03a`, `amend2_ve03a`):
  - `dev_cs_v0_select` (77 câu OM, chưa nghe): khung S+D 13,38, recall 85,5. `align_splice` +4,23 [−0,66; +9,63], `conf_splice` mặc định +2,11 [−1,70; +6,49]. Ghép hại khi VietNote đã chép đúng từ Anh: campus → cambridge, impact triangle → impact trial, boom esports → booming sports.
  - `dev_med_diag72` (y khoa, đã nghe, chỉ chẩn đoán): mặc định S+D −10,67 [−17,65; −2,75], recall chưa gặp +14,9.
  - Tách theo loại chỗ ghép (tốt hơn / tệ hơn): đoạn VietNote Việt hoá từ Anh ("cờ líp", "in tơ nét", "gác nơ") thì luôn có lợi: 2 / 0, 5 / 0, 19 / 11. Anh thay Anh thì hại hoặc hoà: 4 / 10 trên OM, 14 / 16 trên y khoa. Riêng interim có lợi (15 / 7), vì nhãn interim tách từ theo kiểu Whisper ("start up").
  - **Amendment 2: cổng `tau_w_en`.** Anh chỉ được thay Anh khi xác suất Whisper ≥ τ. Theo rule đã đăng ký, chọn tạm **0,80** trên nửa chọn chưa nghe. Kết quả: `dev_cs_v0_select` S+D +0,35 [−2,49; +3,74], tức hết hại. Med72 giữ −10,67, WER −1,15 [−2,21; −0,23]. Interim −3,64. `dev_v2_vi_select` không đổi. Chọn lại khi có bản đã nghe.
  - Băng hẹp giả lập (`dev_cs_v0_select` lọc 8 kHz cho cả VietNote lẫn Whisper; `bandwidth_khz` gán 4,0; ra `hybrid_v2/narrow_cs_v0_ve03a`). Khung xấu đi: S+D 13,38 → 16,20. `align_splice` hại: +3,87 [+0,40; +7,69]. `conf_splice` có cổng băng hẹp: S+D −1,06 [−2,00; −0,27], WER −0,11 (24 lần chặn vì băng hẹp). Nếu tắt cổng băng hẹp: +0,70 [−1,63; +3,90]. Tức cổng có tác dụng như thiết kế. Bản `dev_v2_vi_select_8k` dừng ở 83 / 850 câu Whisper để nhường GPU, chạy tiếp được.
  
  Mô tả ban đầu, trong [vietnote_hybrid_fusion.py](scripts/experiments/vietnote_hybrid_fusion.py), thêm `fuse_conf_splice(v_info, w_info, cfg)`:
  1. Căn hai bản chép theo thời gian (độ chồng của từ Whisper lên token VietNote), dùng căn theo chữ làm dự phòng.
  2. Chỉ thay một đoạn khi xác suất từ Whisper ≥ τ_w **và** (logprob trung bình của VietNote trên đoạn ≤ τ_v **hoặc** đoạn VietNote không phải chuỗi âm tiết Việt hợp lệ).
  3. Không thay đoạn mà VietNote đã ra token `en_like` với độ tin cậy cao. Ca `instance` → `instant` thuộc loại này.
  4. Audio có `bandwidth_khz` < 5 thì hoặc tắt ghép, hoặc dùng ngưỡng τ_w8k cao hơn.
  5. Không ghép token Latin nếu đoạn VietNote tương ứng là âm tiết Việt có nghĩa, ví dụ `héc ta` / `hecta`.
  
  Ngưỡng τ để ở `configs/research/pro/hybrid_conf_splice.yaml`. Thêm hai lệnh: `sweep` (quét lưới trên `*_select`) và `lock` (ghi ngưỡng đã chọn cùng SHA).
- [ ] Chạy đủ các đối chứng còn thiếu, cùng quy tắc ghép: Base + Whisper, Upper FT + Whisper, Full FT + Whisper. Mục đích là tách phần đóng góp của FT.
- [ ] Chỉ gọi Whisper cho câu nghi ngờ, tức VietNote ra `en_like` hoặc logprob thấp. Đo tỉ lệ kích hoạt, phần recall bị mất và RTF tổng. Hiện `align_splice` kích hoạt ở 2,3% câu thuần Việt và 48,5% câu C1.
  - (01/12, [hybrid_trigger_analysis.py](scripts/experiments/hybrid_trigger_analysis.py)) Quy tắc chỉ dùng `en_like` gắn cờ khoảng 1% câu thuần Việt và gần 100% câu CS hội thoại. Trên med72 nó gắn cờ 84,7% câu và phủ 88,2% câu có ghép. Thêm điều kiện logprob < −0,5 thì gắn cờ 97,2% câu và phủ 97,1%. Phần sót là các thuật ngữ bị Việt hoá hoàn toàn.
  - [x] (01/12) **Luật triển khai chốt là chỉ `en_like`**: [`whisper_trigger`](src/gipbench/infer/hybrid.py), dùng chung cho chấm cuối, router và `hybrid_v2.py --trigger suspects` (mặc định mới; `--trigger all` tái tạo đúng các lượt cũ). Lý do và số nửa chọn ở mục 4.2w.
  - Số phía CS của bản triển khai, khung ve03a, tính lại trên các tập đã đọc (ra `hybrid_v2/deliv_ve03a_trig_suspects`; bản ghép mọi câu ở `deliv_ve03a_trig_all`, khớp nguyên văn lượt cũ):

    | Tập | Câu nghi | ΔS+D câu nghi | ΔS+D mọi câu | ΔWER câu nghi | ΔRecall chưa gặp câu nghi |
    | --- | ---: | --- | --- | --- | --- |
    | `dev_interim_cs` | 95,0% | −1,09 [−2,79; +0,21] | −3,64 [−7,42; −0,94] | +0,01 | +0,45 |
    | `dev_cs_v0_select` | 98,7% | +0,35 [−2,49; +3,74] | +0,35 | +0,00 | +0,00 |
    | `dev_med_diag72` | 84,7% | −8,67 [−14,17; −3,28] | −10,67 [−17,65; −2,75] | −0,77 [−1,86; +0,06] | +10,45 [+1,43; +20,00] |

  - **Cái giá của luật hẹp:** các câu không có `en_like` lại chứa những chỗ ghép tốt nhất (từ Anh bị Việt hoá hoàn toàn, như "cờ líp" → "clip"). Trên interim, 5% câu đó mang phần lớn lợi ích.
  - Nới luật ra mọi câu thì phía Việt trượt: token Latin trên `dev_v2_vi_report` lên 2,02, vượt mức 1,33.
  - [ ] (sau hạn) Luật rộng hơn cần cổng riêng cho câu không có `en_like`, ví dụ chỉ nhận đoạn VietNote không phải âm tiết Việt có nghĩa. Chọn trên `*_select`.
- **Xong khi:** trên `dev_cs_report`, `conf_splice` có recall thuật ngữ chưa gặp ≥ `align_splice` và S+D ≤ `align_splice`; token Latin phát sinh trên `dev_v2_vi_report` ≤ Base + 0,5; lát băng hẹp (bản giả lập 8 kHz, và VietMed dev khi có) không xấu hơn Base.

### 3.9 Chọn lại các checkpoint đã có trên `dev_cs_select` (H1)

- [ ] Chấm lại trên `dev_cs_select` và `dev_v2_vi_select` mọi ứng viên đã có:
  - VE02, VE03-A, VE04-A/B ở epoch 1–3, cả `avg` lẫn `model`;
  - các α WiSE 0,5 / 0,65 / 0,8;
  - `soup_r2`.
  
  Metric theo L2.
- **Xong khi:** có bảng thứ hạng mới.
  - H1 chỉ được ghi là xác nhận khi CI ghép cặp giữa ứng viên dẫn đầu mới và `ve03a_wise065` trên `dev_cs_select` không chứa 0 (theo metric L2).
  - Kết quả trên bản v0 (khoảng 80 câu ở nửa `select`) chỉ là gợi ý, vì ở cỡ đó thứ hạng có thể đổi do nhiễu. Chỉ xác nhận H1 trên bản v1.
  - Ứng viên dẫn đầu (hoặc `ve03a_wise065` nếu không có khác biệt có ý nghĩa) trở thành đối chứng cho mục 4.

---

## 4 · P1 · Code-switching: đưa lợi ích của hybrid vào một model (tuần 2–3)

### 4.1 Nhãn giả CS bằng nhãn hợp nhất (fused teacher)

Mục tiêu: dạy VietNote trên audio CS hội thoại **phi y khoa**, gần phân phối G-Group. Phần tiếng Việt của nhãn lấy từ Gipformer (hoặc Qwen3); VietNote chỉ được bỏ phiếu, không làm nguồn chữ, vì VE01 đã cho thấy để model tự gán nhãn cho chính nó sinh nhãn rác. Phần tiếng Anh lấy từ Whisper. Không dùng nhãn Gipformer một mình, vì Gipformer Việt hoá từ Anh. Không dùng thẳng đầu ra hybrid, vì nó mang theo mức token Latin phát sinh 3.03 → 4.51.

- [ ] 👤 Chọn nguồn audio theo quyền, chỉ train cục bộ:
  - VSS đầy đủ, phần chưa dùng;
  - các clip có từ Anh trong VietSpeech / viVoice;
  - một phần GigaSpeech2 vi train (kiểm license; GigaSpeech2 test vốn đã "đã nhìn").
  
  **Không** dùng `code_switch_OM`: theo L1, OM dành cho đánh giá (3.1, 3.2). Bắt đầu với **20–30 giờ audio thô**.
- [ ] Các bước:
  1. Lọc rẻ: chạy VietNote Base trên CPU (RTF khoảng 0,04, nên 30 giờ mất khoảng 1,2 giờ). Giữ clip có `en_like` hoặc logprob thấp.
  2. Chạy Whisper large-v3 INT8 chỉ trên các clip giữ lại (RTF khoảng 0,2, nên 15 giờ mất khoảng 3 giờ GPU), bật `--word-timestamps`.
  3. Chạy Gipformer trên toàn bộ (CPU); bản chép Gipformer là khung tiếng Việt của nhãn.
  4. Ghép nhãn bằng `fuse_conf_splice` với ngưỡng đã khoá ở 3.8, khung là Gipformer. Gipformer cũng là transducer chạy bằng sherpa, nên có `ys_log_probs` cho cổng độ tin cậy.
  5. Lọc đồng thuận:
     - phần Việt: `pair_wer(Gipformer, VietNote hoặc Qwen3)` ngoài span ≤ 0,15;
     - mỗi span Anh: xác suất Whisper ≥ 0,6, và VietNote hoặc Qwen3 đồng ý sau chuẩn hoá (hoặc độ giống khung ký tự ≥ 0,5);
     - không có câu rác YouTube;
     - thời lượng 2–30 giây.
  6. 👤 Nghe ngẫu nhiên 100 câu đã giữ để ước lượng lỗi span, có CI. Cổng đề xuất: ≤ 8%. Lần trước `vss_cs` có 5,1% [3,4; 7,7].
  7. Chạy `clean_pool`, `acoustic_audit`, kiểm `reserved_terms_v1`, rồi `register pool/vietnote_cs_fused@v1` với `local_train_ok=true` và `kaggle_cloud_ok=false`.
- [x] (01/12) Bản 1 tuần, trên audio đã có cục bộ:
  - Teacher có token info: Gipformer 1.5 INT8 và VietNote gốc FP32 trên VietSpeech mới (8 950 câu, 10,0 giờ) và `distill_vss` (1 394 câu, 5,0 giờ). Runner: [run_pro_teacher_decodes.ps1](scripts/experiments/run_pro_teacher_decodes.ps1).
  - Câu nghi ([select_suspects.py](scripts/dataset/select_suspects.py)) là câu mà một trong hai teacher có token `en_like`: VietSpeech 847 câu (1,10 giờ), distill 99 câu (0,36 giờ).
  - Đã thử thêm luật "logprob nhỏ nhất của VietNote < −1", thêm 950 câu. Trên 95 câu đầu của nhóm này, Whisper không ghép câu nào; nhóm có token Anh thì ghép 22 / 92 câu. Đã bỏ luật này, tiết kiệm khoảng 40 phút GPU.
  - Whisper rất chậm với câu ngắn (khoảng 2,5 giây / câu dù câu chỉ 2–5 giây), vì luôn mã hoá cửa sổ 30 giây. Runner: [run_pro_suspect_whisper.sh](scripts/experiments/run_pro_suspect_whisper.sh).
  - Lọc span Anh ([fused_teacher.py](src/gipbench/dataset/pseudolabel/fused_teacher.py), test ở [test_fused_teacher.py](tests/dataset/test_fused_teacher.py)): mỗi span Whisper phải được VietNote "bỏ phiếu", tức trùng chữ hoặc giống khung ký tự ≥ 0,5 ("cờ líp" ~ "clip"). Bỏ lọc WER(nhãn, VietNote), vì nó loại oan câu CS ghép đúng. Cấu hình ghép: default + `tau_w` 0,6, `tau_ins` 0,6, `tau_w_en` 0,8.
  - Chạy thử VietSpeech khi chưa có Whisper: giữ 8 417 / 8 950 câu (9,44 giờ). Loại 533 câu vì WER(Gipformer, VietNote) > 0,20.
- **Code:** module mới `src/gipbench/dataset/pseudolabel/fused_teacher.py`.
  - Dùng lại [agreement.py](src/gipbench/dataset/pseudolabel/agreement.py), [agreement_filter.py](src/gipbench/dataset/pseudolabel/agreement_filter.py), [vss_cs_run.py](src/gipbench/dataset/pseudolabel/vss_cs_run.py) và [vietnote_teacher_utils.py](scripts/dataset/vietnote_teacher_utils.py).
  - CLI: `python -m gipbench.dataset.pseudolabel.fused_teacher --audio-manifest … --vn-hyps … --gip-hyps … --wh-hyps … --cfg configs/research/pro/hybrid_conf_splice.yaml --task cs --out …`.
  - Mỗi dòng ra có `text_tagged`, `label_source: "pseudo:fused(vn78|gip15|fw_large_v3)"`, `agree_vi`, `agree_en`, `conf`, `keep` và `reason`.
- **Giới hạn máy:** WSL chỉ có 6 GB RAM, nên không chạy hai teacher lớn song song. Đo tốc độ tải trước. Ở 0,17 MB/s, 20 giờ audio 16 kHz (khoảng 2,3 GB WAV) mất khoảng 4 giờ tải.
- **Xong khi:** pool đã đăng ký, có báo cáo giữ/loại theo lý do, và lỗi span đo bằng tai đạt cổng.

### 4.2 VE05: thí nghiệm phân biệt H2 và H2′

- [ ] Tất cả các nhánh dùng cùng recipe VE03-A: freeze stack 0–2, `warm_step` 0, LR 5e-4, 10 giờ mỗi epoch, `model_avg` ở epoch 1, quét WiSE α ∈ {0,5; 0,65; 0,8}. Mọi nhánh bỏ 0,22 giờ DataHive train, thay bằng cùng số giờ VI hội thoại nguồn khác (L1).

  | Nhánh | Thay đổi so với đối chứng |
  | --- | --- |
  | A0 | Đối chứng: đầu ra của mục 3.9, hoặc `ve03a_wise065` |
  | A1 | Thay 2 giờ VSS bằng 2 giờ `cs_fused` phi y khoa (khớp phân phối) |
  | A2 | A1, và thay tiếp 2 giờ ViMedCSS bằng 2 giờ `cs_fused` |
  | A3 | Đối chứng từ vựng, cùng số giờ: 2 giờ tăng mẫu từ hiếm/dễ nhầm từ VSS + ViMedCSS (kiểu VE04-A) |

- [ ] Chọn trên `dev_cs_select` và `dev_v2_vi_select`, báo trên `*_report`. Nhánh thắng chạy 3 seed.
- **Code:** dùng lại `run_vietnote_cs_ft.py train|wise|screen|confirm`. Thêm:
  - các file `configs/model/experiments/vietnote_ve05_{a1,a2,a3}.yaml`;
  - `scripts/dataset/build_ve05_mixtures.py`, chép khung từ [build_ve04_mixtures.py](scripts/dataset/build_ve04_mixtures.py), gồm `mix_cuts` và leak gate;
  - đăng ký ở `configs/research/pro/ve05.yaml`.
- **Cổng giai đoạn (👤 đề xuất, so với A0; mục tiêu cuối so với Base nằm ở Phụ lục A):** trên `dev_cs_report`, recall chưa gặp +3 điểm (CI > 0) và S+D −2 điểm (CI < 0) so với A0; `dev_v2_vi_report` ΔWER ≤ +0,3 (cận trên CI ≤ +0,5); token Latin phát sinh ≤ A0 + 0,5.
- **Đọc kết quả:**
  - A1/A2 tăng recall cả nhóm đã gặp lẫn chưa gặp, còn A3 chỉ tăng trên `dev_interim_cs`: lệch phân phối là nguyên nhân chính (H2). Ưu tiên thêm dữ liệu khớp phân phối.
  - A3 tăng nhóm chưa gặp trên `dev_cs_report`: độ phủ từ vựng quan trọng (H2′). Ưu tiên 4.4.

### 4.2w VE05w (bản 1 tuần, 01/12): kết quả âm tính

Đăng ký ở [ve05w.yaml](configs/research/pro/ve05w.yaml), gồm các sửa đổi ghi trước khi train.

- **Nhãn:** VietSpeech dùng nhãn gốc, lọc bằng đồng thuận Gipformer và VietNote (WER ≤ 0,15). `distill_vss` dùng nhãn hợp nhất.
- **Hai pool:** VietSpeech 7 889 câu, 8,85 giờ; `distill_vss` 1 331 câu, 4,80 giờ.
- **Leak gate:** bỏ 2 câu gần trùng text với Bud500 test, là các câu thông dụng như "chào tạm biệt và hẹn gặp lại".
- **A1:** 10 giờ, trong đó 50% là lời nói tự nhiên, CS chỉ 2 giờ. Train hết 11,7 phút.
- **A1b:** 20 giờ, gồm đủ nội dung của A0 cộng thêm 10 giờ lời nói tự nhiên. Train hết khoảng 20 phút.
  - Runner chết ở bước cuối vì D: đầy: 3 checkpoint đầy đủ 1,16 GB cộng pagefile.
  - Trọng số gọn được tách lại từ `exp/epoch-1.pt` cùng định dạng, report dựng lại.
  - Đã sửa `vietnote_logged_cli.py` để xoá `best-*.pt` trước khi ghi trọng số gọn.
- **Cổng giai đoạn trên nửa chọn** ([bảng](data/work/vietnote/pro/screen/ve05w_gates.md)): **0 / 6 ứng viên đạt, giữ `ve03a_wise065` làm model bàn giao.**
  - `dev_v2_vi_select` ΔWER: A1 từ −0,00 [−0,09; +0,09] đến +0,10. A1b từ +0,08 đến +0,19 [+0,07; +0,30]; giọng Nam tệ nhất (+0,30 / +0,38).
  - `dev_interim_cs` ΔS+D: A1 từ +1,64 đến +2,00. A1b từ +1,82 đến +3,82. Thêm lời nói tự nhiên làm yếu CS cùng nguồn, kể cả khi số giờ CS giữ như A0.
  - Ngược lại, trên `dev_cs_v0_select` (OM, chưa nghe), A1 α 0,5 có S+D −1,06 [−2,44; −0,26].
  - Base thắng chính A0 trên tập này: WER −0,43 [−0,80; −0,10], S+D −2,11. Tức là FT CS trên VSS / ViMedCSS giúp tập cùng nguồn nhưng hại CS YouTube nói chung. Cần xác nhận khi có bản đã nghe.
- **Đọc kết quả:** H5 dạng "thêm lời nói tự nhiên có nhãn sạch" không đúng với ViMD (giọng vùng). Khoảng cách với Gipformer ở giọng Trung không đến từ loại dữ liệu này.
  - Gipformer trên `dev_v2_vi_select` là 8,55, VietNote 8,99 (số xấp xỉ, chưa qua scorer chuẩn). Oracle chọn từng câu giữa hai hệ là 7,50.
  - Bộ chọn chỉ dùng độ tin cậy của VietNote đạt 8,47–8,53, nên phần lợi chủ yếu là dùng Gipformer cho câu thuần Việt. Đưa Gipformer vào hệ bàn giao hay không là việc 👤 quyết.
- **Router (01/12, scorer chuẩn, nửa chọn; ra `data/work/vietnote/pro/hybrid_v2/router`).** Quy tắc: câu mà VietNote ve03a ra token `en_like` thì dùng ve03a + hybrid v2 (cấu hình deliverable); còn lại dùng Gipformer 1.5. Gipformer nhận 842 / 850 câu thuần Việt và 1–16 câu ở các tập CS.

  | Tập | ve03a + hybrid | Gipformer | Router | Router − ve03a + hybrid |
  | --- | ---: | ---: | ---: | --- |
  | `dev_v2_vi_select` WER | 8,95 | 8,49 | 8,50 | −0,45 [−0,70; −0,19] |
  | Giọng Trung / Bắc / Nam | 11,32 / 7,38 / 8,54 | 10,09 / 7,10 / 8,69 | 10,12 / 7,10 / 8,69 | |
  | `dev_interim_cs` S+D | 10,00 | 34,00 | 10,00 | +0,00 [−0,44; +0,59] |
  | `dev_cs_v0_select` S+D | 13,73 | 65,49 | 14,08 | +0,35 [0,00; +1,71] |
  | med72 S+D | 45,33 | 84,00 | 46,00 | +0,67 [−1,61; +3,31] |

  Bảng trên là luật R1. Luật này trượt cổng Latin: token Latin phát sinh trên câu thuần Việt tăng 1,41 → 2,24 / 100 câu, do Gipformer.

  Đã đăng ký trước ở [router.yaml](configs/research/pro/router.yaml) thêm luật **R2**: chỉ dùng Gipformer khi cả hai hệ đều không ra `en_like`. **R2 đạt mọi cổng và được chọn.**
  - `dev_v2_vi_select` ΔWER −0,45 [−0,70; −0,20]; token Latin 1,06, bằng ve03a.
  - Giọng Trung 10,13, Bắc 7,10, Nam 8,67 (+0,13).
  - CS không kém hơn: ΔS+D lần lượt 0,00 / +0,35 / +0,67.

  Chi phí: chạy cả VietNote lẫn Gipformer trên CPU, Whisper chỉ cho câu nghi.

  👤 Cần quyết có đưa Gipformer vào "hệ tốt nhất" không. Dữ liệu train của Gipformer không công bố: `unknown` với ViMD và 4 bộ E0 sạch, `known_possible` với G-Group. Nhãn VietSpeech khớp Gipformer với trung vị WER 0. Vì vậy lợi trên dev / E0 có thể không sạch với Gipformer. (Người dùng chọn 01/12: báo cả hai hệ, xem mục 11.)

- **Luật gọi Whisper, căn lại 01/12** ([router.yaml](configs/research/pro/router.yaml) `report_read_2026_12_01.trigger_alignment`).
  - **Vấn đề:** mọi lượt quét hybrid trên dev đều có Whisper cho mọi câu và ghép mọi câu. Bản triển khai và chấm cuối chỉ gọi Whisper cho câu nghi, tức VietNote ra token `en_like` (đã ghi ở mục 10).
  - **Cách sửa:** luật đặt ở một chỗ là [`whisper_trigger`](src/gipbench/infer/hybrid.py). Mọi bước chỉ ghép câu nghi, kể cả C1/C0 vốn có Whisper cho mọi câu. Bản ghép mọi câu giữ làm dòng báo kèm `hyb_all`.
  - **Nửa chọn chấm lại:** hybrid 8,94, token Latin 1,06, bằng khung. R2 −0,44 [−0,69; −0,19], vẫn đạt cổng. Bản ghép mọi câu 1,41.
  - Việc căn lại này làm sau khi đã thấy số trên nửa chọn, và ghi rõ trong yaml.
- **Đọc `dev_v2_vi_report` một lần (01/12, 841 câu)** ([slices](data/work/vietnote/pro/hybrid_v2/router/dev_v2_vi_report/slices.md)).

  | Hệ | WER | Token Latin / 100 câu | ΔWER so với ve03a + hybrid |
  | --- | ---: | ---: | --- |
  | ve03a + hybrid (câu nghi) | 9,38 | 1,31 | — |
  | ve03a | 9,38 | 1,31 | +0,00 |
  | Base | 9,40 | 0,83 | +0,02 [−0,08; +0,12] |
  | **R2** | 9,18 | 1,31 | **−0,19 [−0,46; +0,09]** |
  | Gipformer 1.5 | 9,13 | 1,55 | −0,25 [−0,54; +0,04] |
  | ve03a + hybrid ghép mọi câu (báo kèm) | 9,40 | 2,02 | +0,02 [0,00; +0,05] |

  - **Router R2 trượt xác nhận:** ΔWER −0,19, CI chứa 0; cổng cần ≤ −0,20 và cận trên < 0. Lợi giọng Trung còn −0,30 [−0,78; +0,15], so với −1,18 ở nửa chọn, nên phần lớn lợi ở nửa chọn không lặp lại. Theo luật đăng ký, không chỉnh gì. R2 vẫn được chấm ở E0 vì người dùng chọn báo cả hai hệ, nhưng phải ghi "không qua xác nhận dev".
  - **Hybrid phía Việt đạt:** token Latin 1,31 ≤ Base 0,83 + 0,5 = 1,33, sát ngưỡng vì chính khung ve03a đã ở mức 1,31. Ở bản câu nghi, hybrid không ghép câu nào trong nửa báo cáo. Bản ghép mọi câu lên 2,02 và sẽ trượt.

### 4.3 Quy ước nhãn y khoa (H4)

- [ ] Đọc quy ước nhãn C0 trong [datasheet_bench_v1.md](docs/datasheet_bench_v1.md).
- [ ] **Code:** script mới `scripts/diagnostics/vimedcss_label_convention.py`. Lấy 200 câu ngẫu nhiên (seed 0) của `pool/vietnote_vimedcss_cs@v1` và đếm span lệch quy ước theo loại:
  - cách viết thuật ngữ;
  - viết tắt;
  - phiên âm Việt so với chính tả Anh;
  - chữ số.
- [ ] Nếu ≥ 10% span lệch: tạo `pool/vietnote_vimedcss_cs@v2`. Chuẩn hoá nhãn, giữ nguyên audio; dùng lại [term_decisions.py](src/gipbench/core/term_decisions.py) và catalog.
- [ ] Ablation v1 so với v2: cùng giờ, cùng seed. Đo trên dev y khoa tách video, gồm `dev_diag_cs_verified` 72 câu và phần ViMedCSS validation còn lại sau lọc. Đây là đo trong dataset, chỉ dùng so tương đối giữa v1 và v2. Kiểm ngoài dataset bằng VietMed dev nếu tải được.
- **Xong khi:** biết nhãn y khoa có phải nguyên nhân làm S+D tăng hay không. Nếu không phải thì giảm tỉ trọng ViMedCSS trong hỗn hợp.

### 4.4 Thuật ngữ chưa gặp: biasing và TTS (H2′, sau 4.2)

- [ ] Contextual biasing cho VietNote:
  - sherpa cần `bpe_vocab`; kiểm [decode.py](src/gipbench/infer/decode.py) có tự sinh từ `models/vietnote78/bpe.model` không, nếu không thì thêm hàm export bằng sentencepiece;
  - 👤 chọn nguồn glossary theo domain, **ngoài bench**, lọc qua `reserved_terms_v1`;
  - chạy `--hotwords-catalog … --hotwords-distractors … --hotwords-distractors-n 500`, quét `--hotwords-score` ∈ {1,0; 1,5; 2,0; 3,0} trên `dev_cs_select`;
  - báo ở chế độ `context_bias`, tách khỏi `open_vocab`, kèm số báo nhầm trên `dev_v2_vi_select`.
- [ ] TTS / ghép cụm (D3 / D4 của TODO.md): chỉ mở sau khi 👤 nghe mù 24 mẫu ZeroTTS / VieNeu đạt. Nhánh VE06 = nhánh thắng của VE05 cộng 1–2 giờ câu Việt chứa thuật ngữ. Đo recall nhóm chưa gặp.

### 4.5 LM shallow fusion / LODR (P2)

- [ ] Train RNN-LM trên BPE 6 144 của VietNote bằng icefall `rnn_lm` ([train_gip15_rnnlm.sh](scripts/diagnostics/train_gip15_rnnlm.sh) là mẫu cho Gipformer).
  - Text: transcript train cùng văn bản CS có quyền, ngoài bench, đã lọc `reserved_terms`.
  - Quét `lm_scale` trên `dev_*_select`.
  - Ưu tiên thấp: Gipformer + RNN-LM không giúp C1 (TODO.md Phần 4).

### 4.6 Bộ giải mã "bảo thủ" sau FT (H3)

- [ ] Gắn instrumentation vào VietNote; dùng skill `asr-mechanistic-interpretability`, theo mẫu `scripts/diagnostics/fpt_*`. Trên các span Anh bị xoá ở `dev_cs_select`, đo rank của piece đúng, xác suất blank và tỉ lệ near-miss, Base so với Upper FT.
- [ ] WiSE theo tầng. Thêm `--alpha-map "encoder.=0.65,decoder.=0.4,joiner.=0.4"` vào [interpolate_ckpt.py](src/gipbench/model/select/interpolate_ckpt.py), rồi quét trên `*_select`.
- **Xong khi:** biết số lỗi xoá tăng sau FT có phải near-miss do blank lấn át hay không. Nếu phải: thử blank penalty có điều kiện ([07_eval_conditional_blank.py](scripts/07_eval_conditional_blank.py) là mẫu) hoặc α nhỏ cho decoder/joiner.

---

## 5 · P1 · Tiếng Việt phổ thông (tuần 2–3)

### 5.1 Nhãn giả tiếng Việt tự nhiên từ nhiều teacher (H5)

- [ ] 👤 Chọn nguồn:
  - VietSpeech, viVoice (bỏ kênh sách nói như đã làm);
  - các cuộc DataHive train;
  - một phần GigaSpeech2 vi train hoặc Bud500 train (kiểm license);
  - LSVSC, sau khi gỡ cách ly.
  
  Bắt đầu với 20–30 giờ, ưu tiên clip 10–30 giây để khớp phân bố của `dev_v2_vi`, nơi 59,6% số giờ là clip > 20 giây.

  Theo L1: dùng Bud500 hay LSVSC train thì Bud500 hay LSVSC test (E0) thành in-domain. Chốt trước bộ E0 nào phải giữ ngoài phân phối.
- [ ] Nhãn: phần Việt lấy từ Gipformer 1.5, chỉ giữ câu khi `pair_wer(Gipformer, Qwen3 hoặc VietNote)` ≤ 0,15; span Anh lấy từ Whisper như 4.1. Dùng `fused_teacher --task vi`.
- [ ] VE07 = recipe của nhánh thắng VE05, thay một nửa phần "VI đọc" (40% → 20%) bằng VI tự nhiên có nhãn giả. Đo trên `dev_v2_vi_report` (cả lát vùng và lát thời lượng) và DataHive conv dev; cổng chặn là CS trên `dev_cs_report`.
- **Lưu ý confound:** Gipformer có thể trùng nguồn với G-Group, nên mọi cải thiện trên G0/C1 sau khi chưng cất từ Gipformer đều không sạch. Chỉ đánh giá trên dev và các bộ E0 sạch.
- **Code:** dùng lại [distill.py](src/gipbench/dataset/pseudolabel/distill.py) và `fused_teacher.py`, thêm `configs/model/experiments/vietnote_ve07_vi_natural.yaml`.

### 5.2 Câu dài và kênh thu

- [ ] Câu dài: đảm bảo ≥ 15% số giờ train là clip ≥ 20 giây. Hai nguồn: cắt lại DataHive thành đoạn 15–30 giây có nhãn teacher, và các clip FLEURS > 20 giây. Đo lỗi xoá theo dải thời lượng.
- [ ] Augment băng hẹp và codec (D5 của TODO.md): resample 16k → 8k → 16k với xác suất 0,2, thêm MUSAN và RIR nếu có.
  - **Code:** thêm transform `BandlimitAugment` ở `src/gipbench/model/features/`, hoặc tạo bản sao offline bằng `scripts/dataset/augment_bandlimit.py`.
- **Xong khi:** lát băng hẹp (bản giả lập 8 kHz ở 3.8, và VietMed dev khi có) giảm WER, còn `dev_v2_vi_report` không xấu đi.

### 5.3 Chống quên khi thêm dữ liệu

- [ ] Mặc định giữ WiSE, vì không tốn thêm train. Nếu VE07 vẫn làm CS hoặc VI xấu đi: thêm L2-SP kéo trọng số về model gốc (`--l2sp-weight`), patch qua cơ chế [patch_finetune.py](src/gipbench/model/train/patch_finetune.py). Không sửa trực tiếp recipe đã ghim `data/work/vietnote/recipe/finetune.py`.

---

## 6 · P1 · Giọng vùng miền (tuần 2–4)

### 6.1 Số nền

Số liệu ở Phụ lục B. Phần chẩn đoán còn lại nằm ở 3.4.

### 6.2 👤 Dữ liệu có giọng vùng

| Nguồn | Nhãn vùng | Trạng thái quyền | Ghi chú |
| --- | --- | --- | --- |
| ViMD train | 63 tỉnh, 3 vùng | CC-BY-NC-ND-4.0, đang chặn (`blocked_for_pool_pending_nc_nd_review`) | Khớp nhất với mục tiêu. 👤 quyết định có dùng cho nghiên cứu nội bộ, không phân phối model hay không. Trước khi dùng: kiểm trùng người nói và tỉnh giữa ViMD train và valid (`dev_v2_vi`); nếu trùng tỉnh thì cải thiện trên `dev_v2_vi` là trong phân phối. Dùng ViMD train thì E0 ViMD test cũng thành in-domain, còn VietMed đã "đã nhìn", nên phải có một bộ test có nhãn vùng khác (thu âm có đồng thuận, mục 7) mới claim được tổng quát hoá giọng |
| VietMed train | có vùng | 👤 kiểm license | 8 kHz, y khoa, cùng giúp 5.2 |
| VietSpeech / viVoice | không có, suy từ kênh | Apache-2.0 (thẻ) / CC-BY-NC-SA | Cần gán nhãn vùng yếu |
| Bud500 / GigaSpeech2 train | chưa rõ | 👤 kiểm | Chưa tải phần train. Dùng Bud500 train thì Bud500 test (E0) thành in-domain |
| Thu âm có đồng thuận | có | sạch | Gộp với kế hoạch thu CS ở mục 7. Đặt chỉ tiêu ≥ 40% người miền Trung và Tây Nam Bộ |

### 6.3 VE08: cân bằng giọng so với thêm dữ liệu ngẫu nhiên (H6)

- [ ] Các nhánh, cùng số giờ:

  | Nhánh | Thay đổi so với B0 |
  | --- | --- |
  | B0 | Đối chứng: nhánh thắng của 5.1 |
  | B1 | Thêm 3 giờ VI tự nhiên **cân bằng vùng**: Trung 50%, Nam 30%, Bắc 20%. Nhãn giả, hoặc ViMD train nếu 👤 cho phép |
  | B2 | Thêm 3 giờ VI tự nhiên ngẫu nhiên |

- [ ] Nếu 3.4 cho thấy Gipformer có khoảng cách vùng nhỏ hơn: thêm nhánh B3, chưng cất từ Gipformer trên audio giọng Trung.
- **Cổng giai đoạn (👤 đề xuất, so với B0):** trên `dev_v2_vi_report`, giọng Trung Δ ≤ −1,0 điểm (CI < 0) và khoảng cách Trung − Bắc thu hẹp ≥ 25%; giọng Bắc và Nam không xấu hơn +0,3; lát vùng của VietMed đi cùng chiều; CS không xấu đi. B1 phải thắng B2, nếu không thì lợi ích chỉ đến từ việc thêm dữ liệu.
- **Code:** thêm `weights_by: region` vào [mix_cuts.py](src/gipbench/model/features/mix_cuts.py). Nguồn không có nhãn vùng dùng nhãn vùng yếu, có ghi `region_source`.

### 6.4 Cách viết theo vùng (P2)

- [ ] 👤 Chọn chuẩn đầu ra: chép đúng lời nói (`tui`, `ngàn`) hay chuẩn hoá (`tôi`, `nghìn`). Nhãn ViMD chép đúng lời nói. Biến thể vùng hiện chỉ chiếm 14 lỗi thay thế của giọng Trung, nên chưa phải ưu tiên.

---

## 7 · 👤 Dữ liệu và quyền (bắt đầu song song từ tuần 1, vì thời gian chờ dài)

- [ ] Thu âm có đồng thuận: 30–50 người song ngữ, 4–6 giờ, hội thoại hai người theo chủ đề tech / finance / edu / pubadmin / daily (khớp C1), ≥ 40% người miền Trung và Tây Nam Bộ, 16 kHz. Tách ≥ 2 giờ cho C2 và dev, phần còn lại cho train (hợp lệ cả trên Kaggle). Giao thức và phiếu đồng thuận: [VIETNOTE_DATA_FOUNDATION_REPORT.md](reports/VIETNOTE_DATA_FOUNDATION_REPORT.md), mục 4.
- [x] Quyết định về `code_switch_OM` (chốt 01/12): **(a) chỉ dùng đánh giá cục bộ**, cho dev và C2, không train. Hai lựa chọn còn lại là (b) train cục bộ, khi đó OM không được nằm trong dev hay test quyết định, và (c) không dùng.
- [x] ViMD train (NC-ND): chốt 01/12 là **không dùng**. Còn mở: kiểm license GigaSpeech2 / VietMed train (và VietMed dev, để làm dev băng hẹp thật ở 3.8), chỉ kiểm khi định dùng.
- [x] Bộ E0 giữ ngoài phân phối (chốt 01/12): ViMD test, Bud500, Speech-MASSIVE, PhoAudiobook (xem L1).
- [x] Dọn ổ D: (01/12): đã xoá 22 checkpoint và bundle của các thử nghiệm cũ, khoảng 10,7 GB, theo danh sách bạn duyệt. Log ở `data/work/vietnote/cleanup/2026-12-01_deleted.tsv`. D: còn khoảng 11 GB trống.
- [ ] Thu âm có đồng thuận và nghe mù TTS: hoãn sau hạn 07/12.
- [ ] Nghe mù 24 mẫu TTS (`data/work/vietnote/tts/{zerotts,vieneu}_pilot/blind_review.csv`).
- [ ] Theo dõi VietPrism (đang chờ tác giả).

---

## 8 · P2 · Tổ hợp và chốt (tuần 4)

- [ ] **8.1 Task arithmetic.** θ = θ₀ + a·Δ_CS + b·Δ_VI + c·Δ_giọng, trong đó Δ_CS, Δ_VI, Δ_giọng là phần chênh trọng số của nhánh thắng VE05, VE07 và VE08 so với model gốc. Quét a, b, c ∈ {0,3; 0,5; 0,65; 0,8} trên `*_select`.
  - **Code:** thêm `--task-vector name:path:weight` (lặp lại được) vào [interpolate_ckpt.py](src/gipbench/model/select/interpolate_ckpt.py), kiểm khớp key và shape.
- [ ] **8.2 Đóng băng recipe.** 3 seed; chốt checkpoint, α, cấu hình giải mã và ngưỡng hybrid, cùng SHA trong `configs/research/pro/final.yaml`. Xác nhận đủ 4 chế độ sherpa: offline/streaming × FP32/INT8; lệnh `confirm` đã có.
- [ ] **8.3 Chấm một lần** trên C2 và các bộ E0 sạch (ViMD test, Bud500, LSVSC, Speech-MASSIVE). Báo lại G0 / C1 / C0 / HF có gắn nhãn "đã nhìn". Báo RTF. Báo riêng hệ một model và hệ hybrid.
- **Xong khi:** có `reports/pro/final_<ngày>.md` sinh từ JSON, mỗi con số kèm cỡ mẫu và CI.

---

## 9 · Instruction cho agent (copy nguyên khối khi giao việc)

```text
Bạn làm việc trong repo d:\code\ZAIC\gipbench, nhánh feature/zip-ft. Đọc TODO_pro.md mục <SỐ MỤC> và chỉ làm mục đó.

Ràng buộc bắt buộc:
1. Không sửa 6 file scorer (scorer_code_sha256 = 03b49673d90b976a3d81cd6ee37528f157e07957d7e1a533ab566fb714d7b870).
   Metric hoặc lát mới viết ở module riêng, đọc utt_scores.jsonl.
2. Không dùng hyps hay nhãn của bench khoá (G0, C0, C1, E0, C2) để chọn checkpoint, ngưỡng hay cấu hình.
   Chỉ chọn trên dev *_select. Không mở các bộ E0 sạch và C2. Một dataset không được vừa ở train vừa ở dev/test
   dùng để quyết định (code_switch_OM chỉ dùng đánh giá).
3. Không commit, không push. Không sửa hay xoá data/releases/*. Mỗi lượt chạy ghi vào một thư mục output mới.
4. Không đưa dữ liệu không có kaggle_cloud_ok=true lên Kaggle hay cloud. Nguồn mới phải qua clean_pool,
   acoustic_audit, reserved_terms_v1 và leak gate.
5. Không chạy `wsl --shutdown`. WSL có 6 GB RAM: không chạy hai model lớn (Whisper, Gipformer, Qwen3, VieGem) song song.
6. So cặp VietNote: sherpa-onnx 2.0.1, offline_fp32, modified_beam_search beam 4, threads 4, batch 1,
   blank_penalty 0, cùng một máy. Ghi hyps_sha256. Whisper: faster-whisper large-v3 int8, beam 5, language vi.
7. Mỗi thí nghiệm có configs/research/pro/<id>.yaml đăng ký trước (giả thuyết, dữ liệu kèm manifest_sha256, biến được
   thay đổi, đối chứng, metric quyết định, ngưỡng, seed). Output có training_report.json hoặc summary.json, kèm SHA.
8. Báo cáo: mọi số trích từ JSON, kèm cỡ mẫu và CI95 bootstrap theo cụm. Ghi rõ phần nào chưa chạy hay bị chặn.
   Không viết kết luận vượt quá số liệu.
9. Code mới có test đơn vị trong tests/. Chạy `bash tests/run_tests.sh` trong WSL (~/.venvs/gipbench)
   hoặc pytest của venv .venv/gipbench-win trước khi báo xong.

Khi xong, trả về: danh sách file đã đổi, các lệnh đã chạy, test đã chạy và kết quả, kết quả từng cổng, và việc còn mở.
```

Sau khi agent báo xong: đọc diff từng file, chạy lại test, kiểm phạm vi (không đụng `data/releases`, scorer hay bench khoá; không lộ đường dẫn máy hay bí mật), sửa lỗi tìm được rồi mới tick.

---

## 10 · Lịch 1 tuần (chốt 01/12, hạn 07/12/2026)

| Ngày | Việc | Bàn giao trong ngày | 👤 |
| --- | --- | --- | --- |
| 01/12 | Chốt quyết định, dọn D: (xong). Whisper có word timestamps trên `dev_v2_vi@1` (đang chạy). Gipformer trên `dev_v2_vi@1` và phân tích vùng (xong). Code `viet_syllable`, `slices`, `--save-token-info`, kèm kiểm parity | Số vùng của Gipformer | Bắt đầu nghe 130 câu dev CS v0 (khoảng 50 câu/ngày) |
| 02/12 | Tách `dev_v2_vi_select` / `report` và dev CS v0. Whisper có word timestamps trên dev CS v0, `dev_interim_cs` và 72 câu y khoa. VietNote có token info (Base, Full FT, Upper FT). `conf_splice`: chỉnh cổng phía Việt trên `dev_v2_vi_select`, lưới phía Anh đăng ký trước. Oracle và taxonomy | Hybrid v2 bản đầu | Nghe tiếp |
| 03/12 | Nhãn hợp nhất (phần Việt từ Gipformer, phần Anh từ Whisper) trên audio đã có cục bộ: `distill@v6` (5,0 giờ), `vss_cs@v5` (4,0 giờ), VietSpeech / viVoice (3,3 giờ); tải thêm nếu còn chỗ. Dựng hỗn hợp VE05w | Pool nhãn hợp nhất | Nghe nốt dev v0 |
| 04/12 | Train VE05w (A1, cùng A3 nếu kịp; A0 là `ve03a_wise065` đã có), quét WiSE, sàng lọc trên `*_select` và dev CS v0 đã nghe | Ứng viên một model | Nghe 30–50 câu nhãn giả |
| 05/12 | 3 seed cho nhánh thắng; export 4 chế độ sherpa; `confirm`; khoá ngưỡng hybrid v2 với model mới | Model chốt | — |
| 06/12 | Chấm một lần trên E0 sạch (ViMD test, Bud500, Speech-MASSIVE, PhoAudiobook) và các bộ "đã nhìn" (G0 / C1 / C0 / HF, gắn nhãn), cho cả hệ một model lẫn hybrid v2 | Bảng số cuối | — |
| 07/12 | Báo cáo `reports/pro/final_2026-12-07.md` và cập nhật TODO_pro | Báo cáo | Duyệt |

Ngoài phạm vi tuần này: 3.1 bản v1, 3.2 (C2), 3.9 bản xác nhận, 4.3, 4.4, 4.5, 4.6, 5.2, 6.3, 8.1, mục 7 (thu âm). Lịch 4 tuần cũ dùng lại sau hạn.

**Train trên Colab (01/12, theo yêu cầu: tài khoản buiquangvinh.work, mọi thứ trong một thư mục Drive).**

- **Quyền dữ liệu:** người dùng cho phép đưa dữ liệu train cục bộ lên Drive riêng, chỉ để train, không áp cho Kaggle hay chia sẻ. Ghi ở [colab_drive_private.yaml](configs/dataset/colab_drive_private.yaml).
- **Gói:** `C:/Users/goose/vietnote_colab` (3,1 GB: 4 file tar khoảng 1 GB, notebook, README). Dựng bằng [pack_vietnote_colab.py](scripts/colab/pack_vietnote_colab.py), chạy lại được, hỗn hợp mới chỉ thêm shard.
  - Chứa 3 hỗn hợp `ve05w_fused`, `ve05w_fused_20h`, `conventional_real_cs_local`, kèm 5 cấu hình dùng chúng.
  - Icefall ghim commit `9c966762` mang theo dạng tar; recipe dựng lại 46 symlink vào đó.
- **Lệnh train:** dựng chung ở [vietnote_ft_args.py](scripts/dataset/vietnote_ft_args.py) cho cả máy lẫn Colab. Test golden [test_vietnote_ft_args.py](tests/model/test_vietnote_ft_args.py) khớp nguyên văn lệnh cũ.
- **Runner Colab** [vietnote_colab_train.py](scripts/colab/vietnote_colab_train.py) và **notebook** [vietnote_ft_colab.ipynb](scripts/colab/vietnote_ft_colab.ipynb).
- **Chạy thử trọn vòng ở máy (WSL, GPU):** giải nén gói → bung icefall → symlink → đổi đường dẫn audio → train 5 bước → trọng số gọn, report, chép kết quả. Đạt.
- 👤 Người dùng tự kéo thả thư mục lên My Drive.
- (01/12) Lần chạy Colab đầu dừng ở ô cài k2. Colab có torch 2.14.1+cu130, còn k2 mới có wheel cho torch 2.14.0, 2.15.0, …
  - Ô k2 giờ tự cài lại bản torch gần nhất có wheel k2, cùng CUDA, ở đây là `2.14.0+cu130`. Train chạy ở tiến trình con nên không cần khởi động lại runtime.
  - Đã chạy thử logic chọn wheel với danh sách k2 thật, giả lập Python 3.12. Đã kiểm kho PyTorch có wheel `2.14.0+cu130` cho cp312.
  - Chỉ cần upload lại file `vietnote_ft_colab.ipynb`.

**Lịch GPU cho chấm cuối (ghi 01/12).** Hybrid v2 cần Whisper có word timestamps; Whisper cũ trên các bench không có trường words. Ước khoảng 2,5 giây GPU mỗi câu:

- C1 (1 260 câu) và C0 (658 câu): gần như mọi câu là câu nghi, nên chạy Whisper trên toàn bộ, khoảng 80 phút. Không phụ thuộc model chốt, nên chạy ngay khi GPU rảnh (02–04/12).
- G0 và 4 bộ E0 sạch: chỉ câu nghi theo model chốt (khoảng 1–3% câu), chạy 06/12.
- VietNote có token info (CPU, RTF khoảng 0,04): E0 sạch 22,8 giờ mất khoảng 1 giờ cho mỗi chế độ (FP32, INT8); G0, C1, C0 và HF thêm khoảng 30 phút.

**Tiến độ chấm cuối (01/12).** Model và cấu hình đã chốt (A0, hybrid `deliverable_2026_12_01`), nên các bước giải mã chạy sớm. Giải mã không đọc nhãn; manifest câu nghi đã bỏ trường nhãn.

- [x] C1, C0: Whisper mọi câu. Bước `bandwidth`: 70 / 1 260 và 26 / 658 câu băng hẹp (< 5 kHz). `fuse` theo luật câu nghi ghép 228 câu C1 và 187 câu C0; bản ghép mọi câu ra `+hyb_all`.
- [x] ve03a FP32 token info trên E0 sạch, C1, C0, G0. Base FP32 và Gipformer trên E0 sạch.
- [x] ve03a INT8 trên E0 sạch.
- [x] Whisper câu nghi qua [run_pro_final_whisper_suspects.sh](scripts/experiments/run_pro_final_whisper_suspects.sh):
  - E0 sạch: 1 321 câu, 2,36 giờ, RTF 0,39.
  - G0: 1 313 câu, 1,38 giờ, RTF 0,49.
- [x] `bandwidth` và `fuse`:
  - E0: 176 câu có ghép; 49 câu băng hẹp, cổng chặn 5 chỗ.
  - G0: 257 câu có ghép; 73 câu băng hẹp, cổng chặn 14 chỗ.
- [x] Router E0: 13 404 / 14 916 câu đi Gipformer. Các câu còn lại đi nhánh hybrid, phần lớn ở Speech-MASSIVE (1 263 câu, do tên riêng tiếng Anh).
- [x] Đối chứng Base + Whisper (mục 3.8): kho Whisper dùng chung giữa các khung vì Whisper không phụ thuộc khung. `suspects --only-missing` chỉ chạy thêm phần câu nghi riêng của Base, tức 35 câu ở E0.
  - Hybrid ve03a không đổi, đã kiểm sha.
  - Base + Whisper trên E0 có 175 câu ghép.
- [x] [run_pro_final_decodes_seen.sh](scripts/experiments/run_pro_final_decodes_seen.sh) xong 01/12: lát 8 kHz, Gipformer (G0 / C1 / C0 / HF), Base (G0 / C1 / C0), ve03a INT8 (G0 / C1 / C0).
  - Ba lượt HF (ve03a, Base, ve03a INT8) dừng ở câu 1 722: `e0_vietmed_utt_id_test_000865` dài 49 giây làm ONNX offline lỗi Reshape (giới hạn khoảng 45 giây; báo cáo HF cũ cũng gặp).
  - `decode_vietnote_tokens.py` giờ cắt câu > 40 giây thành đoạn 20 giây như `decode_vietnote_offline.py`, nối token và dời timestamp. Parity 30 / 30 câu ngắn khớp. Đây là câu duy nhất > 40 giây trong mọi manifest chấm cuối và dev.
  - Chạy tiếp từ chỗ dừng: [run_pro_final_hf_resume.sh](scripts/experiments/run_pro_final_hf_resume.sh).
- [x] `fuse` Base trên C1 / C0 (210 / 185 câu có ghép). Router ve03a trên G0 / C1 / C0: 2 954 / 4 400, 49 / 1 260 và 53 / 658 câu đi Gipformer.
- [x] HF chạy tiếp xong (8 716 / 8 716 câu cho ve03a, Base, ve03a INT8; meta ghi `chunked_ids_this_run`). RTF trên HF lẫn với job khác, lấy RTF từ E0.
- [x] Whisper câu nghi HF: 1 853 câu, RTF 0,22. Phần riêng của Base: 31 câu G0, 41 câu HF.
- [x] `bandwidth` HF: 400 / 1 894 câu băng hẹp. `fuse` ve03a HF: 506 câu có ghép, cổng băng hẹp chặn 31. `fuse` Base G0 / HF: 235 / 449 câu ghép. Router HF: 6 442 / 8 716 câu đi Gipformer.
  - Đo bổ sung băng tần cho 31 câu nghi riêng của Base ở G0 rồi fuse lại. Hybrid ve03a G0 / E0 và Base E0 giữ nguyên sha.
- [x] **3 seed công thức A0 (L4, 02/12).** s1, s2 train trên Colab (L4, torch 2.14.0+cu130), cùng cấu hình `vietnote_ve03a_freeze_low_enc` (3 epoch, 2 698 bước), lấy `epoch-1_avg` + WiSE α 0,65. Đã kiểm: WiSE lặp lại cho A0 ra đúng sha của A0; sha `epoch-1_avg` của s1 khớp report (s2 thiếu report trong phần zip đã tải). Sàng lọc FP32 trên `*_select` và dev chẩn đoán, ra `pro/screen/ve03a_seeds_colab`. Độ lệch gồm cả khác biệt máy (A0 train ở máy), không thuần seed.

  | Dev | Metric | Base | A0 | s1 | s2 | mean ± sd (3 seed) |
  | --- | --- | --- | --- | --- | --- | --- |
  | `dev_v2_vi_select` | WER | 9,01 | 8,94 | 8,96 | 8,99 | 8,96 ± 0,02 |
  | `dev_v2_vi_select` | Latin phát sinh /100 | 0,82 | 1,06 | 1,18 | 0,94 | 1,06 ± 0,12 |
  | `dev_cs_v0_select` | CS-WER (S+D) | 11,27 | 13,38 | 12,68 | 14,08 | 13,38 ± 0,70 |
  | `dev_cs_v0_select` | Recall thuật ngữ chưa gặp | 87,44 | 86,47 | 86,96 | 85,51 | 86,31 ± 0,74 |
  | `dev_interim_cs` | CS-WER (S+D) | 19,09 | 13,64 | 15,27 | 14,36 | 14,42 ± 0,82 |
  | `dev_interim_cs` | Recall chưa gặp | 76,23 | 81,61 | 78,03 | 80,27 | 79,97 ± 1,81 |
  | `dev_med_diag72` | CS-WER (S+D) | 58,00 | 56,00 | 56,67 | 60,00 | 57,56 ± 2,14 |

  - Bên VI công thức rất ổn định (sd WER 0,02).
  - Lợi ích CS trên `dev_interim_cs` so với Base lặp lại ở cả 3 seed (CS-WER −3,8 đến −5,5). A0 là seed may nhất: s1 kém A0 +1,64 [+0,63; +2,80]. Vậy số interim của A0 phóng đại công thức khoảng 0,8 điểm (hiệu ứng chọn người thắng; interim từng dùng để chọn).
  - Trên `dev_cs_v0_select`, cả 3 seed đều kém Base về CS-WER. Đây là tính chất của công thức, không do seed.
  - **Chốt 02/12 (người dùng đồng ý):** bàn giao vẫn là A0 (đã export, đã chấm một phần). Báo cáo cuối in bảng 3 seed cạnh số A0: [render_pro_final_report.py](scripts/experiments/render_pro_final_report.py) có mục "Độ ổn định theo seed" (`--seed-screen`, mặc định `pro/screen/ve03a_seeds_colab`), có test.
- **Mọi hyps cho bảng cuối đã đủ** (tám hệ × năm bộ; `+hyb_all` chỉ có ở C1, C0). Còn lại: chọn lại `tau_w_en` (06/12, cần CSV nghe duyệt). Nếu ngưỡng đổi thì chạy lại `fuse` và `router` (vài phút), rồi `score` và render.
- [x] **Lát 8 kHz giả lập trên dev** (hybrid deliverable, luật câu nghi, `bandwidth_khz` gán 4,0; ra `hybrid_v2/narrow8k_deliv_ve03a`, so với Base 8 kHz, cụm `speaker_cluster`):

  | Lát | A0 8 kHz vs Base 8 kHz | A0 + hybrid vs Base 8 kHz | Ghi chú |
  | --- | --- | --- | --- |
  | `dev_v2_vi_select` (850 câu) | WER +0,03 [−0,09; +0,13] | như A0 (không ghép câu nào) | 6 câu nghi; cổng chặn 1 vì băng hẹp |
  | `dev_cs_v0_select` (77 câu) | WER +0,28 [+0,10; +0,53]; S+D +1,76 [−0,80; +4,41] | WER +0,18 [0,00; +0,42]; S+D +0,70 [−1,21; +2,68] | 39 câu có Whisper, ghép 3; chặn vì băng hẹp 24 |

  - VI: không xấu hơn Base. CS: phần xấu hơn đến từ chính A0 ở 8 kHz, không từ hybrid (hybrid kéo A0 về gần Base). WER tổng vẫn chạm biên (cận dưới 0,00) trên 77 câu. Ngưỡng "không xấu hơn" không được đăng ký bằng số, nên báo nguyên CI và ghi là **đạt bên VI, chạm biên bên CS**. Augment băng hẹp (5.2) là hướng sửa sau hạn.
- [ ] 06/12, khi `tau_w_en` đã chốt: `bandwidth` → `fuse` → `router` → `score --baseline base,ve03a+hyb` → [render_pro_final_report.py](scripts/experiments/render_pro_final_report.py) (đã thử trên bộ giả dựng từ dev).

---

## 11 · 👤 Quyết định (chốt 01/12 theo đề xuất)

| Quyết định | Mục liên quan | Đã chốt |
| --- | --- | --- |
| Hạn chót và bàn giao | Toàn bộ | ≤ 1 tuần (07/12); một model CPU và hệ tốt nhất (cho phép hybrid) |
| Các cổng định lượng (Phụ lục A) | 4.2, 5.1, 6.3, 8 | Dùng số ở Phụ lục A |
| `code_switch_OM` | 3.1, 3.2, 4.1 | Chỉ đánh giá cục bộ (dev và C2), không train |
| Bộ E0 giữ ngoài phân phối | 5.1, 6.2, 8.3 | ViMD test, Bud500, Speech-MASSIVE, PhoAudiobook; không train ViMD / Bud500; LSVSC train được phép |
| ViMD train (NC-ND) | 6.2, 6.3 | Không dùng |
| License GigaSpeech2 / VietMed train | 4.1, 5.1, 6.2 | Kiểm thẻ dữ liệu khi định dùng, ghi vào `configs/dataset/vietnote_sources.yaml` |
| Lưu trữ | Toàn bộ | Dọn D: trước (đã xoá 22 file, khoảng 10,7 GB) |
| Nghe duyệt | 3.1, 4.1 | Khoảng 50 câu/ngày: 130 câu dev CS v0 trong 01–03/12, sau đó 30–50 câu nhãn giả |
| Thu âm có đồng thuận | 3.2, 6.2, 7 | Hoãn sau hạn |
| Nguồn glossary cho biasing | 4.4 | Hoãn sau hạn |
| Chép đúng lời nói hay chuẩn hoá theo vùng | 6.4 | Chép đúng lời nói (giống nhãn ViMD) |
| Hybrid trong sản phẩm | 3.8, 8.3 | Bàn giao cả hai: một model và hybrid v2 |
| Train trên Colab (01/12) | 10 | Các bước train chạy trên Colab bằng tài khoản buiquangvinh.work; dữ liệu train được lên Drive riêng (ngoại lệ cho `kaggle_cloud_ok`, không áp cho Kaggle); người dùng tự upload thư mục gói |
| Gipformer trong "hệ tốt nhất" (01/12) | 4.2w, 10 | Chấm cuối báo cả hai hệ: VietNote + Whisper và router R2 (VietNote + Gipformer + Whisper). Router ghi rõ dữ liệu train của Gipformer chưa rõ. Chọn hệ bàn giao sau khi xem E0 |

---

## Phụ lục A · Mục tiêu cuối (chốt 01/12)

Bảng này so với **Base**. Các cổng trong 4.2, 5.1 và 6.3 là **cổng giai đoạn**, so với nhánh đối chứng của giai đoạn đó, nên hai loại không mâu thuẫn.

| Track | Bộ chọn → bộ báo cáo → bộ test cuối | Mục tiêu |
| --- | --- | --- |
| CS, một model | `dev_cs_select` → `dev_cs_report` → C2 | Recall thuật ngữ chưa gặp +5 điểm (CI > 0), S+D −3 điểm (CI < 0) so với Base. Token Latin phát sinh thuần Việt ≤ Base + 0,5. `dev_v2_vi` ΔWER ≤ +0,3 (cận trên CI ≤ +0,5) |
| CS, hybrid | như trên | Recall chưa gặp ≥ `align_splice`, S+D ≤ `align_splice`, token Latin phát sinh ≤ Base + 0,5, lát băng hẹp (giả lập 8 kHz; VietMed dev khi có) không xấu hơn Base |
| Phổ thông | `dev_v2_vi_select` + DataHive dev → `dev_v2_vi_report` → E0 sạch | WER −0,5 điểm (CI < 0), không lát thời lượng nào xấu hơn +0,3 |
| Giọng vùng | `dev_v2_vi_select` → `dev_v2_vi_report` + lát vùng VietMed → E0 ViMD test | Giọng Trung −1,0 điểm (CI < 0), khoảng cách Trung − Bắc thu hẹp ≥ 25%, Bắc và Nam không xấu hơn +0,3 |

---

## Phụ lục B · Số liệu giọng vùng trên `dev_v2_vi@1` (30/11)

Tạo bằng [vietnote_region_breakdown.py](scripts/diagnostics/vietnote_region_breakdown.py), offline FP32, profile `gipbench_strict_v1`, CI bootstrap 1 000 vòng theo `speaker_cluster`, seed 0. Toàn bộ số liệu: `data/work/vietnote/analysis/region_dev_v2_vi/summary.json`.

| Vùng | Câu | Token | Base | Full FT | Upper FT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Bắc | 677 | 45 029 | 7.47 | 7.40 | 7.48 |
| Trung | 541 | 34 768 | 11.45 | 11.33 | 11.30 |
| Nam | 473 | 30 761 | 9.20 | 9.21 | 9.19 |
| Tất cả | 1 691 | 110 558 | 9.20 | 9.14 | 9.16 |

| Khoảng cách | Base | Full FT | Upper FT |
| --- | --- | --- | --- |
| Trung − Bắc | +3.98 [+2.95, +4.97] | +3.92 [+2.90, +4.91] | +3.82 [+2.78, +4.81] |
| Nam − Bắc | +1.73 [+0.81, +2.87] | +1.81 [+0.90, +2.96] | +1.71 [+0.78, +2.85] |

Lỗi trên 1 000 token, Base:

| Vùng | S | D | I |
| --- | ---: | ---: | ---: |
| Bắc | 24.8 | 20.8 | 29.1 |
| Trung | 51.3 | 29.5 | 33.8 |
| Nam | 32.2 | 25.0 | 34.8 |

Khoảng cách Trung − Bắc gồm S 2,65 điểm (khoảng 66%), D 0,87 (22%) và I 0,47 (12%).

Phân loại lỗi thay thế, Base, trên 1 000 token, Trung so với Bắc:

| Lớp | Trung | Bắc | Tỉ lệ |
| --- | ---: | ---: | ---: |
| Chỉ sai thanh | 3.9 | 1.2 | khoảng 3,2 lần |
| Sai nguyên âm (có thể kèm thanh) | 4.2 | 1.6 | khoảng 2,7 lần |
| Khác (nhiều thành phần) | 36.8 | 18.8 | khoảng 2,0 lần |
| Chỉ sai âm đầu | 3.1 | 2.5 | khoảng 1,2 lần |

Ở giọng Trung, nhãn thiếu dấu gây 72 lỗi thay thế (ví dụ `tram`, `khong`, `mot`, `muoi`), biến thể vùng gây 14 lỗi. Không có câu nào mà nhãn thiếu dấu ở ≥ 60% âm tiết. Nếu bỏ qua cả hai loại lỗi này, Trung giảm 11.45 → 11.21 và khoảng cách Trung − Bắc còn +3.79.

Cặp lỗi thay thế thường gặp:

- Trung: `nó→là`, `cái→cây`, `bắc→bắt`, `hàng→hằng`, `hồ→hộ`, `bán→ban`, `thật→thực`, `đỉnh→điểm`, `tui→tôi`.
- Nam: `tui→tôi`, `ngàn→nghìn`, `hằng→hàng`, `dạng→dạn`, `nghỉ→nghĩ`, `loài→loại`.

Tỉnh khó nhất (Base, ≥ 15 câu): Bình Thuận 18.30, Quảng Ngãi 13.94, Kiên Giang 13.23, Quảng Bình 13.15, Đắk Nông 13.06, Sóc Trăng 12.96, Hà Tĩnh 12.94, Thừa Thiên Huế 12.89.

---

## Phụ lục C · Bản đồ code

| Có sẵn | Vai trò |
| --- | --- |
| [src/gipbench/infer/decode.py](src/gipbench/infer/decode.py) | Giải mã sherpa: hotwords cùng từ gây nhiễu, `--save-logprobs`, `blank_penalty` |
| [scripts/experiments/decode_vietnote_offline.py](scripts/experiments/decode_vietnote_offline.py) | Giải mã offline có thể chạy tiếp, `--chunk-sec`, `--max-single-sec` |
| [scripts/experiments/decode_whisper_dev.py](scripts/experiments/decode_whisper_dev.py) | Whisper trên dev, chạy trong WSL GPU |
| [scripts/experiments/vietnote_hybrid_fusion.py](scripts/experiments/vietnote_hybrid_fusion.py) | `align_splice`, `llm_ger`, các lệnh `eval-dev` và `fuse` |
| [scripts/dataset/run_vietnote_cs_ft.py](scripts/dataset/run_vietnote_cs_ft.py) | `train`, `wise`, `soup`, `screen`, `confirm` |
| [scripts/dataset/build_ve04_mixtures.py](scripts/dataset/build_ve04_mixtures.py) | Mẫu dựng hỗn hợp, gồm `mix_cuts` và leak gate |
| [src/gipbench/model/select/interpolate_ckpt.py](src/gipbench/model/select/interpolate_ckpt.py) | WiSE-FT |
| [src/gipbench/dataset/pseudolabel/](src/gipbench/dataset/pseudolabel/) | `agreement`, `agreement_filter`, `distill`, `vss_cs_run` |
| [src/gipbench/dataset/release/](src/gipbench/dataset/release/) | `clean_pool`, `acoustic_audit`, `leak_audit`, `make_dev_split`, `build_dev_cs`, `build_bench`, `register` |
| [scripts/diagnostics/vietnote_region_breakdown.py](scripts/diagnostics/vietnote_region_breakdown.py) | Lỗi theo vùng (30/11) |

| Mới | Mục |
| --- | --- |
| `scripts/dataset/build_dev_cs_pro.py`, `scripts/dataset/split_dev_by_cluster.py` | 3.1, 3.4 |
| `configs/bench/benchmarks/cs_fresh_v1.yaml` | 3.2 |
| `src/gipbench/bench/slices.py`, `scripts/dataset/ft_lexicon.py` | 3.3 |
| `src/gipbench/core/viet_syllable.py`, `scripts/diagnostics/vietnote_error_taxonomy.py` | 3.5 |
| `scripts/diagnostics/oracle_combination.py` | 3.6 |
| `scripts/experiments/sweep_decode.py` | 3.7 |
| `--save-token-info` (decode.py), `--word-timestamps` (decode_whisper_dev.py), `scripts/diagnostics/audio_bandwidth.py`, `scripts/dataset/make_bandlimited_dev.py`, `fuse_conf_splice` cùng các lệnh `sweep` và `lock` | 3.8 |
| `src/gipbench/dataset/pseudolabel/fused_teacher.py` | 4.1, 5.1 |
| `scripts/dataset/build_ve05_mixtures.py`, `configs/model/experiments/vietnote_ve0{5,7,8}_*.yaml` | 4.2, 5.1, 6.3 |
| `scripts/diagnostics/vimedcss_label_convention.py` | 4.3 |
| `--alpha-map` và `--task-vector` (interpolate_ckpt.py) | 4.6, 8.1 |
| `BandlimitAugment` hoặc `scripts/dataset/augment_bandlimit.py` | 5.2 |
| `weights_by: region` (mix_cuts.py) | 6.3 |
| `configs/research/pro/*.yaml` | Mọi thí nghiệm (L3) |
