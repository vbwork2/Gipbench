# GIPBench · Báo cáo tiến độ

**Cập nhật ngày 20/11/2026**

Mục tiêu nghiên cứu là giảm lỗi nhận dạng từ tiếng Anh trong lời nói tiếng Việt bằng fine-tune Gipformer 1.5, đồng thời giữ chất lượng nhận dạng câu thuần Việt.

- Đã xây và khóa **4 track benchmark**, từ tiếng Việt phổ thông đến lời nói Việt–Anh trong và ngoài y khoa.
- Đã thiết kế **X0–X6** để đo riêng tác động của replay tiếng Việt, dữ liệu Việt–Anh thật, nhãn giả, TTS, phạm vi fine-tune và giải mã.
- Đã lọc các pool train và dựng dev tiếng Việt độc lập với **1.691 câu, 9,06 giờ, 1.219 người nói**.
- X0 gốc đã chấm xong và **không đạt** ngưỡng giữ chất lượng. X0 với learning rate thấp hơn đã train đủ **2.400 batch**, đang chờ kết quả so sánh checkpoint trên dev VI.

---

## Xây benchmark từ bốn track có mục đích riêng

| Track | Cách chọn nguồn và câu | Quy mô |
| --- | --- | ---: |
| **G0 · Tiếng Việt phổ thông** | Lấy nguyên split test của VIVOS, Common Voice 27 và bốn bộ G-Group. Hai nguồn đầu là giọng đọc, G-Group là lời nói tự nhiên. | 4.400 câu |
| **C0 · Việt–Anh y khoa** | Lấy nguyên split `hard` của ViMedCSS, gắn tag tiếng Anh theo quy ước của dự án và lưu cả tag gốc để đối chiếu. | 658 câu |
| **C1 · Việt–Anh ngoài y khoa** | Từ phần G-Group của G0, giữ các câu có ít nhất một span `<en>` sau duyệt. Gồm công nghệ (465), giáo dục (346), tài chính (294), hành chính công (155). | 1.260 câu |
| **E0 · Đối chiếu trên dữ liệu công khai** | Lấy nguyên các split đã chọn của 11 bộ, gồm cả lời nói tự nhiên, giọng đọc và y khoa. | 32.203 câu |

E0 gồm FLEURS VI, Common Voice 17, VietMed, PhoAudiobook, LSVSC, Bud500, GigaSpeech2 VI, ViMD, ViMedCSS test và hai split Speech-MASSIVE. C1 dùng lại audio G0. Gói v1.1.3 ghi nhận **36.236 câu phân biệt** sau khi loại đếm trùng.

[Datasheet benchmark](../docs/datasheet_bench_v1.md) · [Thông tin gói v1.1.3](../data/share/gipbench-bench-v1.1.3/release.json)

---

## Từ dữ liệu nguồn đến benchmark đã khóa

1. **Nhập dữ liệu theo split và revision cố định.** Manifest ghi ID câu, nguồn, người nói nếu có, miền nội dung, bản chép và hash audio. ViMedCSS được đổi về **16 kHz mono**, còn VIVOS, Common Voice và G-Group giữ nguyên byte audio nguồn.
2. **Gắn và duyệt span tiếng Anh.** C0 có hai bộ tag để đối chiếu quy ước dự án với nhãn gốc. Với C1, dùng trang nghe duyệt để quyết định theo thuật ngữ, giữ nguyên lời thoại G-Group và duyệt riêng **9 câu chứa `ai`** vì cách đọc phụ thuộc ngữ cảnh.
3. **Đóng phiên bản và kiểm tái lập.** Khóa manifest bằng SHA-256. C0 v1.1 thêm cờ video trùng ViMedCSS train. E0 v1.1 bổ sung audio và SHA-256 cho đủ **32.203 câu**. Tái dựng G0, C0 và C1 đã khớp hash audio từng câu. Bộ chấm độc lập v1.1.3 kèm đầu ra tham chiếu.
4. **Chấm cùng giao thức.** Áp dụng `gipbench_strict_v1` cho cả bản chép chuẩn và đầu ra. Chế độ `final` kiểm đủ ID và lưu WER, CS-WER, độ thu hồi thuật ngữ cùng CI 95% bootstrap ghép cặp. Ba pipeline **Dataset → Model → Bench** trao đổi qua manifest và artifact có phiên bản.

[Tiền xử lý và nhãn benchmark](../docs/datasheet_bench_v1.md#4-tiền-xử-lý-và-nhãn-phái-sinh) · [Giao thức chấm](../docs/benchmark_protocol_v1.md) · [Kiến trúc](../docs/ARCHITECTURE.md)

---

## Kết quả tham chiếu cho thấy hai mục tiêu cần đo riêng

| Hệ tham chiếu | G0 WER | C1 CS-WER | E0 WER |
| --- | ---: | ---: | ---: |
| **Gipformer 1.5, beam 4** | **15,21%** | 70,25% | **7,33%** |
| VieGem-ASR, greedy | 22,27% | 82,39% | 8,56% |
| **Whisper large-v3** | 27,55% | **53,91%** | — |
| Qwen3-ASR-0.6B | 28,49% | 74,71% | — |

- Whisper giảm **16,35 điểm phần trăm CS-WER** so với Gipformer trên C1, với CI 95% **[−20,10, −12,93]**. Trên G0, Gipformer có WER thấp nhất trong bốn hệ đã đo.
- Với VieGem, thêm KenLM giảm WER G0 từ **22,27% xuống 20,72%**, đồng thời tăng CS-WER C1 từ **82,39% lên 85,13%**. RNN LM thử với Gipformer cũng chưa cho thấy cải thiện CS-WER C1 có ý nghĩa thống kê.

WER đo tỷ lệ lỗi trên token sau chuẩn hóa. CS-WER đo lỗi trên các đoạn tiếng Anh. Cả hai chỉ số đều càng thấp càng tốt. Dấu `—` biểu thị hệ chưa có số E0 trong bảng kết quả đối chiếu.

[Datasheet, mục 8 về hệ tham chiếu](../docs/datasheet_bench_v1.md) · [Chẩn đoán phương pháp](audits/phase4_methods.md)

---

## Đã xác định vấn đề của dev cũ và siết chống rò rỉ

- **E3 v1 xếp hạng sai chiều.** Checkpoint `ck4132` giảm **23,09 điểm** CS-WER trên dev cũ, nhưng tăng **21,62 điểm** trên C1. Audit ghi nhận **91%** câu ViMedCSS trong dev cũ chung video với train.
- **Audit phát hiện trùng theo nguồn.** Có **388 câu C0** và **1.514 câu ViMedCSS trong E0** đến từ video cũng xuất hiện trong ViMedCSS train. C0 và lát ViMedCSS của E0 được dùng để chẩn đoán trong miền y khoa. Kết luận về nhiều miền dựa trên C1 và các phép kiểm độc lập đã định trước.
- **Đã đưa kiểm rò rỉ vào pipeline.** Stage 0 chặn lỗi nghiêm trọng trước khi train. Phép kiểm dùng ID nguồn, clip, văn bản, SHA-256 và dấu vân tay âm thanh để lọc pool. Báo cáo kiểm được lưu cùng model card.
- **Đã tách từ vựng train và đánh giá.** Catalog train còn **727 thuật ngữ** sau khi lọc, và **820 thuật ngữ** được giữ riêng để đo khả năng nhận dạng thuật ngữ chưa gặp khi fine-tune.

[Đối chiếu checkpoint E3](audits/phase4_methods.md#đối-chiếu-ứng-viên-e3-v1) · [Audit nghiên cứu](audits/full_research_audit_vi.md) · [Báo cáo dấu vân tay audio](leak/acoustic_final/acoustic_report.md)

---

## Đã có dev VI độc lập, còn thiếu dev Việt–Anh chính thức

| Dữ liệu | Tiến độ |
| --- | --- |
| **Dev VI độc lập** | Đã tạo `dev_v2_vi@1` từ ViMD validation. **1.691 câu, 9,06 giờ, 1.219 người nói**. Sau khi loại một đoạn audio trùng với test E0, cổng báo **0 lỗi rò rỉ nghiêm trọng** khi đối chiếu 6 benchmark đã khóa và 12 pool train. |
| **Dev tạm** | Đã nghe duyệt **766 câu ứng viên**. Phát hành **323 câu Việt–Anh** và **213 câu thuần Việt**. Đã loại các video được giữ làm dev khỏi pool train tương ứng. |
| **Dev Việt–Anh độc lập** | ViMedCSS validation còn **73 câu y khoa** sau lọc. Cần thêm lời nói Việt–Anh tự nhiên ngoài y khoa có ID người nói và nhãn đã nghe duyệt. Ngưỡng phát hành là **ít nhất 1.500 câu, 4 miền và 100 người nói**. |

Kiểm chất lượng nhãn giả VSS trên **300 câu nghe duyệt** ghi nhận lỗi span **5,1%** với CI 95% **[3,4%, 7,7%]**. Trong các câu giữ lại được chấm, **13,6%** có từ Anh thiếu tag hoặc được viết theo âm tiếng Việt. Đây là lý do theo dõi thêm độ thu hồi từ Anh khi dùng VSS.

[Báo cáo dựng dev VI](../data/dev/dev_v2_vi.jsonl.report.json) · [Checklist dữ liệu và dev](../TODO.md) · [Hướng dẫn tái lập](../docs/RUNBOOK.md#dev-độc-lập)

---

## Dữ liệu train có bản chép do người cung cấp

| Pool | Cách xây và quy mô | Vai trò trong fine-tune |
| --- | --- | --- |
| **VIVOS train `@v3`** | Giọng đọc tiếng Việt, nhãn người. Sau lọc còn **10.555 câu, 13,96 giờ, 42 người nói**. | Replay để giữ năng lực tiếng Việt. Đây là nguồn train duy nhất của hai lượt X0. |
| **ViMedCSS train `@v4`** | Lời nói Việt–Anh y khoa, nhãn người. Từ **11.832** câu gốc còn **3.868 câu, 7,53 giờ** sau khi loại video trùng benchmark, văn bản gần trùng và audio lỗi hoặc trùng. | Đã chuẩn bị cho nhóm CS thật của X2–X5. E3 trước đó dùng bản `@full`. |
| **Common Voice 27 `cv_other@v3`** | **859 câu, 1,04 giờ, 170 người nói** từ `validated` và `other`. Loại người nói test/dev, câu nhắc trùng CV17 test và giới hạn 30 câu mỗi người. Nhiều bản chép là câu nhắc chưa xác nhận. | Pool replay dự phòng. E3 dùng một phiên bản Common Voice train cũ. |
| **Confusable `@v3`** | **586 câu** tiếng Việt gần âm với thuật ngữ Anh, chọn từ chính VIVOS train. | Dùng để thử tăng tần suất lấy mẫu câu dễ nhầm. Cùng audio với VIVOS nên được khử trùng khi trộn. |
| **CS tự nhiên ngoài y khoa** | `pool/cs_natural@1` là đầu vào đã thiết kế cho bốn miền mục tiêu. Còn thiếu nguồn có ID người nói và quyền sử dụng phù hợp. | Cần bổ sung cho X2–X5 và tách người nói, nguồn ghi âm khỏi `dev_v2_cs`. |

[Registry phiên bản dữ liệu](../configs/dataset/releases.yaml) · [Model card X0](../results/e4_x0/artifacts/seed-0/model_card.json)

---

## Dữ liệu train từ nhãn giả và giọng tổng hợp

| Pool | Cách xây và quy mô | Vai trò trong fine-tune |
| --- | --- | --- |
| **VietSuperSpeech CS `vss_cs@v4`** | Audio thật, bản chép tự động. Lọc bằng đồng thuận giữa các ASR và ngưỡng lỗi phần tiếng Việt. Nghe kiểm mẫu, rồi bỏ video dành cho dev tạm. Còn **1.087 câu, 4,01 giờ, 241 video**. | X4 thử thay **10%** hỗn hợp train bằng pool này. |
| **Replay tự chưng cất `distill@v5`** | Câu thuần Việt từ VietSuperSpeech. Giữ câu mà Gipformer gốc cho cùng bản chép khi giải mã greedy và beam. Sau lọc trùng và tách dev tạm còn **1.394 câu, 5,02 giờ**. | E3 đã dùng bản cũ. Bản hiện tại là pool đã chuẩn bị, nằm ngoài hai lượt X0. |
| **TTS Việt–Anh** | Đã tạo **2.232 câu kịch bản** cho **504 thuật ngữ** lấy từ catalog train. Còn bước tổng hợp bằng giọng được phép dùng, kiểm lại bằng ASR và phát hành pool. | X5 sẽ so tỷ lệ **10% và 30%** audio tổng hợp để đo giá trị của dữ liệu TTS. |

[Registry phiên bản dữ liệu](../configs/dataset/releases.yaml) · [Quy trình TTS](../docs/tts_pipeline.md) · [Checklist E4](../TODO.md)

---

## Chiến thuật fine-tune để giữ tiếng Việt

- **Bắt đầu từ Gipformer 1.5 RNN-T.** Recipe gốc đóng băng embedding và hai stack đầu của encoder, giữ transducer và tắt CTC phụ sau các phép thử độ ổn định. Dữ liệu audio có tăng cường tốc độ và mô phỏng kênh điện thoại.
- **Giữ ngân sách giữa các đối chứng.** X0–X5 được thiết kế với **2.400 batch/seed**, hai seed và tối đa **8 lượt dùng mỗi audio nguồn**, tính cả biến thể tốc độ. Lượt X0 thử learning rate thấp dùng một seed. Model card ghi tỷ trọng trộn thực tế và trạng thái sampler.
- **Chọn checkpoint trên dev độc lập.** Thiết kế E4 ưu tiên CS-WER thấp trong các ứng viên giữ được WER tiếng Việt, tránh tăng chèn từ Anh và tránh làm xấu từng miền quá ngưỡng. Pipeline hỗ trợ **WiSE-FT**, nội suy trọng số model gốc và model đã fine-tune, với hệ số được xét trên dev. X0 gốc chốt trước checkpoint cuối.
- **Bài học từ A4 và E3.** Đã thử trộn CS thật, nhãn giả, replay và câu dễ nhầm. Các lần thử làm giảm chất lượng ở tập đánh giá. E4 bắt đầu bằng replay riêng để kiểm recipe trước khi đưa lại dữ liệu Việt–Anh.

[Cấu hình X0](../configs/model/experiments/e4_x0.yaml) · [Lượt thử A4](history/a4_trial_report.md) · [Cấu hình E3](../configs/model/experiments/e3_v1.yaml) · [Luật chọn checkpoint](audits/phase4_methods.md#luật-chọn-checkpoint-đăng-ký-trước-cho-e4)

---

## Ma trận X0–X6 kiểm từng thay đổi

| Lượt | Chiến thuật | Câu hỏi cần trả lời |
| --- | --- | --- |
| **X0 · Replay** | Chỉ train VIVOS có nhãn người. Bản đầu dùng LR **3 × 10⁻⁴**. Lượt kế tiếp dùng **1 × 10⁻⁴** và chọn trên dev VI. | Bản thân recipe có làm giảm chất lượng tiếng Việt? |
| **X1 · Learning rate** | Quét **10⁻⁴, 3 × 10⁻⁴, 10⁻³** trên replay. Chọn mức lớn nhất đạt ràng buộc tiếng Việt ở cả hai seed. | Learning rate nào còn giữ được năng lực gốc? |
| **X2 · Phạm vi cập nhật** | Giữ cùng dữ liệu như X3, đóng băng encoder, chỉ train prediction network và joiner. | Cập nhật phần dự đoán token giúp được bao nhiêu khi giữ nguyên encoder? |
| **X3 · CS thật** | Trộn **65% replay và 35% Việt–Anh thật** từ ViMedCSS đã lọc và CS tự nhiên ngoài y khoa. | Dữ liệu thật có giảm lỗi Việt–Anh trên nhiều miền trong khi vẫn giữ tiếng Việt? |
| **X4 · Nhãn giả** | Thay **10%** hỗn hợp X3 bằng `vss_cs@v4`. Theo dõi cả độ thu hồi từ Anh. | Nhãn giả đem lại lợi ích gì so với chỉ dùng CS thật? |
| **X5 · TTS** | Thay **10% hoặc 30%** hỗn hợp X3 bằng TTS đã kiểm. Đo độ thu hồi thuật ngữ giữ riêng. | Audio tổng hợp có giúp nhận dạng thuật ngữ chưa gặp khi fine-tune? |
| **X6 · Giải mã** | Giữ cùng artifact, so greedy, beam 4 và LM với hệ số **0,1 / 0,3 / 0,5**. | Phần cải thiện nào đến từ cách giải mã? |

Đã triển khai cấu hình và quy trình chạy X0–X6. Tiến độ thực nghiệm hiện tập trung ở X0. X2–X5 còn phụ thuộc pool CS tự nhiên, X1–X5 cần dev Việt–Anh đạt chuẩn, và X5 cần pool TTS đã xác minh.

[Hướng dẫn chạy ablation E4](../docs/RUNBOOK.md#2c-chạy-ablation-e4) · [Checklist thí nghiệm](../TODO.md)

---

## X0 gốc chạy xong và không đạt ngưỡng chất lượng

**Cấu hình đã chạy** · seed 0, learning rate **3 × 10⁻⁴**, **2.400 batch**, chỉ dùng replay VIVOS có nhãn người. Đã lưu checkpoint `ck2400`, xuất ONNX INT8 và chấm đủ 4.400 câu G0 với cùng chế độ giải mã như model gốc.

| Chỉ số | Gipformer gốc | X0 seed 0 |
| --- | ---: | ---: |
| WER trên toàn bộ G0 | **15,21%** | **20,17%** |
| WER trên 3.036 câu thuần Việt của G0 | 9,79% | 10,68% |

WER G0 tăng **4,96 điểm phần trăm**, CI 95% **[+4,39, +5,56]**. Ngưỡng đã đặt là mức tăng tối đa **0,30 điểm** và cận trên CI tối đa **0,50 điểm**. Mức tăng tập trung ở bốn bộ G-Group lời nói tự nhiên, khoảng **+6,76 đến +11,38 điểm**. Kết quả seed 0 xác nhận cấu hình này làm giảm chất lượng và là căn cứ để kiểm lại recipe trước khi thêm dữ liệu Việt–Anh.

[Báo cáo chấm G0](../results/e4_x0/seed-0/report.md) · [Kết quả kiểm ngưỡng](../results/e4_x0/seed-0/acceptance.json) · [Model card](../results/e4_x0/artifacts/seed-0/model_card.json)

---

## X0 learning rate thấp đã train xong, đang chờ đánh giá

- Đã chuẩn bị Colab và bộ dữ liệu trên Drive, gồm index và **12 shard** (`000–011`). Notebook đã chạy trên **Tesla T4**.
- Lượt `e4_x0_lr1e4_vi` chạy seed 0 với learning rate **1 × 10⁻⁴**. Log xác nhận hoàn thành **2.400 batch** và lưu `checkpoint-2400.pt` trên Drive.
- Thư mục kết quả đã có `hyps.jsonl` của Gipformer gốc trên `dev_v2_vi`. **Chưa xác minh được báo cáo so checkpoint hoặc artifact cuối** cho biến thể này khi chốt báo cáo. Tiêu chí chọn checkpoint là giảm WER trên dev VI với cận trên CI 95% của ΔWER **≤ 0 điểm**. Nếu không có ứng viên đạt, bộ chọn giữ model gốc.

[Cấu hình thí nghiệm](../configs/model/experiments/e4_x0_lr1e4_vi.yaml) · [Log train trên Drive](https://drive.google.com/file/d/1uvs-PVivR2SdiuJ86NfFPlCJXcAqNCN2/view) · [Kết quả dev VI trên Drive](https://drive.google.com/drive/folders/1pAnea51iQvuAmCwvauQseJD-lrH9Lkr3)

---

## Các mốc tiếp theo

| Ưu tiên | Mốc | Điều kiện hoàn thành |
| --- | --- | --- |
| 1 | Chốt lượt X0 learning rate thấp | Có bảng WER và CI 95% của từng checkpoint so với model gốc trên `dev_v2_vi`, kèm quyết định chọn checkpoint hoặc giữ model gốc. |
| 2 | Hoàn thiện dev Việt–Anh độc lập | Đạt 1.500 câu, 4 miền, 100 người nói sau lọc. Kiểm xem tập dev có phát hiện mức suy giảm của `ck4132` đã thấy trên C1. |
| 3 | Chạy các biến thể E4 có kiểm soát | Dùng cấu hình X1–X6 đã chuẩn bị. Khi dữ liệu và đối chứng đạt yêu cầu, đo tác động của learning rate, phạm vi cập nhật model, CS thật, nhãn giả, TTS và cách giải mã. |

Để kết luận mô hình cải thiện trên nhiều miền, CS-WER trên C1 phải giảm ở ít nhất **hai miền ngoài y khoa** với cận trên CI 95% của mức thay đổi dưới 0. Cận trên CI 95% của mức tăng WER trên câu thuần Việt G0 tối đa **+0,50 điểm**. Tính đến 20/11/2026, các kết quả đã xác minh chưa đạt mốc kết luận này.

[Checklist và mốc E4](../TODO.md) · [Giao thức chọn checkpoint](audits/phase4_methods.md#luật-chọn-checkpoint-đăng-ký-trước-cho-e4)
