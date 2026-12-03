# Tinh chỉnh VietNote-Zipformer-78M cho nhận dạng tiếng nói chuyển mã Việt–Anh

GIPBench · Báo cáo nghiên cứu thăm dò · 29/11/2026

## Tóm tắt

Nghiên cứu đánh giá liệu tinh chỉnh VietNote-Zipformer-78M có thể giảm lỗi nhận dạng từ tiếng Anh trong câu tiếng Việt mà vẫn giữ độ chính xác trên lời nói thuần Việt. Ứng viên VE03-A được huấn luyện trên 10,00 giờ audio, đóng băng khối embedding và ba cụm encoder đầu, rồi nội suy trọng số với checkpoint gốc. Trên `dev_interim_cs@1` gồm 323 câu, CS-WER offline FP32 giảm từ 39,09% xuống 25,45%, tương ứng −13,64 điểm phần trăm (KTC 95% từ −18,41 đến −9,38). WER offline FP32 trên 1.691 câu thuần Việt thay đổi từ 9,20% xuống 9,16%. Trên tập chẩn đoán tách nguồn 72 câu, khoảng tin cậy của thay đổi CS-WER giao 0 ở cả bốn chế độ.

## Bối cảnh và câu hỏi nghiên cứu

Trong câu tiếng Việt có chen từ tiếng Anh, vài lỗi ở tên riêng hoặc thuật ngữ có thể làm sai nội dung quan trọng dù tỷ lệ lỗi từ trên cả câu vẫn thấp. Nghiên cứu này kiểm tra ba câu hỏi. Tinh chỉnh trên một hỗn hợp khoảng 10 giờ có giảm lỗi ở phần tiếng Anh so với VietNote tiền huấn luyện không? Độ chính xác trên câu thuần Việt thay đổi bao nhiêu? Mức thay đổi ở tập phát triển có xuất hiện trên tập chẩn đoán tách nguồn và qua các chế độ giải mã hay không?

## Công trình liên quan

VietNote-Zipformer-78M cung cấp các bản nhận dạng offline và streaming dựa trên Zipformer [1, 2]. ViMedCSS xây dựng tập lời nói có thuật ngữ tiếng Anh trong câu tiếng Việt ở lĩnh vực y khoa, còn VietSuperSpeech bổ sung lời nói hội thoại với bản chép giả nhãn ở nguồn gốc [3, 4]. WiSE-FT nội suy checkpoint tiền huấn luyện với checkpoint đã tinh chỉnh. Công trình gốc đánh giá phương pháp này trên thị giác máy tính [5]. Ở đây, GIPBench áp dụng phép nội suy cho ASR và đánh giá riêng phần chuyển mã, phần thuần Việt và tập chẩn đoán tách nguồn.

## Dữ liệu và phương pháp

Hỗn hợp huấn luyện cục bộ có 4.841 câu và 10,0039 giờ audio duy nhất. Theo thời lượng, hỗn hợp gồm 4,0005 giờ chuyển mã nội câu, 2,0011 giờ hội thoại tiếng Việt và 4,0023 giờ tiếng Việt đọc. Phần chuyển mã gồm 1,9894 giờ từ VietSuperSpeech, 1,9847 giờ từ ViMedCSS và 0,0264 giờ từ DataHive. Bản chép có cả nhãn do người cung cấp và nhãn giả. [Kiểm kê hỗn hợp](../../data/work/vietnote/corpus/mixtures/conventional_real_cs_local/verification.json)

VE03-A giữ cố định khối embedding và các cụm encoder 0–2, khoảng 18,39 triệu tham số. Thí nghiệm cập nhật các cụm encoder 3–5, decoder và joiner, khoảng 59,29 triệu tham số, với ScaledAdam, learning rate cơ sở 0,0005 và seed 0. Sau khi huấn luyện, ứng viên `ve03a_wise065` kết hợp 65% trọng số trung bình tại epoch đầu với 35% trọng số tiền huấn luyện theo WiSE-FT. VE02 dùng cùng hỗn hợp và nội suy cùng hệ số để so sánh với phương án đóng băng một phần encoder. [Cấu hình VE03-A](../../configs/model/experiments/vietnote_ve03a_freeze_low_enc.yaml) · [Log huấn luyện](../../data/work/vietnote/runs/ve03a_freeze_low_enc/training_report.json) · [WiSE-FT](https://arxiv.org/abs/2109.01903)

Mỗi ứng viên được so với VietNote tiền huấn luyện ở cùng chế độ Sherpa-ONNX. Giải mã dùng modified beam search với beam 4. Khi streaming, audio được nạp theo khối 100 ms và đệm 660 ms im lặng ở cuối. Ba tập chính có vai trò khác nhau trong quy trình đánh giá. [Mã đánh giá](../../scripts/dataset/run_vietnote_cs_ft.py) · [Cấu hình giải mã](../../scripts/diagnostics/vietnote_parity.py)

| Tập đánh giá | Số câu | Token Anh | Cụm | Vai trò |
|---|---:|---:|---:|---|
| `dev_interim_cs@1` | 323 | 550 | 61 | Chuyển mã, dùng để chọn ứng viên |
| `dev_diag_cs_verified` | 72 | 150 | 67 | Chẩn đoán tách nguồn, nhãn đã được người xác minh |
| `dev_v2_vi@1` | 1.691 | 0 | 1.219 | Tiếng Việt thuần, đánh giá đầy đủ ở hai chế độ offline |

WER là tổng số lỗi thay thế, xóa và chèn chia cho số từ tham chiếu. CS-WER lấy số lỗi được quy về phần tiếng Anh chia cho số token tiếng Anh tham chiếu. Recall thuật ngữ là tỷ lệ lượt xuất hiện của thuật ngữ tham chiếu được nhận dạng đúng. Khoảng tin cậy (KTC) 95% dùng 1.000 lần bootstrap ghép cặp theo trường `unit` trong mã chấm. Chênh lệch là điểm của ứng viên trừ điểm của mô hình tiền huấn luyện, tính trước khi làm tròn. [Định nghĩa chỉ số và bootstrap](../../src/gipbench/core/evalstats.py)

## Kết quả

### Tập chuyển mã dùng để chọn ứng viên

Trên `dev_interim_cs@1`, CS-WER của VE03-A giảm từ 10,00 đến 13,64 điểm phần trăm tùy chế độ. Các khoảng tin cậy bên dưới so sánh VE03-A với VietNote tiền huấn luyện. [Đánh giá VE03-A](../../data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json) · [Đánh giá VE02](../../data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/confirm_report.json)

| Chế độ | Baseline | VE02 + WiSE-FT | VE03-A + WiSE-FT | Chênh lệch VE03-A | KTC 95% |
|---|---:|---:|---:|---:|---:|
| Offline FP32 | 39,09% | 29,09% | 25,45% | −13,64 | [−18,41, −9,38] |
| Offline INT8 | 39,45% | 26,73% | 26,55% | −12,91 | [−17,25, −8,82] |
| Streaming FP32 | 41,09% | 32,00% | 31,09% | −10,00 | [−15,09, −5,30] |
| Streaming INT8 | 38,55% | 28,91% | 27,64% | −10,91 | [−15,87, −6,62] |

Ở offline FP32, recall thuật ngữ tăng từ 80,48% lên 86,45%. Số lỗi chèn tại ranh giới Việt–Anh giảm từ 19,45 xuống 11,45 trên 100 token tiếng Anh tham chiếu. VE03-A có CS-WER thấp hơn VE02 khoảng 3,64 điểm ở chế độ này và 0,18 điểm ở offline INT8. So sánh giữa hai ứng viên dựa trên điểm đo, còn các khoảng tin cậy trong bảng dùng chung đối chứng tiền huấn luyện.

### Tập tiếng Việt thuần

Trên 1.691 câu, WER offline FP32 giảm từ 9,20% xuống 9,16% với chênh lệch −0,043 điểm phần trăm (KTC 95% [−0,113, +0,022]). WER offline INT8 giảm từ 9,90% xuống 9,77% với chênh lệch −0,136 điểm (KTC 95% [−0,251, −0,024]). Ở offline FP32, số token giống từ tiếng Anh bị chèn tăng từ 0,83 lên 1,18 trên 100 câu. WER gộp và số token tiếng Anh chèn thêm phản ánh hai mặt khác nhau của chất lượng bản chép. [Đánh giá VE03-A](../../data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json)

### Tập chuyển mã tách nguồn

Trên 72 câu chẩn đoán, cả bốn KTC của chênh lệch đều chứa 0. Offline FP32 và streaming FP32 cho điểm CS-WER bằng đối chứng. Hai chế độ INT8 cho chênh lệch theo hai hướng. [Đánh giá VE03-A](../../data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json)

| Chế độ | Baseline | VE03-A + WiSE-FT | Chênh lệch | KTC 95% |
|---|---:|---:|---:|---:|
| Offline FP32 | 74,67% | 74,67% | 0,00 | [−7,41, +6,90] |
| Offline INT8 | 74,00% | 79,33% | +5,33 | [−3,39, +15,05] |
| Streaming FP32 | 75,33% | 75,33% | 0,00 | [−8,94, +6,49] |
| Streaming INT8 | 83,33% | 82,00% | −1,33 | [−10,00, +5,71] |

![Chênh lệch CS-WER theo chế độ giải mã, với khoảng tin cậy bootstrap 95 phần trăm](raw_materials/figures/cs_wer_delta.png)

*Hình 1. Chênh lệch CS-WER của VE03-A so với VietNote tiền huấn luyện. Điểm nằm bên trái đường 0 biểu thị mức giảm lỗi. Thanh ngang thể hiện KTC 95%.*

## Thảo luận

Thứ hạng ứng viên phụ thuộc vào tiêu chí lựa chọn. Trong vòng sàng lọc offline FP32, VE04-A đạt CS-WER 21,64% trên tập tạm và chèn 2,33 token giống từ tiếng Anh trên 100 câu thuần Việt ở tập 300 câu. VE03-A đạt 25,45% và 1,33 ở hai chỉ số đó. Quy tắc sàng lọc ưu tiên ứng viên đạt đồng thời ngưỡng lỗi chuyển mã và ngưỡng giữ chất lượng tiếng Việt. [Sàng lọc vòng 2](../../data/work/vietnote/runs/_sherpa_screen_r2/sherpa_screen_report.json)

Tập phát triển tạm tham gia chọn ứng viên, còn tập chẩn đoán tách nguồn cũng được chấm trong lúc sàng lọc. KTC đo độ bất định khi lấy mẫu lại cụm trong từng tập. Chúng chưa bao gồm độ lệch do chọn ứng viên hay biến động giữa các seed huấn luyện. Thành phần giả nhãn và quy mô 72 câu trên tập tách nguồn tiếp tục giới hạn khả năng suy rộng sang thuật ngữ, người nói và lĩnh vực mới. Một thí nghiệm đối chứng nhiều seed và một tập giữ lại đa nguồn được khóa trước khi chọn mô hình sẽ giúp kiểm tra khả năng lặp lại của mức giảm lỗi.

## Kết luận

VE03-A kết hợp đóng băng một phần encoder với WiSE-FT cho kết quả thăm dò tốt trên 323 câu chuyển mã của GIPBench, đồng thời giữ WER offline thuần Việt gần mức tiền huấn luyện. Kết quả trên 72 câu tách nguồn để ngỏ câu hỏi tổng quát hóa. Bằng chứng hiện có hỗ trợ việc thử nghiệm tiếp cấu hình này trên tập giữ lại lớn hơn.

## Hồ sơ tái lập

Báo cáo sử dụng mã GIPBench tại commit `de92df2` và các kết quả đã lưu trong `data/work/vietnote/runs/`. Hồ sơ `confirm_report.json` trong thư mục của mỗi ứng viên có kết quả theo tập và chế độ giải mã, chênh lệch ghép cặp, SHA-256 của checkpoint và phiên bản mã chấm. Cấu hình huấn luyện, kiểm kê hỗn hợp và đầu ra sàng lọc được liên kết ở các mục tương ứng trong bản Markdown.

## Tài liệu tham khảo

1. [VietNote ASR. Kho mã nguồn và mô hình phát hành.](https://github.com/kaisye/vietnote-asr)
2. [Yao và cộng sự. Zipformer: A faster and better encoder for automatic speech recognition. ICLR, 2024.](https://arxiv.org/abs/2310.11230)
3. [Nguyen và cộng sự. ViMedCSS: A Vietnamese Medical Code-Switching Speech Dataset & Benchmark. LREC, 2026.](https://aclanthology.org/2026.lrec-1.445/)
4. [Do và cộng sự. VietSuperSpeech: A Large-Scale Vietnamese Conversational Speech Dataset for ASR Fine-Tuning in Chatbot, Customer Support, and Call Center Applications. arXiv, 2026.](https://arxiv.org/abs/2603.01894)
5. [Wortsman và cộng sự. Robust Fine-Tuning of Zero-Shot Models. CVPR, 2022.](https://arxiv.org/abs/2109.01903)
