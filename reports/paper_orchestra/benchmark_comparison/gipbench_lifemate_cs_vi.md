# Nhận dạng từ tiếng Anh trong lời nói tiếng Việt trên GIPBench và khả năng ứng dụng vào trợ lý LifeMate

Bản thảo nghiên cứu · 30/11/2026

## Tóm tắt

Một hệ nhận dạng có thể chép đúng phần lớn câu lệnh tiếng Việt nhưng bỏ sót tên tiếng Anh quyết định công cụ cần gọi. Chúng tôi khảo sát vấn đề này trên GIPBench bằng cách so sánh VietNote gốc, hai bản tinh chỉnh trên 10,00 giờ tiếng nói, bốn hệ ASR tham chiếu và hai cách hợp nhất bản chép. Trên tập phát triển, tinh chỉnh các tầng trên giảm CS-WER từ 39,09% xuống 25,45%. Trên 1.260 câu chuyển mã tự nhiên thuộc bốn miền (C1), CS-WER giảm từ 54,59% xuống 53,29%, với khoảng tin cậy 95% của chênh lệch từ −2,80 đến +0,14 điểm. Hệ ghép đoạn VietNote và Whisper đạt 46,61% trên C1 và tăng tỷ lệ nhận đúng thuật ngữ từ 53,82% lên 58,76%. Trên các bộ công khai của VietNote, tinh chỉnh tầng trên giảm lỗi âm tiết trên GigaSpeech2 vi nhưng tăng lỗi trên VietMed. Đối với LifeMate, một thí nghiệm trước đây với GipFormer cho thấy thay ASR có thể thay đổi điểm thực hiện tác vụ. Bài báo đề xuất phép thử ghép cặp để xác định liệu lợi ích trên span tiếng Anh có chuyển sang tham số công cụ và trạng thái ứng dụng khi dùng VietNote hay không.

**Từ khóa** — nhận dạng tiếng nói, chuyển mã Việt–Anh, Zipformer, tinh chỉnh, gọi công cụ bằng giọng nói.

## 1. Đặt vấn đề

Trong lệnh có tên ứng dụng hoặc tên liên hệ bằng tiếng Anh, chép sai một từ có thể đổi đối tượng của hành động. WER toàn câu cho mỗi token cùng trọng số nên có thể che khuất lỗi này. GIPBench cho phép quan sát riêng từ tiếng Anh trong câu và đo chi phí thích nghi trên lời nói thuần Việt. LifeMate bổ sung một tiêu chí ở cuối chuỗi xử lý, khi agent phải dùng bản chép để chọn công cụ, điền tham số và thay đổi trạng thái ứng dụng.

Nghiên cứu xét ba câu hỏi. (1) Thứ hạng các hệ thay đổi thế nào khi chuyển từ WER toàn câu sang CS-WER và recall thuật ngữ? (2) Mức cải thiện của checkpoint được chọn trên dev có lặp lại ở miền khác, chế độ streaming và các benchmark tác giả VietNote công bố? (3) Phép so sánh nào trên LifeMate có thể quy thay đổi ở kết quả tác vụ cho ASR?

### Quy ước tên mô hình

| Tên trong bài | Định danh thực nghiệm | Ý nghĩa |
|---|---|---|
| VietNote gốc | `vietnote_pretrained` | Zipformer 78M trước tinh chỉnh GIPBench |
| VietNote FT toàn mạng | `ve02_ep1_avg_wise065` (VE02) | Cập nhật toàn bộ mạng rồi nội suy |
| VietNote FT tầng trên | `ve03a_wise065` (VE03-A) | Giữ cố định các tầng thấp, ứng viên đơn được chọn trên dev |
| VietNote + Whisper (ghép đoạn) | `hybrid_align_splice` | VietNote FT toàn mạng và Whisper large-v3, ghép bằng căn chỉnh |
| VietNote + Whisper (hiệu đính LLM) | `hybrid_llm_ger` | Cùng hai ASR, dùng thêm GPT-4o-mini để hiệu đính |
| GipFormer gốc / GipFormer FT LifeMate | Gipformer 1.5 / bản tinh chỉnh trên train của kit LifeMate | Cặp đối chứng đã được đo trong ứng dụng trợ lý |

Trong các bảng ba checkpoint, “Gốc” chỉ VietNote gốc. Các mã VE trên hình là mã thí nghiệm tương ứng trong bảng trên. Các tên mô tả chỉ dùng trong bài để người đọc theo dõi nguồn trọng số.

## 2. Dữ liệu và phương pháp

![Sơ đồ tinh chỉnh và đánh giá ghép cặp](raw_materials/figures/method.png)

*Hình 1. Luồng huấn luyện ở trên và luồng đánh giá ở dưới. Các checkpoint dùng chung giao thức giải mã và được chấm theo cùng ID câu.*

### Dựng và khóa GIPBench

GIPBench lấy audio và bản chép tham chiếu từ các split của bên phát hành rồi gắn ID ổn định, lưu nguồn và băm SHA-256 cho từng tệp audio. Manifest, trường nhãn chính và quy tắc chấm được cố định theo phiên bản. Thay đổi câu, nhãn hoặc chuẩn hóa phải đi cùng phiên bản benchmark mới. C0 lấy đủ 658 câu ViMedCSS hard, đổi audio về 16 kHz mono và đánh dấu 388 câu đến từ video có trong ViMedCSS train. E0 v1.1 cố định 32.203 câu từ 11 bộ, trong đó báo cáo này dùng ba split tương ứng với model card. [Datasheet GIPBench](../../../docs/datasheet_bench_v1.md) · [Cấu hình E0 v1.1](../../../configs/bench/benchmarks/external_v1_1.yaml)

C0 giữ bản chép tiếng Việt và gắn `<en>` theo cách đọc. Ví dụ, một viết tắt đọc kiểu Anh được gắn thẻ, còn bản đọc kiểu Việt dùng nhãn tiếng Việt. Với G-Group, người duyệt chốt cách gắn thẻ cho 445 thuật ngữ dựa trên câu mẫu, rồi duyệt riêng 9 câu có cách đọc mơ hồ của `AI/ai`. C1 lấy các câu G-Group có ít nhất một span tiếng Anh theo quy tắc đó. Cả 1.260 clip C1 đều nằm trong G0, nên điểm hai track phản ánh hai góc đo trên dữ liệu có chồng lấn. G0 giữ cả lời nói đọc và tự nhiên để theo dõi chất lượng tiếng Việt. [Quy tắc gắn nhãn](../../../docs/datasheet_bench_v1.md#4-tiền-xử-lý-và-nhãn-phái-sinh) · [Quyết định thuật ngữ](../../../configs/dataset/labeling/term_decisions.tsv)

### Thu thập, kiểm tra và phân tích khám phá dữ liệu

Các tập có bản chép sẵn được nhập theo split và revision của nhà phát hành. Với dữ liệu hội thoại, dự án loại 558 clip từ kênh sách nói khi xây pool viVoice và chia DataHive theo cuộc hội thoại trước khi cắt đoạn (5 cuộc cho train, 3 cuộc cho dev). Ở DataHive, hai ASR độc lập phải đồng thuận trên span tiếng Anh đã chuẩn hóa. Trong nhánh train, 11 đoạn CS với 12 span qua bộ lọc, 313 đoạn còn bất đồng được chuyển sang hàng đợi rà soát. Trên mẫu kiểm tra ViMedCSS, cả hai teacher thường bỏ sót thuật ngữ y khoa, nên dữ liệu này giữ nhãn người cung cấp. Kho khả dụng cục bộ có 39,666 giờ audio duy nhất, trong khi hỗn hợp thực sự đưa vào hai lượt tinh chỉnh chỉ dùng 10,0039 giờ. [Kiểm kê nguồn, quyền sử dụng và kiểm tra teacher](../../VIETNOTE_DATA_FOUNDATION_REPORT.md)

Phân bố của benchmark quyết định cách đọc điểm. Trong 1.260 câu C1, công nghệ chiếm 465 câu, giáo dục 346, tài chính 294 và hành chính công 155. C0 có 658 câu từ 404 video, trong đó chỉ 270 câu đến từ video tách khỏi ViMedCSS train. G0 có 3.036 câu thuộc lát thuần Việt theo quy tắc lọc của scorer. Vì C1 nằm trong G0, cộng số câu của hai track sẽ đếm lặp audio. Clip G-Group thiếu ID người nói, nên khoảng tin cậy theo câu có thể hẹp nếu nhiều clip cùng giọng. Nhãn lời thoại phần lớn kế thừa từ nhà phát hành, còn thẻ tiếng Anh là lớp chú thích phái sinh. [Datasheet](../../../docs/datasheet_bench_v1.md) · [Phân bố và lát thuần Việt](../../VIETNOTE_FULL_BENCHMARK_REPORT.md)

### Phối dữ liệu huấn luyện

Khởi tạo từ VietNote-Zipformer-78M tại revision `69eec0a86fef25639996813d3e10fbe656659650`, giữ kiến trúc transducer và bộ từ vựng BPE 6.144 token. VietNote FT toàn mạng và VietNote FT tầng trên dùng chung 4.841 câu và 10,0039 giờ audio duy nhất. Tỷ lệ 40/20/40 tính theo thời lượng, với nhóm tiếng Việt làm dữ liệu giữ chất lượng trong quá trình học chuyển mã. Phần chuyển mã có 1.535 câu, 2.415 span tiếng Anh và 1.095 thuật ngữ khác nhau. [Model card VietNote](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming) · [Kiểm kê hỗn hợp](../../../data/work/vietnote/corpus/mixtures/conventional_real_cs_local/verification.json)

| Nhóm audio | Giờ | Nguồn |
| --- | ---: | --- |
| Chuyển mã Việt-Anh nội câu | 4,0005 | VietSuperSpeech 1,9894 h, ViMedCSS 1,9847 h, DataHive 0,0264 h |
| Hội thoại tiếng Việt | 2,0011 | VietSpeech 1,0834 h, viVoice 0,7226 h, DataHive 0,1952 h |
| Tiếng Việt đọc | 4,0023 | FLEURS vi 3,3391 h, Common Voice vi 27 đã lọc 0,6632 h |

Manifest train giữ nguồn nhãn theo từng clip. Nhóm chuyển mã kết hợp nhãn ViMedCSS với nhãn giả đã qua quy trình kiểm tra. Nhánh xử lý DataHive đối chiếu giả thuyết Qwen3-ASR và faster-whisper large-v3, yêu cầu nhất trí chính xác ở span tiếng Anh. Đối chiếu 4.841 mã băm audio train với G0, C0, C1 và ba split E0 trong báo cáo cho 0 tệp trùng theo SHA-256. Kiểm kê hỗn hợp ghi nhận 0 thuật ngữ thuộc danh sách giữ lại và 0 mục nghiêm trọng theo bộ kiểm tra đã cấu hình. Phép so hash ở cấp tệp và cờ video ở cấp nguồn đo hai dạng trùng lặp khác nhau. [Mã lọc dữ liệu](../../../scripts/dataset/vietnote_data_foundation_part2.py) · [Kiểm kê hỗn hợp](../../../data/work/vietnote/corpus/mixtures/conventional_real_cs_local/verification.json)

### Fine-tune, nội suy và sàng lọc

Huấn luyện cục bộ bằng Icefall trên RTX 3050 4 GB trong WSL2, FP16, ScaledAdam và lịch learning rate Eden. Learning rate cơ sở là 0,0005, seed là 0 và batch động có ngân sách 48 giây audio. Bộ lọc thời lượng 1-32 giây giữ đủ 4.841 clip. `warm_step=0` dùng ngay trọng số loss RNN-T simple/pruned 0,5/1,0. Cả VietNote FT toàn mạng và VietNote FT tầng trên chạy 3 epoch với 2.698 bước, đồng thời lưu trọng số tức thời và `model_avg` theo tiến trình huấn luyện. [Cấu hình VietNote FT toàn mạng](../../../configs/model/experiments/vietnote_ve02_real_cs.yaml) · [Log VietNote FT tầng trên](../../../data/work/vietnote/runs/ve03a_freeze_low_enc/training_report.json)

VietNote FT toàn mạng cập nhật toàn bộ 77,69 triệu tham số. VietNote FT tầng trên giữ embedding và các cụm encoder 0-2, tương đương 18,39 triệu tham số, đồng thời cập nhật các cụm 3-5, decoder và joiner, tương đương 59,29 triệu. Thiết kế này thử giữ ổn định đặc trưng âm học ở tầng thấp trong khi dành năng lực thích nghi cho các tầng trên. Các nhánh đối chiếu gồm VE03-B chỉ huấn luyện decoder và joiner, VE04-A lọc span VietSuperSpeech và tăng tỷ trọng thuật ngữ hiếm, cùng VE04-B bổ sung tiếng Anh có accent từ L2-ARCTIC. [Cấu hình VietNote FT tầng trên](../../../configs/model/experiments/vietnote_ve03a_freeze_low_enc.yaml) · [Đối chứng VE03/VE04](../../VIETNOTE_CS_FT_RESULTS.md#94-sàng-lọc-greedy-pytorch-cuda-vòng-2-_greedy_screen_r2--quyết-định-cấu-trúc-ve04)

WiSE-FT nội suy từng tensor giữa hai checkpoint cùng kiến trúc. Công thức là `w = (1 - α) × w_gốc + α × w_FT`. Ở `α = 0,65`, `w_FT` là `model_avg` tại cuối epoch 1. VietNote FT tầng trên được chọn sau sàng lọc greedy trên PyTorch rồi đối chiếu bằng Sherpa-ONNX offline FP32. Vòng 2 yêu cầu CS-WER trên `dev_interim_cs@1` tối đa 27,59% và mức chèn token giống từ Anh tối đa 1,33 trên 100 câu ở bộ thuần Việt 300 câu. VietNote FT tầng trên đạt 25,45% và 1,33. VE04-A đạt 21,64% và 2,33, vượt ngưỡng chèn. [Mã nội suy](../../../src/gipbench/model/select/interpolate_ckpt.py) · [Sàng lọc vòng 2](../../../data/work/vietnote/runs/_sherpa_screen_r2/sherpa_screen_report.json) · [WiSE-FT](https://arxiv.org/abs/2109.01903)

### Xuất ONNX và đo ghép cặp

Ứng viên được xuất encoder, decoder và joiner cho offline và streaming, bản FP32 và INT8 lượng tử theo kênh. Luồng thử streaming nạp audio theo khối 100 ms và đệm 660 ms ở cuối để thử phát chữ cuối câu. Bước xác nhận yêu cầu WER offline FP32 trên tập thuần Việt tăng tối đa 0,30 điểm và cận trên KTC tối đa +0,50 điểm. Trên dev chuyển mã, cận trên KTC của chênh lệch CS-WER phải dưới 0 ở cả bốn chế độ. Kiểm tra thêm độ lệch INT8 và lượt phát chữ trên 12 câu từ 20 giây. Các phép so sánh mở rộng dùng offline FP32 với Sherpa-ONNX 2.0.1, modified beam search 4 nhánh, 4 luồng CPU và từ vựng mở. Audio dài hơn 40 giây được chia đoạn 20 giây khi gặp. [Hồ sơ xuất model](../../../data/work/vietnote/runs/ve03a_wise065/confirm/export/export.json) · [Mã xác nhận](../../../scripts/dataset/run_vietnote_cs_ft.py) · [Mã giải mã offline](../../../scripts/experiments/decode_vietnote_offline.py)

GIPBench chuẩn hóa đối xứng bản chép và tham chiếu theo `gipbench_strict_v1`. WER tính `(S + D + I) / N` trên token khoảng trắng. CER đo khoảng cách chỉnh sửa ở mức ký tự. CS-WER quy lỗi về span `<en>`, kể cả lỗi chèn ở cạnh span. CS-WER S+D giữ tử số gồm lỗi thay và xóa để theo dõi lỗi từ Anh khi bỏ thành phần chèn. Recall thuật ngữ đo tỷ lệ lượt xuất hiện của thuật ngữ được nhận đúng. Chênh lệch bằng ứng viên trừ model gốc, tính trước khi làm tròn. KTC 95% lấy 1.000 mẫu bootstrap ghép cặp, seed 0, sau khi kiểm tập ID hai bên trùng manifest. [Giao thức GIPBench](../../../docs/benchmark_protocol_v1.md) · [Định nghĩa metric](../../../docs/evaluation_metrics_v1.md)

### Hợp nhất hai bản chép để phục hồi thuật ngữ

Thí nghiệm hợp nhất đã lưu giải mã audio bằng VietNote FT toàn mạng và Whisper large-v3 riêng rẽ. VietNote + Whisper (ghép đoạn) lấy bản chép VietNote làm khung. Bộ lọc Whisper xử lý câu rỗng, boilerplate, lặp suy biến và ký tự ngoài phạm vi Latin/Việt. Khi Whisper có token `en_like` mới, hệ căn chỉnh hai chuỗi bằng khóa bỏ dấu, gom vùng bất đồng liên tiếp và chỉ thay vùng chứa token Anh mới. Một vùng thay phải qua giới hạn độ dài và độ tương đồng tối thiểu 0,30 trên ký tự hoặc khung phụ âm. Chèn vào vùng trống chỉ cho phép cụm 1-2 token giống từ Anh. [Mã hợp nhất](../../../scripts/experiments/vietnote_hybrid_fusion.py)

Biến thể VietNote + Whisper (hiệu đính LLM) của thí nghiệm trước kích hoạt khi hai tập token `en_like` khác nhau, rồi gửi hai bản chép tới `gpt-4o-mini` để sửa chọn lọc. Hậu kiểm loại đầu ra rỗng, ký tự ngoài tập cho phép, boilerplate hoặc độ dài lệch ngưỡng, rồi dùng lại bản chép VietNote khi cần. Hai biến thể dùng bản chép dự đoán làm đầu vào. Tham chiếu và catalog thuật ngữ dùng ở bước đánh giá. Các số hybrid bên dưới được lấy từ lượt đo đã lưu với VietNote FT toàn mạng. [Báo cáo kiểm chứng hybrid](../../VIETNOTE_HYBRID_FUSION_VERIFICATION.md)

## 3. Kết quả trên GIPBench

### Các track đã khóa

G0 gồm VIVOS, Common Voice vi 27 và lời nói tự nhiên từ bốn miền G-Group. C1 gồm câu G-Group có thuật ngữ tiếng Anh thuộc công nghệ, giáo dục, tài chính và hành chính công. C0 v1.1 là lát khó của ViMedCSS. Cờ video giúp theo dõi kết quả trên 270 câu đến từ video vắng mặt trong ViMedCSS train. [Đặc tả G0](../../../configs/bench/benchmarks/general_v1.yaml) · [Đặc tả C1](../../../configs/bench/benchmarks/cs_ggroup_v1.yaml) · [Đặc tả C0](../../../configs/bench/benchmarks/code_switch_v1_1.yaml)

| Track (số câu) | Metric (%) | Gốc | VietNote FT toàn mạng | VietNote FT tầng trên | Δ VietNote FT tầng trên [KTC 95%] |
| --- | --- | --- | --- | --- | --- |
| G0 (4.400) | WER | 17,94 | 17,60 | 17,68 | −0,26 [−0,46, −0,06] |
| C1 (1.260) | WER | 25,87 | 25,10 | 25,06 | −0,80 [−1,21, −0,43] |
| C1 (1.260) | CS-WER | 54,59 | 54,15 | 53,29 | −1,30 [−2,80, +0,14] |
| C1 (1.260) | CS-WER S+D | 40,58 | 41,71 | 41,60 | +1,03 [+0,00, +1,99] |
| C1 (1.260) | Term recall | 53,82 | 53,16 | 52,83 | −1,00 [−2,05, +0,00] |
| C0 v1.1 (658) | WER | 18,65 | 18,74 | 18,62 | −0,03 [−0,30, +0,24] |
| C0 v1.1 (658) | CS-WER | 80,57 | 81,18 | 81,48 | +0,92 [−1,39, +2,90] |
| C0 v1.1 (658) | CS-WER S+D | 66,56 | 68,09 | 68,48 | +1,91 [+0,67, +3,33] |
| C0, video tách (270) | CS-WER | 82,35 | 80,00 | 80,94 | −1,41 [−6,28, +2,81] |
| C0, video tách (270) | CS-WER S+D | 68,00 | 68,94 | 69,41 | +1,41 [−0,58, +3,66] |

Ở G0, WER toàn tập đổi từ 17,94% xuống 17,68% và macro WER theo sáu nguồn đổi từ 19,94% xuống 19,64%. Trên lát thuần Việt, WER đổi từ 13,32% lên 13,34% và số token giống từ Anh bị chèn trên 100 câu giữ ở 3,19. Ở C1, số lỗi chèn quy về span Anh giảm từ 409 xuống 341. Số lỗi thay và xóa span Anh tăng từ 1.184 lên 1.214, và recall thuật ngữ đổi từ 53,82% xuống 52,83%. Hai thành phần thay đổi theo hai hướng và KTC 95% của CS-WER C1 chứa 0. Ở C0, CS-WER đổi từ 80,57% lên 81,48% trên toàn tập và từ 82,35% xuống 80,94% trên lát video tách. KTC 95% của lát video tách chứa 0.

### WER theo nguồn trong G0

| Bộ test | Số câu | Gốc | VietNote FT toàn mạng | VietNote FT tầng trên | Δ WER [KTC 95%] |
| --- | --- | --- | --- | --- | --- |
| VIVOS | 760 | 5,54 | 5,61 | 5,61 | +0,06 [−0,14, +0,24] |
| Common Voice vi 27 | 1.593 | 8,78 | 8,30 | 8,63 | −0,15 [−0,37, +0,06] |
| G-Group tech | 508 | 26,38 | 25,82 | 25,60 | −0,78 [−1,37, −0,15] |
| G-Group edu | 495 | 26,19 | 25,48 | 25,48 | −0,71 [−1,38, −0,05] |
| G-Group finance | 529 | 26,65 | 27,04 | 26,92 | +0,27 [−0,26, +0,86] |
| G-Group pubadmin | 515 | 26,13 | 25,36 | 25,62 | −0,51 [−1,20, +0,20] |

### Các hệ tham chiếu trong GIPBench

| Hệ thống | G0 WER | C1 WER | C1 CS-WER | C0 WER | C0 CS-WER |
| --- | --- | --- | --- | --- | --- |
| GipFormer 1.5 | 15,21 | 24,66 | 70,25 | 21,92 | 107,12 |
| VieGem-ASR | 22,27 | 34,38 | 82,39 | 21,05 | 84,54 |
| Whisper large-v3 | 27,55 | 35,51 | 53,91 | 26,25 | 88,52 |
| Qwen3-ASR-0.6B | 28,49 | 37,00 | 74,71 | — | — |

Điểm (%) lấy từ các lượt chấm đã có trên cùng track. Cấu hình giải mã phụ thuộc từng hệ thống. CS-WER có thể vượt 100% vì tính cả lỗi chèn. [Báo cáo benchmark đầy đủ](../../VIETNOTE_FULL_BENCHMARK_REPORT.md)

### Kết quả hệ hợp nhất đã lưu

Trên C1, VietNote + Whisper (ghép đoạn) đạt CS-WER 46,61%, giảm 7,54 điểm so với VietNote FT toàn mạng với KTC 95% từ −9,64 đến −5,58. VietNote + Whisper (hiệu đính LLM) đạt 46,78% CS-WER và 61,52% recall thuật ngữ. VietNote + Whisper (ghép đoạn) còn đạt 71,08% CS-WER trên C0 và 17,46% WER trên G0. Các phép đo này dùng hai bộ giải mã, với VietNote FT toàn mạng làm lượt nhận dạng thứ nhất. [Kiểm chứng hybrid](../../VIETNOTE_HYBRID_FUSION_VERIFICATION.md)

| Hệ trên C1 | WER (%) | CS-WER (%) | Recall thuật ngữ (%) |
|---|---:|---:|---:|
| VietNote gốc | 25,87 | 54,59 | 53,82 |
| VietNote FT toàn mạng | 25,10 | 54,15 | 53,16 |
| VietNote FT tầng trên | 25,06 | 53,29 | 52,83 |
| VietNote + Whisper (ghép đoạn) | 24,13 | **46,61** | 58,76 |
| VietNote + Whisper (hiệu đính LLM) | **23,87** | 46,78 | **61,52** |

So với VietNote gốc, hệ ghép đoạn giảm 7,98 điểm CS-WER trên C1 (KTC 95% [−10,38, −5,66]) và 14,82 điểm trên lát 270 câu y khoa tách video [−25,89, −5,77]. Trên G0, hệ này lại tăng số token giống tiếng Anh chèn nhầm từ 3,19 lên 4,51 trên 100 câu thuần Việt. Đối với trợ lý, lợi ích phục hồi tên trong câu chuyển mã phải được cân nhắc cùng nguy cơ chèn tên vào lệnh thuần Việt. [Kết quả theo miền và loại lỗi](../../VIETNOTE_FULL_BENCHMARK_REPORT.md)

### Kết quả vòng phát triển

| Cấu hình | Gốc | VietNote FT toàn mạng | VietNote FT tầng trên | Δ VietNote FT tầng trên [KTC 95%] |
| --- | ---: | ---: | ---: | ---: |
| Offline FP32 | 39,09 | 29,09 | 25,45 | −13,64 [−18,41, −9,38] |
| Offline INT8 | 39,45 | 26,73 | 26,55 | −12,91 [−17,25, −8,82] |
| Streaming FP32 | 41,09 | 32,00 | 31,09 | −10,00 [−15,09, −5,30] |
| Streaming INT8 | 38,55 | 28,91 | 27,64 | −10,91 [−15,87, −6,62] |

Các số trong bảng là CS-WER (%) trên `dev_interim_cs@1`, gồm 323 câu và 550 token tiếng Anh. Trên 1.691 câu thuần Việt ở `dev_v2_vi@1`, WER offline FP32 đổi từ 9,20% xuống 9,16%, với KTC 95% của chênh lệch từ −0,113 đến +0,022 điểm. Trên 72 câu chẩn đoán tách nguồn, offline FP32 giữ CS-WER 74,67% ở cả hai model và KTC 95% của cả bốn chế độ đều chứa 0. Nhóm đã xem điểm trên các tập dev, kể cả tập chẩn đoán tách nguồn, trong quá trình sàng lọc. [Xác nhận VietNote FT tầng trên](../../../data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json) · [Xác nhận VietNote FT toàn mạng](../../../data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/confirm_report.json)

## 4. Đối chiếu với benchmark công khai của VietNote

Bốn split công khai có 9.476 lượt đánh giá gồm FLEURS tiếng Việt (857), VIVOS (760), VietMed (3.437) và GigaSpeech2 tiếng Việt (4.422). VIVOS đồng thời là một phần của G0. Ba split còn lại lấy từ manifest E0 v1.1 đã khóa. VietNote công bố đã dùng split train của FLEURS và VIVOS trong tiền huấn luyện. VietMed và GigaSpeech2 là zero-shot theo báo cáo của tác giả model gốc. [Các bộ test của VietNote](https://github.com/kaisye/vietnote-asr/blob/main/docs/BENCHMARK.en.md#test-sets) · [Đặc tả E0 v1.1](../../../configs/bench/benchmarks/external_v1_1.yaml)

### SyER theo bộ chuẩn hóa VietNote 1.3

SyER đo lỗi âm tiết trên token tách theo khoảng trắng. Chuẩn hóa VietNote 1.3 chuyển số về dạng đọc, đưa văn bản về chữ thường và bỏ dấu câu. Bảng dưới chấm lại đầu ra offline FP32 của ba checkpoint trên cùng tham chiếu. Hàng FLEURS + VIVOS gộp số lỗi và số token của hai bộ rồi báo chênh lệch điểm. [Mã chuẩn hóa VietNote](https://github.com/kaisye/vietnote-asr/blob/main/src/vnasr/text.py)

| Bộ test | Số câu | Gốc | VietNote FT toàn mạng | VietNote FT tầng trên | Δ SyER [KTC 95%] |
| --- | --- | --- | --- | --- | --- |
| FLEURS vi | 857 | 5,71 | 5,76 | 5,76 | +0,05 [−0,08, +0,17] |
| VIVOS | 760 | 5,57 | 5,65 | 5,65 | +0,08 [−0,13, +0,26] |
| FLEURS + VIVOS | 1.617 | 5,68 | 5,73 | 5,73 | +0,06 |
| VietMed | 3.437 | 13,56 | 13,77 | 13,91 | +0,35 [+0,01, +0,59] |
| GigaSpeech2 vi | 4.422 | 9,67 | 9,03 | 9,10 | −0,57 [−0,66, −0,47] |

### WER và CER theo GIPBench

| Bộ test | Số câu | Gốc | VietNote FT toàn mạng | VietNote FT tầng trên | Δ WER [KTC 95%] |
| --- | --- | --- | --- | --- | --- |
| FLEURS vi | 857 | 5,56 / 3,23 | 5,67 / 3,24 | 5,65 / 3,26 | +0,09 [−0,02, +0,20] |
| VIVOS | 760 | 5,54 / 2,78 | 5,61 / 2,69 | 5,61 / 2,72 | +0,06 [−0,14, +0,24] |
| VietMed | 3.437 | 13,56 / 10,88 | 13,77 / 11,22 | 13,91 / 11,39 | +0,35 [+0,01, +0,59] |
| GigaSpeech2 vi | 4.422 | 9,62 / 5,67 | 8,98 / 5,34 | 9,05 / 5,41 | −0,57 [−0,66, −0,47] |

Bảng WER/CER dùng `gipbench_strict_v1`. Các ô model lần lượt là WER và CER (%), còn cột cuối là chênh lệch WER. Từ các cặp SyER, KTC 95% của GigaSpeech2 vi nằm dưới 0 và KTC của VietMed nằm trên 0. Trên 2.857 token `en_like` của GigaSpeech2 vi, độ chính xác đổi từ 35,00% lên 43,37%. `en_like` là phép nhận diện token Latin giống từ tiếng Anh theo bộ lọc của GIPBench. Số này bao gồm một số tên riêng và đơn vị đo. [Mã chấm các split công khai](../../../scripts/experiments/eval_hf_three_sets.py)

![Chênh lệch lỗi của VietNote FT tầng trên so với VietNote gốc](raw_materials/figures/paired_benchmark_deltas.png)

*Hình 2. Điểm là chênh lệch VietNote FT tầng trên trừ gốc. Thanh ngang là KTC 95% ghép cặp. Phía trái đường 0 biểu thị ít lỗi hơn.*

### Kết quả tác giả VietNote công bố

| Cấu hình gốc | VietMed | GigaSpeech2 vi | FLEURS + VIVOS | Dev chuyển mã | Từ Anh đúng trên dev |
| --- | ---: | ---: | ---: | ---: | ---: |
| Streaming FP32 | 13,87 | 10,65 | 6,88 | 9,62 | 75,5% |
| Offline FP32 | 13,44 | 9,67 | 5,69 | 8,64 | 76,5% |

Các cột đo SyER (%) và tỷ lệ từ Anh được nhận đúng trên dev 1.600 câu của tác giả. Model card cũng báo SyER streaming 6,89% trên riêng FLEURS vi. Nhóm VietNote đo trên Apple M1 Max. Các chênh lệch trong phần đo lại được tính bằng cặp model chạy cùng giao thức offline cục bộ. Manifest nguyên bản của dev chuyển mã và ID tập con 400 câu dùng với API chưa được tìm thấy trong nguồn công khai đã kiểm tra. Trên các tập con 400 câu công bố, VietNote streaming đạt SyER 9,54% ở dev chuyển mã và 6,45% ở FLEURS + VIVOS. Bản offline công bố lần lượt 8,40% và 5,32%. Các số này là mốc tham chiếu công bố cho những tập con cụ thể. [Model card và các tập con 400 câu](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming#evaluation) · [Bảng benchmark gốc](https://github.com/kaisye/vietnote-asr/blob/main/docs/BENCHMARK.en.md)

Trong phép so sánh do tác giả công bố trên toàn bộ dev CS, VietNote streaming nhận đúng 75,5% từ Anh, Whisper large-v3 đạt 67,8%, hynt Zipformer 150M đạt 35,5% và PhoWhisper large đạt 30,8%. Trên tập con 400 câu CS, VietNote streaming đạt 75,6%, Soniox 78,4% và Gemini 4 Argon 87,7%. Dev CS dùng chung nguồn với một phần train của VietNote. Tỷ lệ từ Anh đúng trong model card và CS-WER của GIPBench có cách tính khác nhau, đặc biệt ở lỗi chèn. Do thiếu ID và tham chiếu tương ứng cho dev CS của tác giả, điểm FT trên hàng này vẫn để ngỏ. [Kaisye, bảng so sánh ASR và API](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming#evaluation)

### FLEURS chấm văn bản hoàn chỉnh

Trên 857 câu FLEURS, cả ba checkpoint chạy cùng bộ chuyển số, thêm dấu câu FP32, viết hoa và sửa cách viết tên theo VietNote. WER đầy đủ của VietNote FT tầng trên đổi từ 12,43% xuống 12,42%. Mốc VietNote công bố là 12,42% cho offline và 13,55% cho streaming. Cột WER đầy đủ đếm cả dấu câu. WER bỏ dấu câu vẫn phân biệt chữ hoa, chữ thường và cách viết số. [Mã chấm văn bản hoàn chỉnh](https://github.com/kaisye/vietnote-asr/blob/main/scripts/score_written.py)

| Model | WER đầy đủ (%) | WER bỏ dấu câu (%) | SyER (%) |
| --- | --- | --- | --- |
| VietNote gốc | 12,43 | 9,33 | 5,71 |
| VietNote FT toàn mạng | 12,45 | 9,39 | 5,76 |
| VietNote FT tầng trên | 12,42 | 9,34 | 5,76 |

## 5. LifeMate và đánh giá chuyển giao

### Dữ liệu và hệ thống

LifeMate tiếp nhận audio lượt hiện tại cùng lịch sử, tạo bản chép, rồi chuyển ngữ cảnh cho agent để hỏi lại hoặc gọi công cụ. SDK thực thi lời gọi trong môi trường riêng cho từng mẫu, xuất trace và trạng thái ứng dụng. Kit gồm 1.545 mẫu train và 634 mẫu public. Thí nghiệm ASR trong miền giữ lại 300 mẫu train làm dev, còn 1.245 mẫu ở phía huấn luyện. Khi tính cả ngữ cảnh, 300 mẫu cung cấp 957 phát ngôn có tham chiếu (300 lượt cuối và 657 lượt lịch sử). Trong các lượt cuối, 111 câu có từ tiếng Anh và 44 câu có chữ số. Public có 11 ứng dụng vắng mặt trong train. Mức bao phủ từ vựng và sự phụ thuộc giữa các lượt trong một tác vụ vì vậy đều ảnh hưởng tới phép đo. [Hồ sơ hệ thống](../../../../lifemate/REPORT.md) · [Phân tích dữ liệu và dịch chuyển miền](../../../../lifemate/docs/research/e2e-gap-analysis/asr-generalization.md)

### Kết quả đã đo với GipFormer

| ASR của LifeMate | WER trong miền, 957 phát ngôn (%) | WER FLEURS (%) | WER VietMed (%) |
|---|---:|---:|---:|
| GipFormer gốc | 17,00 | 8,80 | 12,19 |
| GipFormer FT LifeMate | **8,74** | 11,47 | 15,39 |
| GipFormer nội suy 50% | 10,09 | 9,05 | 12,55 |

LifeMate dùng bộ chuẩn hóa `scoring_text` cho bảng này. Trên 111 lượt cuối có tiếng Anh, WER toàn câu giảm từ 18,64% xuống 10,45% sau tinh chỉnh. Với cùng agent API và cùng 300 ID, phép thử lịch sử ghi nhận điểm proxy tác vụ tăng từ 47,82 lên 53,67 (Δ +5,85, KTC 95% [2,28, 9,39]). Bản nội suy 50% đạt tiêu chí trong và ngoài miền đã đăng ký, còn tác động của nó lên agent chưa được xác nhận. [Đánh giá ASR trong và ngoài miền](../../../../lifemate/docs/research/e2e-gap-analysis/asr-generalization.md) · [Thử nghiệm thay ASR trong tác vụ](../../../../lifemate/REPORT.md)

Một phép đo khác dùng scorer proxy đã hiệu chỉnh và agent GPT-4.1-mini. Trên cùng 300 mẫu, GipFormer FT LifeMate đạt 57,89 điểm, thay đầu vào bằng bản chép chuẩn đạt 63,27 (Δ +5,39 theo số chưa làm tròn, KTC 95% [0,61, 9,94]). Sai sót sau nhận dạng vẫn đáng kể ở quyết định hỏi lại, suy ra tham số và chuỗi đọc rồi ghi. Tập 300 mẫu đã được dùng trong 59 thử nghiệm E2E/agent và mang vai trò dev. Bản đóng gói dự thi sử dụng GipFormer gốc với Qwen3-4B-Instruct-2507. Các kết quả dev với API và scorer proxy có ý nghĩa trong từng phép thử ghép cặp. [Phân tích khoảng cách E2E](../../../../lifemate/docs/research/e2e-gap-analysis/README.md) · [Cấu hình phát hành](../../../../lifemate/release/lifemate/README.md)

### Thiết kế phép thử VietNote trên LifeMate

Giả thuyết chuyển giao là việc giữ đúng tên ứng dụng, liên hệ hoặc thuật ngữ sẽ tăng tỷ lệ điền đúng tham số và hoàn thành đúng tác vụ. Đối chứng thực dụng là GipFormer hiện dùng. Cặp VietNote gốc và VietNote FT tầng trên cho phép ước lượng tác động riêng của tinh chỉnh. Hệ VietNote + Whisper (ghép đoạn) là một nhánh riêng để đo cả lợi ích và thời gian của lượt giải mã thứ hai.

1. Dùng cùng ID và audio cho lượt hiện tại lẫn lịch sử. Lưu cache theo checkpoint, decoder và cấu hình chuẩn hóa. Đánh dấu trước các span tiếng Anh, tên riêng và tham số có thể đối chiếu với nhãn. Dùng transcript chuẩn của train làm đối chứng cho phần sai số sau ASR.
2. Giữ cố định agent, prompt, các bản đọc phụ, SDK, trạng thái ban đầu và ngân sách thời gian. Ở tầng ASR, chấm WER, CS-WER, recall thuật ngữ và số từ tiếng Anh chèn trên câu thuần Việt. Ở tầng công cụ, đo tỷ lệ khớp tham số tên, quyết định hỏi lại, trạng thái cuối và điểm proxy cùng phiên bản.
3. Báo chênh lệch ghép cặp theo ID tác vụ, KTC 95%, số tác vụ thắng/thua và độ trễ p50/p95 cùng tỷ lệ vượt 30 giây trên phần cứng mục tiêu. Phân tích riêng trường hợp WER giảm nhưng agent ghi sai đối tượng. Dùng 300 mẫu hiện có cho chẩn đoán, rồi kiểm lại cấu hình đã chốt trên tập độc lập trước khi kết luận về khả năng chuyển giao.

Chưa có lượt E2E ghép cặp của VietNote FT tầng trên trong các kết quả LifeMate được khảo sát. Điểm GIPBench xác định ứng viên đem thử, còn mức cải thiện LifeMate vẫn là câu hỏi thực nghiệm.

## 6. Thảo luận và giới hạn

Thứ hạng theo điểm đo phụ thuộc bộ test. VietNote FT toàn mạng đạt WER G0 thấp nhất trong ba checkpoint VietNote, còn VietNote FT tầng trên đạt CS-WER C1 thấp nhất. Trên GigaSpeech2 vi, điểm SyER thấp nhất thuộc về VietNote FT toàn mạng (9,03%). Mức giảm 13,64 điểm CS-WER trên tập chọn checkpoint đi cùng mức thay đổi nhỏ hơn trên C1. KTC 95% của CS-WER C0 toàn tập chứa 0. Các bảng cho thấy chất lượng nhận dạng toàn câu, lỗi trên span tiếng Anh và chất lượng văn bản sau định dạng cần được đọc cùng nhau.

Trên C0, việc giữ riêng lát video tách khỏi ViMedCSS train giúp định vị một nguồn trùng lặp có thể kiểm tra. Trên C1 và GigaSpeech2 vi, đơn vị bootstrap thực tế là câu theo metadata hiện có. FLEURS dùng `sentence_id` để gom những bản thu đọc cùng câu, còn VietMed lấy mẫu theo 27 cụm người nói. KTC phản ánh biến động giữa các đơn vị đã lấy mẫu. Biến động do chọn ứng viên và do seed huấn luyện nằm ngoài ước lượng này. [Giao thức và kiểm tra trùng dữ liệu](../../../docs/benchmark_protocol_v1.md)

## 7. Kết luận

Trên GIPBench, GipFormer gốc có WER G0 thấp nhất trong các hệ tham chiếu được so sánh. Trong họ VietNote đơn, tinh chỉnh tầng trên cho CS-WER thấp nhất trên C1 nhưng đồng thời làm giảm recall thuật ngữ. Bằng chứng nhất quán hơn về phục hồi từ tiếng Anh đến từ phép ghép bản chép với Whisper trên C1 và lát video y khoa tách nguồn. Thứ hạng theo WER, CS-WER và recall khác nhau đủ để việc chọn ASR cho LifeMate phải dựa thêm vào độ đúng của tham số công cụ và kết quả tác vụ.

## Tái lập

Mã GIPBench tại commit `b8ffd8fc732d`. Checkpoint VietNote FT tầng trên có SHA-256 bắt đầu bằng `a6ff33a1feee38a2`. Scorer có SHA-256 bắt đầu bằng `03b49673d90b976a`. Mã chuẩn hóa VietNote tại commit `aacfa6c5370a` và bộ thêm dấu câu tại revision `8227a1ce93f0`. Các file ONNX FP32 của model gốc khớp SHA-256 giữa revision đã dùng và bản model card hiện tại. [Điểm và mã băm đầy đủ](raw_materials/benchmark_results.json) · [Nhật ký thí nghiệm](raw_materials/experimental_log.md)

Bản Markdown này kế thừa hồ sơ và bản thảo PaperOrchestra đã có của GIPBench (template ICLR 2025, commit công cụ `d9bae99`). Phần LifeMate tổng hợp từ các thí nghiệm đã lưu. Bản cập nhật không chạy lại pipeline sinh LaTeX hoặc suy luận ASR. [PaperOrchestra](https://github.com/google-research/paper-orchestra)

## Tài liệu tham khảo

1. [Kaisye. VietNote ASR và model card VietNote-Zipformer-78M-Streaming.](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming)
2. [Yao và cộng sự. Zipformer — A Faster and Better Encoder for Automatic Speech Recognition. ICLR, 2024.](https://arxiv.org/abs/2310.11230)
3. [Nguyen và cộng sự. ViMedCSS — A Vietnamese Medical Code-Switching Speech Dataset & Benchmark. LREC, 2026.](https://aclanthology.org/2026.lrec-1.445/)
4. [Do và cộng sự. VietSuperSpeech — Vietnamese Conversational Speech for ASR Fine-Tuning. arXiv, 2026.](https://arxiv.org/abs/2603.01894)
5. [Wortsman và cộng sự. Robust Fine-Tuning of Zero-Shot Models. CVPR, 2022.](https://arxiv.org/abs/2109.01903)
6. [Song và cộng sự. PaperOrchestra — A Multi-Agent Framework for Automated AI Research Paper Writing. arXiv, 2026.](https://arxiv.org/abs/2604.05018)
7. [Conneau và cộng sự. FLEURS. IEEE SLT, 2022.](https://research.google/pubs/fleurs-few-shot-learning-evaluation-of-universal-representations-of-speech/)
8. [AILAB HCMUS. VIVOS.](https://zenodo.org/records/7068130)
9. [Le-Duc. VietMed. LREC-COLING, 2024.](https://aclanthology.org/2024.lrec-main.1509/)
10. [Yang và cộng sự. GigaSpeech 2. arXiv, 2024.](https://arxiv.org/abs/2406.11546)
