# Khi CS-WER giảm nhưng Term recall cũng giảm: Đánh giá fine-tuning VietNote trên GIPBench

## Tóm tắt

CS-WER gộp lỗi thay thế, xóa và chèn vào cùng một chỉ số. Vì vậy, CS-WER có thể giảm ngay cả khi hệ thống nhận đúng ít thuật ngữ hơn. Chúng tôi đánh giá hiện tượng này bằng cách fine-tune VietNote trên 10,00 giờ tiếng nói, so sánh cập nhật toàn bộ tham số với cập nhật các tầng trên, rồi đánh giá trên Dev cùng nguồn, GIPBench và bốn bộ tiếng Việt công khai. Với offline decoding FP32 trên 323 câu Dev dùng để chọn mô hình, Upper FT giảm CS-WER từ 39,09% xuống 25,45% và tăng Term recall từ 80,48% lên 86,45%. Trên 1.260 câu đa miền C1, WER toàn câu giảm 0,80 điểm phần trăm (95% CI [−1,21 đến −0,43]). CS-WER giảm 1,30 điểm theo ước lượng điểm (95% CI [−2,80 đến +0,14]) nhờ giảm 68 lỗi chèn, trong khi lỗi thay và xóa tăng 30, còn Term recall giảm từ 53,82% xuống 52,83% ($\Delta$ −1,00 điểm, 95% CI [−2,05 đến +0,00]). Sự phân kỳ này minh họa **ảo giác chỉ số** khi diễn giải CS-WER như thước đo trực tiếp khả năng khôi phục thuật ngữ. Trên miền y khoa, Upper FT làm tăng CS-WER (S+D) trên C0 và SyER trên VietMed ở Offline FP32. Cả hai phương án fine-tuning giảm SyER trên GigaSpeech2 ở Offline FP32 và Streaming FP32. Trên C1, hai hệ kết hợp Full FT với Whisper large-v3 đạt CS-WER thấp nhất 46,61% với Alignment fusion và Term recall cao nhất 61,52% với LLM correction, so với 54,15% và 53,16% của Full FT đơn lẻ. Kết quả cho thấy cần báo cáo riêng lỗi chèn và Term recall trên tập kiểm tra ngoài nguồn dùng để phát triển mô hình.

**Từ khóa** — ASR, code-switching Việt–Anh, GIPBench, VietNote, CS-WER, Term recall, WiSE-FT.

## 1. Đặt vấn đề và câu hỏi nghiên cứu

Trong nhận dạng tiếng nói Việt–Anh, lỗi ở tên kỹ thuật hoặc thuật ngữ có thể làm đổi thông tin của cả phát ngôn, dù phần tiếng Việt vẫn được chép đúng. Hai yêu cầu thực nghiệm là khôi phục đúng thuật ngữ đã nói và tránh chèn từ tại vị trí chuyển ngôn ngữ. Khi dùng CS-WER gộp, một thay đổi ở lỗi chèn có thể che khuất thay đổi ngược chiều ở lỗi thay và xóa.

VietNote là mô hình ASR Việt–Anh hỗ trợ offline và streaming decoding [1], dựa trên kiến trúc Zipformer [2]. Nghiên cứu đặt ba câu hỏi. Fine-tuning với 10 giờ dữ liệu thay đổi cơ cấu lỗi tiếng Anh như thế nào? Kết quả trên Dev cùng nguồn dự báo được bao nhiêu về khả năng nhận dạng thuật ngữ ở miền khác? Chất lượng nhận dạng tiếng Việt và hiệu quả của hai hệ hybrid thay đổi ra sao trên các bộ đánh giá khác nhau?

Ba đóng góp chính của nghiên cứu gồm:

1. So sánh Full FT và Upper FT dưới cùng quy trình WiSE-FT, trên các tập cố định của GIPBench và các bộ công khai, với khoảng tin cậy ghép cặp theo cấu hình.
2. Phân rã CS-WER thành lỗi thay thế, xóa và chèn, rồi đối chiếu với Term recall trên Dev và C1, kể cả trên 85 thuật ngữ chung và các lát từ vựng đã gặp hoặc chưa gặp trong dữ liệu fine-tuning.
3. Định lượng các đánh đổi khi chuyển miền, gồm suy giảm y khoa, cải thiện trên GigaSpeech2 và lợi ích cùng rủi ro chèn từ khi kết hợp với Whisper large-v3.

## 2. Dữ liệu, phương pháp và thiết lập đánh giá

### 2.1. Tổng kê dữ liệu và kiểm soát giao nhau

Từ 39,67 giờ bản ghi khả dụng sau thu thập và sàng lọc, chúng tôi chọn 4.841 phát ngôn (10,0039 giờ, làm tròn thành 10,00 giờ) cho cả hai phương án. Tỷ trọng theo thời lượng xấp xỉ 40% code-switching nội câu, 20% hội thoại tiếng Việt và 40% tiếng Việt đọc. Trong nhóm lấy mẫu CS, 1.535 phát ngôn có đoạn tiếng Anh và chữ cái ngoài đoạn gắn nhãn, với 2.415 đoạn tiếng Anh và 1.095 thuật ngữ khác nhau. Một phát ngôn ViMedCSS chỉ có các đoạn tiếng Anh gắn nhãn và chữ số, nên nhóm lấy mẫu có 1.536 câu. Các nhóm hội thoại và lời đọc giúp theo dõi việc giữ chất lượng tiếng Việt và xu hướng chèn từ.

**Bảng 1. Tổng kê dữ liệu huấn luyện, phát triển và đánh giá**

| Tập hoặc lát | Số câu | Giờ | Nguồn và phạm vi | Tỷ lệ CS theo câu | Tách theo người nói hoặc video |
|---|---:|---:|---|---|---|
| Fine-tuning, tổng | 4.841 | 10,0039 | Ba nhóm bên dưới | 31,71% (1.535/4.841) | Đối chiếu SHA-256 tệp âm thanh với các tập đã kiểm tra. Mức tách theo từng nguồn nêu bên dưới |
| Huấn luyện, nhóm CS | 1.536 | 4,0005 | VietSuperSpeech [4] 537 câu / 1,9894 giờ, ViMedCSS [3] 988 / 1,9847 giờ, DataHive [8] 11 / 0,0264 giờ | 99,93% (1.535/1.536) | DataHive tách theo cuộc gọi. VietSuperSpeech có nguồn chung với Dev. ViMedCSS có giao video với C0 |
| Huấn luyện, hội thoại tiếng Việt | 1.681 | 2,0011 | VietSpeech [6] 1.001 câu / 1,0834 giờ, viVoice [7] 553 / 0,7226 giờ, DataHive [8] 127 / 0,1952 giờ | 0% theo phân loại huấn luyện | DataHive tách theo cuộc gọi. VietSpeech và viVoice chưa xác minh tách người nói |
| Huấn luyện, tiếng Việt đọc | 1.624 | 4,0023 | FLEURS vi [9] 1.082 câu / 3,3391 giờ, Common Voice vi 27 [10] 542 câu / 0,6632 giờ | 0% theo phân loại huấn luyện | FLEURS dùng split train. Common Voice lấy từ các nhóm other và validated đã lọc. Chưa xác minh tách người nói hoàn toàn |
| Dev CS dùng để chọn mô hình | 323 | 1,1833 | VietSuperSpeech, 550 token Anh tham chiếu, 61 cụm lấy mẫu | 100% | Cùng nguồn dữ liệu với một phần huấn luyện. Chưa xác minh tách toàn bộ người nói và kênh |
| Dev tiếng Việt | 1.691 | 9,0599 | ViMD validation [11], tiếp tục lọc bằng quy trình GIPBench, 1.219 cụm | 0% theo bộ chấm | Có mã cụm người nói và kiểm tra giao với các tập khóa |
| Dev tiếng Việt dùng để sàng lọc insertion | 300 | 1,3427 | Tập con phân tầng từ 1.691 câu ViMD. Mỗi dải thời lượng có 100 câu, dùng seed 0 | 0% theo bộ chấm | Nằm trong Dev tiếng Việt. Dải thời lượng dưới 10 giây, từ 10 đến 20 giây và trên 20 giây |
| DataHive, nhánh phát triển riêng | 654 đoạn thô | 1,0494 | Ba cuộc gọi giữ riêng. Hai lát chẩn đoán gồm 33 câu hội thoại tiếng Việt / 0,0887 giờ và 9 ứng viên CS / 0,0208 giờ | Chưa có nhãn CS cho toàn bộ 654 đoạn | Tách khỏi train theo cuộc gọi |
| Tập ứng viên chẩn đoán tách nguồn | 202 | 0,4551 | 72 câu ViMedCSS, 121 câu code_switch_OM [18] và 9 ứng viên DataHive | 100% theo nhãn ứng viên | Tách nguồn theo hồ sơ dựng tập, 130 câu còn chờ xác minh thủ công |
| Lát chẩn đoán CS đã duyệt | 72 | 0,1453 | ViMedCSS validation, thuộc tập 202 câu, 150 token Anh tham chiếu, 67 cụm lấy mẫu | 100% | Tách nguồn theo quy trình chẩn đoán |
| G0, tiếng Việt tổng hợp | 4.400 | 4,4686 | VIVOS [12] 760 câu, Common Voice vi 27 test [10] 1.593 câu, bốn nguồn G-Group [17] 2.047 câu | 28,64% thuộc C1. G0 thiếu nhãn CS trên toàn bộ tập | VIVOS tách train/test theo người nói. Chưa xác minh tách người nói cho Common Voice. G-Group thiếu ID người nói |
| G0, lát lọc “thuần Việt” | 3.036 | 3,0435 | Tham chiếu G0 sau chuẩn hóa và bộ lọc chính tả ở Mục 2.4 | 0% theo bộ lọc G0. Có 20 câu đồng thời thuộc C1 | Dùng lại metadata của G0 |
| C1, code-switching đa miền | 1.260 | 1,3116 | G-Group, công nghệ 465 câu, giáo dục 346, tài chính 294, hành chính công 155 | 100% theo nhãn C1 | Toàn bộ âm thanh nằm trong G0. Thiếu ID người nói đáng tin cậy |
| C0, y khoa | 658 | 1,2950 | ViMedCSS hard, 404 video. Đánh giá theo nhãn GIPBench | 79,64% (524/658) có nhãn tiếng Anh | 388 câu có video xuất hiện trong ViMedCSS train |
| C0, lát tách video | 270 | 0,5167 | 156 video của C0, theo cờ phân tách với ViMedCSS train | 72,22% (195/270) có nhãn tiếng Anh | Tách theo ID video, còn khả năng trùng kênh, người nói hoặc đoạn âm thanh |
| FLEURS vi test | 857 | 3,0038 | Bộ đọc [9], gồm cả phép chấm văn bản hoàn chỉnh | Chưa phân nhãn CS | Có split test. Chưa xác minh tách người nói hoàn toàn |
| VIVOS test | 760 | 0,7460 | Bộ đọc [12], cùng 760 câu trong G0 | 0% theo bộ lọc G0 | Split test có 19 người nói, tách khỏi VIVOS train |
| FLEURS + VIVOS | 1.617 | 3,7498 | Gộp hai tập ngay trên để đối chiếu với VietNote [1] | Chưa phân nhãn CS cho toàn bộ | Giữ đơn vị lấy mẫu của từng bộ |
| VietMed test | 3.437 | 6,0222 | Tiếng Việt y khoa [13] | Chưa phân nhãn CS | Split test công khai. Bootstrap theo người nói |
| GigaSpeech2 vi test | 4.422 | 11,0237 | Tiếng Việt đa chủ đề [14] | Chưa phân nhãn CS. Phân tích riêng 2.857 token giống tiếng Anh | Split test công khai. Bootstrap theo câu do thiếu cụm người nói sử dụng được |
| Bốn bộ công khai, tổng | 9.476 | 20,7957 | FLEURS vi, VIVOS, VietMed và GigaSpeech2 vi | Chưa phân nhãn CS cho toàn bộ | Theo từng bộ như trên |
| Dev code-switching của tác giả VietNote | 1.600 | 4,6 | Bốn nhóm, mỗi nhóm 400 câu. Xem Phụ lục B [1] | Bộ CS do tác giả xác định | Tác giả ghi nhận cùng nguồn với một phần dữ liệu huấn luyện VietNote |
| Các lát đối chiếu API của tác giả VietNote | 400 + 400 | — | 400 câu từ Dev CS và 400 câu FLEURS + VIVOS [1] | Theo tập gốc | Dùng lại các tập gốc |

Tỷ lệ CS trong bảng là tỷ lệ theo câu có nhãn hoặc theo phân loại của manifest. G0 được giữ nguyên đủ 4.400 câu khi tính WER. Sau khi ghép G0 với C1 bằng SHA-256 và mã nguồn, 1.240 câu C1 bị loại khỏi lát “thuần Việt” theo bộ lọc G0, còn **20 câu C1** vẫn lọt vào lát đó vì tham chiếu G0 thiếu nhãn đoạn tiếng Anh và không kích hoạt bộ lọc chính tả. Ngoài C1 có **3.016 câu** trong lát “thuần Việt” và **124 câu** bị loại khỏi lát này vì có ít nhất một token kích hoạt bộ lọc. Trong 124 câu đó, 23 câu thuộc Common Voice vi 27, 101 câu thuộc G-Group (4 công nghệ, 12 giáo dục, 43 tài chính, 42 hành chính công). Vì vậy, hiệu 4.400 − 1.260 − 3.036 = 104 là chênh lệch ròng **124 − 20**. C1 được chú thích theo cách đọc. Nhóm chú thích đối chiếu 445 thuật ngữ và xử lý riêng chín trường hợp dễ nhầm giữa “ai” và “AI”. C0 dùng nhãn phái sinh của GIPBench, có quy ước gắn nhãn theo cách đọc tương tự [17].

DataHive [8] được tách trước khi phân đoạn thành năm cuộc gọi huấn luyện và ba cuộc gọi phát triển. Bản chép của Qwen3-ASR-0.6B [15] và Whisper large-v3 [16] được đối chiếu sau chuẩn hóa. Phần huấn luyện giữ 11 đoạn CS có đoạn tiếng Anh khớp hoàn toàn và 127 đoạn hội thoại tiếng Việt đạt tiêu chí lọc. Hàng đợi rà soát có **313 đoạn (0,5294 giờ)**, gồm 11 đoạn đồng thuận đã đưa vào huấn luyện và giữ trong hàng đợi để kiểm tra mẫu. **302 đoạn còn lại (0,5030 giờ)** nằm ngoài tập huấn luyện. Trong số này, 185 đoạn có nhãn tiếng Anh không chắc chắn hoặc bất đồng và 117 đoạn tiếng Việt bất đồng sát ngưỡng. Whisper phát hiện đoạn tiếng Anh trong 137 trên 185 đoạn của nhóm thứ nhất (0,2250 giờ). Bảng rà soát còn trống quyết định và nhãn hiệu chỉnh cho cả 313 đoạn. Ba cuộc gọi phát triển tạo các lát chẩn đoán ở Bảng 1. Cả 323 câu Dev báo cáo ở Bảng 3 và 3 đến từ VietSuperSpeech. Với ViMedCSS, hai hệ gán nhãn tự động thường bỏ sót thuật ngữ trong mẫu kiểm tra, nên phần huấn luyện dùng bản chép y khoa của nguồn. Với viVoice, chúng tôi loại 558 đoạn từ các kênh sách nói để giữ trọng tâm hội thoại.

### 2.2. Cấu hình fine-tuning và lựa chọn checkpoint

Base là VietNote gốc dùng chung bộ từ vựng BPE Việt–Anh và kiến trúc Zipformer transducer cho cả hai phương án [1], [2]. Full FT cập nhật toàn bộ tham số. Upper FT cố định tầng biểu diễn đầu vào và ba cụm encoder đầu để khảo sát khả năng thích nghi khi giữ cố định biểu diễn âm học tầng thấp.

**Bảng 2. Cấu hình huấn luyện và trọng số đem đánh giá**

| Thành phần | Full FT (VE02) | Upper FT (VE03-A) |
|---|---|---|
| Tham số cập nhật | 77,69 triệu | 59,29 triệu, gồm cụm encoder 3–5, decoder và joiner |
| Tham số đóng băng | 0 | 18,39 triệu, gồm embedding và cụm encoder 0–2 |
| Dữ liệu và số bước | 4.841 câu, 3 epoch, 2.698 bước optimizer | Như Full FT |
| Optimizer và lịch learning rate | ScaledAdam [2], Eden, base LR 0,0005, tham số lịch theo batch 100.000 và theo epoch 100 | Như Full FT |
| Loss | Pruned RNN-T, trọng số 0,5 cho simple loss và 1,0 cho pruned loss, CTC tắt, `warm_step=0` | Như Full FT |
| Batch | Batch động tối đa 48 giây âm thanh, 8 bucket theo thời lượng | Như Full FT |
| Recipe, độ chính xác và phần cứng | Icefall, FP16, một NVIDIA GeForce RTX 3050 Laptop GPU (4 GiB), WSL2 | Như Full FT |
| Seed huấn luyện | 0 | 0 |
| Trọng số đánh giá | Trọng số trung bình tích lũy tới cuối epoch 1, nội suy với Base | Như Full FT |

Hai số 59,29 và 18,39 triệu được làm tròn riêng, nên cộng thành 77,68 triệu. Làm tròn tổng số tham số từ giá trị gốc cho 77,69 triệu.

Theo WiSE-FT [5], với $\bar{\theta}_{\text{epoch1}}$ là trọng số trung bình tích lũy tới cuối epoch đầu và $\theta_{\text{base}}$ là trọng số gốc, hai phương án dùng

$$
\theta_{\text{WiSE}} = 0{,}65\,\bar{\theta}_{\text{epoch1}} + 0{,}35\,\theta_{\text{base}} .
$$

Ba epoch tạo các ứng viên theo tiến trình huấn luyện. Checkpoint epoch 1 được chọn qua sàng lọc trên Dev. Với Full FT, các bản trung bình epoch 2 và 3 cho CS-WER cao hơn bản trung bình epoch 1 trong lượt sàng lọc greedy. Ở lượt ONNX beam, nội suy epoch 1 với hệ số 0,65 đưa tỷ lệ chèn về 0,67 token trên 100 câu tiếng Việt, so với 2,00 trước nội suy, đồng thời giữ CS-WER 29,09%. Với Upper FT, bản trung bình epoch 2 và 3 chèn 2,67 token trên 100 câu trong lượt greedy. Ở lượt Offline FP32 dùng ONNX beam, ngưỡng vòng hai là CS-WER ≤ 27,59% và tỷ lệ chèn ≤ 1,33 trên 100 câu tiếng Việt. Upper FT với hệ số 0,65 đạt 25,45% và 1,33, trong khi hệ số 0,80 đạt 24,36% và 1,67. Ứng viên tăng trọng số thuật ngữ hiếm đạt CS-WER 21,64% nhưng chèn 2,33 token trên 100 câu. Xem Phụ lục A và C để đối chiếu các lượt sàng lọc.

Các ngưỡng và lựa chọn hệ số được áp dụng trong giai đoạn phát triển. Điểm và CI trên Dev mô tả hiệu quả sau chọn mô hình trên chính các mẫu đã tham gia sàng lọc. So sánh Full FT và Upper FT đo hai quy trình hoàn chỉnh sau WiSE-FT. Để ước lượng tác động riêng của nội suy trên miền mới cần chấm thêm các checkpoint chưa nội suy theo cùng giao thức.

### 2.3. Giải mã, hệ hybrid và ước lượng bất định

VietNote được đánh giá với Sherpa-ONNX ở bốn cấu hình trên Dev, kết hợp offline hoặc streaming decoding với số thực 32 bit (FP32) hoặc lượng tử hóa số nguyên 8 bit (INT8). Streaming decoding cấp âm thanh từng đoạn 100 ms. Đây là bước cấp dữ liệu cho bộ giải mã. G0, C1 và C0 dùng Offline FP32, modified beam search độ rộng 4 trên CPU cho ba phiên bản VietNote. Bốn bộ công khai dùng cả Offline FP32 và Streaming FP32 để so sánh SyER. Các hệ tham chiếu dùng thiết lập giải mã riêng ghi ở Bảng 6.

Hai hệ hybrid dùng cùng hai bản chép độc lập từ Full FT và Whisper large-v3 [16]. Full FT cung cấp bản chép tiếng Việt làm điểm xuất phát, còn Whisper bổ sung ứng viên token tiếng Anh. Giữ cố định cặp đầu vào cho phép so sánh hai cách hợp nhất trong cùng điều kiện. **Alignment fusion** căn chỉnh hai chuỗi, chọn các vùng bất đồng có token giống tiếng Anh mới trong đầu ra Whisper và chỉ ghép khi qua các điều kiện độ dài và tương đồng ký tự hoặc khung phụ âm. **LLM correction** dùng GPT-4o-mini [19] khi hai bản chép bất đồng về tập token giống tiếng Anh. Hệ thống dùng lại bản Full FT nếu đầu ra hiệu đính vi phạm điều kiện về độ dài, ký tự hoặc nội dung lặp. Bản tham chiếu chỉ dùng khi chấm điểm.

Chênh lệch $\Delta$ là điểm của mô hình so sánh trừ điểm Base và tính theo điểm phần trăm trên giá trị chưa làm tròn, trừ những đối chứng ghi rõ hệ tham chiếu khác. CI 95% lấy bằng paired percentile bootstrap với 1.000 mẫu lặp và seed 0. Mỗi lượt lấy mẫu lại cùng đơn vị cho cả hai mô hình và tính lại tỷ lệ từ tổng số đếm. Đơn vị là cụm phù hợp với metadata, gồm mã người nói, video hoặc nguồn ghi, mã câu đọc FLEURS, hoặc ID câu khi thiếu mã cụm. Lát FLEURS + VIVOS ở Bảng 8 lấy mẫu lại riêng trong từng bộ rồi cộng số lỗi và số âm tiết, giữ đơn vị `sentence_id` của FLEURS và người nói của VIVOS.

### 2.4. Định nghĩa hình thức các chỉ số

Với mỗi câu $u$, $N_u$ là số token tham chiếu sau chuẩn hóa và tách theo khoảng trắng. $S_u,D_u,I_u$ là số lỗi thay thế, xóa và chèn từ căn chỉnh Levenshtein. Dùng tổng gộp theo câu cho từng chỉ số. Theo chuẩn GIPBench, token tiếng Việt tách theo khoảng trắng thường là âm tiết. SyER dùng một lượt căn chỉnh riêng trên token âm tiết sau chuẩn hóa VietNote 1.3 (chữ thường, chuẩn hóa vị trí dấu thanh, đọc số thành lời và bỏ dấu câu) [1], [17].

$$
\mathrm{WER}=100\,\frac{\sum_u(S_u+D_u+I_u)}{\sum_u N_u},
\qquad
\mathrm{SyER}=100\,\frac{\sum_u(S^{\mathrm{sy}}_u+D^{\mathrm{sy}}_u+I^{\mathrm{sy}}_u)}{\sum_u N^{\mathrm{sy}}_u}.
$$

Với $N_u^{\mathrm{EN}}$ token tham chiếu trong các đoạn gắn nhãn tiếng Anh, $S^{\mathrm{EN}}_u$ và $D^{\mathrm{EN}}_u$ đếm lỗi thay thế và xóa trên các token ấy. Mỗi lỗi chèn được quy về đoạn tiếng Anh nếu token tham chiếu bên trái thuộc đoạn tiếng Anh. Nếu điều kiện này không thỏa, bộ chấm xét token tham chiếu bên phải. $I^{\mathrm{EN}}_u$ là tổng lỗi chèn quy về tiếng Anh theo quy tắc này. $B_u$ chỉ đếm chèn có đủ hai token tham chiếu kề bên và hai token khác nhãn ngôn ngữ (Việt–Anh hoặc Anh–Việt). Vì vậy, $I^{\mathrm{EN}}_u$ còn có thể tính chèn giữa hai token tiếng Anh hoặc chèn ở đầu hoặc cuối câu liền kề token tiếng Anh.

$$
\mathrm{CS\text{-}WER}=100\,\frac{\sum_u(S^{\mathrm{EN}}_u+D^{\mathrm{EN}}_u+I^{\mathrm{EN}}_u)}{\sum_u N^{\mathrm{EN}}_u},
\qquad
\mathrm{CS\text{-}WER(S+D)}=100\,\frac{\sum_u(S^{\mathrm{EN}}_u+D^{\mathrm{EN}}_u)}{\sum_u N^{\mathrm{EN}}_u}.
$$

$$
\mathrm{Boundary\ insertion\ rate}=100\,\frac{\sum_u B_u}{\sum_u N^{\mathrm{EN}}_u}.
$$

Với thuật ngữ $t$ gồm một hoặc nhiều token, $c_r(u,t)$ đếm số đoạn gắn nhãn đúng cụm $t$ trong tham chiếu. $c_h(u,t)$ đếm số lần chuỗi token của cả cụm $t$ xuất hiện liên tiếp, không chồng lấn, trong bản chép đã chuẩn hóa của cùng câu. Điểm mỗi thuật ngữ trong một câu bị chặn bởi số lượt trong tham chiếu.

$$
\mathrm{Term\ recall}=100\,\frac{\sum_{u,t}\min\!\bigl(c_r(u,t),c_h(u,t)\bigr)}{\sum_{u,t}c_r(u,t)}.
$$

Bộ chấm gọi một token là **giống tiếng Anh** nếu toàn bộ token khớp `[a-z]{2,}` và không khớp mẫu âm tiết tiếng Việt không dấu gồm phụ âm đầu tùy chọn, vần và âm cuối tùy chọn do bộ chấm quy định. Chẳng hạn, `team` và `code` kích hoạt bộ lọc, còn `ban` lọt qua mẫu âm tiết tiếng Việt. Tập $\mathcal V$ gồm các câu có tham chiếu không rỗng, không có đoạn gắn nhãn tiếng Anh và không có token tham chiếu kích hoạt bộ lọc. Với $H_u$ là chuỗi token bản chép và $R_u$ là tập token tham chiếu của câu, số token giống tiếng Anh phát sinh trên 100 câu trong lát này là

$$
100 \cdot \frac{\sum_{u \in \mathcal{V}} \sum_{h \in H_u} \mathbb{I}\!\left[\mathrm{en\_like}(h) \wedge h \notin R_u\right]}{|\mathcal{V}|}.
$$

Hàm chỉ báo nhận giá trị 1 khi token bản chép giống tiếng Anh và vắng mặt trong tham chiếu. Phép đếm xét từng lượt token trong bản chép. Độ chính xác token giống tiếng Anh trên GigaSpeech2 tính tỷ lệ token **tham chiếu** kích hoạt bộ lọc được căn chỉnh đúng. Cả hai phép đo dùng đặc trưng chính tả. Term recall trên C1 dựa trên đoạn tiếng Anh có nhãn, gồm cả cụm nhiều token.

### 2.5. Kiểm chứng độ tin cậy phép đo và tái lập

Chúng tôi tính lại edit distance bằng một triển khai độc lập trên các bản chép đã lưu của ba mô hình, bốn bộ công khai (9.476 câu) và hai chế độ FP32. Sau chuẩn hóa VietNote 1.3, số lỗi và mẫu số khớp ở cả 24 tổ hợp. Trên các lượt Streaming FP32, hồ sơ đối chiếu bao gồm ID câu, SHA-256 của bản chép và tệp trọng số. Ba encoder có checksum khác nhau.

Ở Streaming FP32, chạy lại Base cho SyER 10,65% trên GigaSpeech2 và 6,88% trên FLEURS + VIVOS, trùng số upstream sau làm tròn. Trên VietMed, SyER đo lại là 13,56% so với 13,44% công bố ở Offline FP32 (lệch **0,12 điểm**) và 13,96% so với 13,87% ở Streaming FP32 (lệch **0,09 điểm**). Mọi chênh lệch fine-tuning trong nghiên cứu dùng Base chạy cùng điều kiện. Việc tính lại edit distance xác minh phép chấm trên đầu ra đã lưu. Các kết quả tái lập và phạm vi của tập Dev upstream được ghi ở Phụ lục B–C.

## 3. Kết quả nhận dạng code-switching

### 3.1. Dev cùng nguồn

Trên 323 câu Dev và 550 token tiếng Anh tham chiếu, cả Full FT và Upper FT giảm CS-WER trong cả bốn cấu hình. Upper FT giảm nhiều nhất ở Offline FP32 (−13,64 điểm), tiếp theo là Offline INT8 (−12,91), Streaming INT8 (−10,91) và Streaming FP32 (−10,00).

**Bảng 3. CS-WER (%) trên Dev theo chế độ giải mã**

| Cấu hình | Base | Full FT | Upper FT | $\Delta$ Upper FT (so với Base) [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Offline FP32 | 39,09 | 29,09 | 25,45 | −13,64 [−18,41 đến −9,38] |
| Offline INT8 | 39,45 | 26,73 | 26,55 | −12,91 [−17,25 đến −8,82] |
| Streaming FP32 | 41,09 | 32,00 | 31,09 | −10,00 [−15,09 đến −5,30] |
| Streaming INT8 | 38,55 | 28,91 | 27,64 | −10,91 [−15,87 đến −6,62] |

Đối chiếu cùng 323 câu Dev và 61 cụm cho thấy chênh lệch CS-WER của Streaming INT8 so với Streaming FP32 là −2,55 điểm với Base (95% CI [−5,81 đến +0,68]), −3,09 với Full FT ([−6,69 đến 0,00]) và −3,45 với Upper FT ([−6,46 đến −0,60]). Ở cả ba mô hình, tổng lỗi chèn quy về tiếng Anh giảm (108 → 92, 80 → 57, 75 → 51), còn lỗi thay hoặc xóa tăng (118 → 120, 96 → 102, 96 → 101). Chênh lệch CS-WER trên Dev vì vậy đến từ giảm lỗi chèn. Trên lát chẩn đoán 72 câu, chiều chênh lệch đảo ở Base (75,33% → 83,33%) và Upper FT (75,33% → 82,00%).

Hai bản fine-tuning dùng lượng tử hóa động QInt8 theo kênh cho các phép nhân ma trận. Cấu hình giải mã ghép cặp dùng cùng beam 4, bước cấp âm thanh 100 ms và đệm cuối 660 ms. Phép kiểm tra V01 trên 113 câu xác nhận bản Streaming INT8 tái xuất của Base khớp 113/113 bản chép với bản Streaming INT8 do tác giả phát hành. Kết quả V01 kiểm tra đồng nhất giữa hai bản INT8 trên mẫu riêng. Đánh giá trên 323 câu Dev so sánh hai cấu hình hoàn chỉnh. Đóng góp riêng của encoder, decoder và joiner vào mức giảm lỗi chèn chưa được xác định. G0, C1 và C0 hiện có kết quả VietNote ở Offline FP32. Quy trình tái xuất được mô tả trong [Hồ sơ kiểm tra V01](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/docs/VIETNOTE_RESEARCH.md).

**Bảng 4. Phân rã chỉ số trên Dev, Offline FP32**

| Chỉ số | Base | Upper FT | $\Delta$ Upper FT (điểm) | 95% CI của $\Delta$ |
|---|---:|---:|---:|---|
| Term recall (%) | 80,48 (404/502) | 86,45 (434/502) | +5,98 | [+3,71 đến +8,02] |
| CS-WER (S+D) (%) | 19,09 (105/550) | 13,64 (75/550) | −5,45 | [−7,60 đến −3,15] |
| Boundary insertion rate (%) | 19,45 (107/550) | 11,45 (63/550) | −8,00 | [−11,11 đến −4,79] |
| Total CS insertion trên 100 token Anh | 20,00 (110/550) | 11,82 (65/550) | −8,18 | [−11,41 đến −4,94] |
| CS-WER (%) | 39,09 (215/550) | 25,45 (140/550) | −13,64 | [−18,41 đến −9,38] |

Ba lỗi chèn chênh lệch ở Base và hai ở Upper FT đều xảy ra ở đầu câu ngay trước token tham chiếu tiếng Anh. Chúng được quy về đoạn tiếng Anh khi tính CS-WER. Thiếu token tham chiếu bên trái, chúng nằm ngoài Boundary insertion. Dùng số đếm trước khi làm tròn, tổng lỗi là $97+8+110=215$ với Base và $66+9+65=140$ với Upper FT. CI của Total CS insertion được tính lại từ số lỗi theo câu với cùng 61 cụm Dev.

Trên toàn bộ 1.691 câu Dev tiếng Việt, WER Offline FP32 đổi từ 9,20% xuống 9,16% (95% CI [−0,11 đến +0,02] điểm). Trên 72 câu chẩn đoán tách nguồn đã duyệt, CS-WER Offline FP32 là 74,67% cho cả Base và Upper FT (95% CI của $\Delta$ [−7,41 đến +6,90]). Hai kết quả này cần được đọc theo vai trò và nguồn dữ liệu nêu ở Bảng 1.

### 3.2. Các tập GIPBench khóa trước đánh giá

Trên C1, Upper FT giảm WER toàn câu từ 25,87% xuống 25,06%. CS-WER giảm 1,30 điểm theo ước lượng điểm, với 95% CI bao gồm 0. Số lỗi chèn giảm 68, trong khi tổng lỗi thay và xóa tăng từ 1.184 lên 1.214, tức thêm 30 lỗi. Số lượt thuật ngữ đúng giảm 21. Hiệu quả trên Dev vì vậy dự báo kém chiều thay đổi của Term recall ở C1 trong thí nghiệm này.

**Bảng 5. Kết quả VietNote trên G0, C1 và C0, Offline FP32**

| Tập (số câu) | Chỉ số (%) | Base | Full FT | Upper FT | $\Delta$ Full FT (so với Base) [95% CI] | $\Delta$ Upper FT (so với Base) [95% CI] |
|---|---|---:|---:|---:|---|---|
| G0 (4.400) | WER | 17,94 | 17,60 | 17,68 | −0,34 [−0,54 đến −0,15] | −0,26 [−0,46 đến −0,06] |
| C1 (1.260) | WER | 25,87 | 25,10 | 25,06 | −0,77 [−1,16 đến −0,37] | −0,80 [−1,21 đến −0,43] |
| C1 (1.260) | CS-WER | 54,59 | 54,15 | 53,29 | −0,45 [−2,04 đến +1,03] | −1,30 [−2,80 đến +0,14] |
| C1 (1.260) | CS-WER (S+D) | 40,58 | 41,71 | 41,60 | +1,13 [+0,03 đến +2,09] | +1,03 [+0,00 đến +1,99] |
| C1 (1.260) | Term recall | 53,82 | 53,16 | 52,83 | −0,67 [−1,65 đến +0,33] | −1,00 [−2,05 đến +0,00] |
| C0 (658) | WER | 18,65 | 18,74 | 18,62 | +0,09 [−0,19 đến +0,39] | −0,03 [−0,30 đến +0,24] |
| C0 (658) | CS-WER | 80,57 | 81,18 | 81,48 | +0,61 [−1,65 đến +2,48] | +0,92 [−1,39 đến +2,90] |
| C0 (658) | CS-WER (S+D) | 66,56 | 68,09 | 68,48 | +1,53 [+0,34 đến +2,73] | +1,91 [+0,67 đến +3,33] |
| C0, tách video (270) | CS-WER | 82,35 | 80,00 | 80,94 | −2,35 [−6,96 đến +1,43] | −1,41 [−6,28 đến +2,81] |
| C0, tách video (270) | CS-WER (S+D) | 68,00 | 68,94 | 69,41 | +0,94 [−0,86 đến +2,83] | +1,41 [−0,58 đến +3,66] |

Trên G0, Full FT và Upper FT giảm WER từ 17,94% xuống lần lượt 17,60% và 17,68%. Trong lát 3.036 câu theo bộ lọc “thuần Việt”, Base và Upper FT đều phát sinh 3,19 token giống tiếng Anh trên 100 câu. Trên C0, CI của CS-WER bao gồm 0 cả ở tập đầy đủ lẫn lát tách video. Với CS-WER (S+D), CI trên C0 đầy đủ nằm trên 0 cho cả Full FT và Upper FT, còn các CI của lát tách video bao gồm 0.

![Chênh lệch các chỉ số code-switching trên Dev và C1](raw_materials/figures/hieu_qua_chuyen_ma.png)

*Hình 1. Chênh lệch giữa Upper FT và Base ở Offline FP32. Các điểm biểu diễn chênh lệch theo điểm phần trăm, đoạn ngang là CI 95% ghép cặp. Dev có 323 câu và C1 có 1.260 câu.*

![Cột chồng lỗi thay, xóa và chèn trên Dev và C1](raw_materials/figures/vietnote_cs_error_breakdown.png)

*Hình 2. Phân rã lỗi tiếng Anh thành thay thế, xóa và chèn ở Offline FP32. Trên Dev (550 token tiếng Anh), số lỗi của Base là 97, 8 và 110, tổng 215. Upper FT có 66, 9 và 65 lỗi, tổng 140. Trên C1 (2.918 token tiếng Anh), Base có 1.029, 155 và 409 lỗi, tổng 1.593. Upper FT có 1.026, 188 và 341 lỗi, tổng 1.555. Hai ô dùng thang số lỗi riêng.*

### 3.3. Các hệ tham chiếu và kết quả hybrid

Trong nhóm hệ nhận dạng đơn, GipFormer 1.5 [20] đạt WER thấp nhất trên G0 (15,21%). Trên C1, WER của GipFormer 1.5 là 24,66%, so với 25,06% của VietNote Upper FT, trong khi CS-WER lần lượt là 70,25% và 53,29%. Whisper large-v3 [16] đạt WER 35,51% và CS-WER 53,91% trên C1. Thứ hạng vì vậy phụ thuộc vào phần bản chép được ưu tiên. VieGem-ASR [21] và Qwen3-ASR-0.6B [15] cung cấp hai đối chứng ngoại bộ bổ sung.

**Bảng 6. So sánh các hệ trên G0, C1 và C0 (%), cấu hình Offline FP32 cho VietNote**

| Hệ thống | G0 WER | C1 WER | C1 CS-WER | C0 WER | C0 CS-WER |
| --- | --- | --- | --- | --- | --- |
| GipFormer 1.5 | 15,21 | 24,66 | 70,25 | 21,92 | 107,12 |
| VieGem-ASR | 22,27 | 34,38 | 82,39 | 21,05 | 84,54 |
| Whisper large-v3 | 27,55 | 35,51 | 53,91 | 26,25 | 88,52 |
| Qwen3-ASR-0.6B | 28,49 | 37,00 | 74,71 | — | — |
| VietNote Base | 17,94 | 25,87 | 54,59 | 18,65 | 80,57 |
| VietNote Full FT | 17,60 | 25,10 | 54,15 | 18,74 | 81,18 |
| VietNote Upper FT | 17,68 | 25,06 | 53,29 | 18,62 | 81,48 |
| Alignment fusion | 17,46 | 24,13 | 46,61 | 18,28 | 71,08 |
| LLM correction | — | 23,87 | 46,78 | — | — |

Các hệ đối chiếu dùng cấu hình offline đã ghi trong hồ sơ [17]. GipFormer dùng beam 4, VieGem-ASR dùng greedy BF16, Whisper large-v3 dùng INT8, beam 5 và chỉ định tiếng Việt, còn Qwen3-ASR-0.6B dùng BF16 và tự nhận ngôn ngữ. CS-WER có thể vượt 100% khi có nhiều lỗi chèn. Đợt chạy tham chiếu ghi nhận hai lượt chấm Qwen3-ASR-0.6B hoàn tất trên G0 và C1. C0 nằm ngoài phạm vi các lượt Qwen của đợt này, nên hai ô C0 để trống. Các dấu gạch khác biểu thị kết quả chưa có trong bảng đối chiếu.

**Bảng 7. Đối chiếu Term recall giữa các hệ trên C1 (%)**

| Hệ trên C1 | WER | CS-WER | Term recall |
| --- | --- | --- | --- |
| GipFormer 1.5 | 24,66 | 70,25 | 39,57 |
| VieGem-ASR | 34,38 | 82,39 | 23,52 |
| Whisper large-v3 | 35,51 | 53,91 | 53,59 |
| Qwen3-ASR-0.6B | 37,00 | 74,71 | 41,05 |
| VietNote Base | 25,87 | 54,59 | 53,82 |
| VietNote Full FT | 25,10 | 54,15 | 53,16 |
| VietNote Upper FT | 25,06 | 53,29 | 52,83 |
| Alignment fusion | 24,13 | 46,61 | 58,76 |
| LLM correction | 23,87 | 46,78 | 61,52 |

Trên C1, Alignment fusion đạt CS-WER 46,61% ($\Delta$ −7,54 điểm so với Full FT, 95% CI [−9,64 đến −5,58]). LLM correction đạt 46,78% ($\Delta$ −7,37 điểm, 95% CI [−9,40 đến −5,17]) và Term recall 61,52%, cao hơn Full FT 8,36 điểm. CS-WER giữa hai hybrid chênh 0,17 điểm theo ước lượng điểm. CI ghép cặp nêu trên dùng Full FT làm mốc. Chênh lệch trực tiếp giữa hai hybrid chưa có CI ghép cặp. Xem [hồ sơ kiểm chứng hybrid](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/reports/VIETNOTE_HYBRID_FUSION_VERIFICATION.md).

Trên Dev, Whisper đơn lẻ có CS-WER 13,27%, thấp hơn Alignment fusion (18,36%), LLM correction (17,27%) và ba phiên bản VietNote (39,09%, 29,09% và 25,45% ở Offline FP32). Theo WER toàn câu, Whisper đạt 7,54%, còn Base, Full FT và Upper FT lần lượt đạt 6,55%, 5,20% và 5,13%. Hai hybrid đạt 4,92% và 4,98%. Trên C1, cả hai cách hợp nhất có CS-WER thấp hơn Whisper đơn lẻ (53,91%). Trên Dev, hai cách hợp nhất chỉ sửa các vùng đủ điều kiện, vì vậy bản chép giữ nhiều từ tiếng Việt đúng từ Full FT nhưng có thể bỏ qua những token tiếng Anh mà Whisper nhận đúng. Lợi thế của Whisper về CS-WER trên Dev không lặp lại trên C1.

Trên 270 câu C0 tách video, Alignment fusion đạt CS-WER 67,53% so với 82,35% của Base ($\Delta$ −14,82 điểm, 95% CI [−25,89 đến −5,77]). Trên lát 3.036 câu G0, tỷ lệ token giống tiếng Anh phát sinh tăng từ 3,19 lên 4,51 trên 100 câu. Trên 72 câu chẩn đoán y khoa, CS-WER của Full FT, Whisper, Alignment fusion và LLM correction lần lượt là 77,33%, 72,00%, 64,00% và 82,00%. Trong hai hệ hybrid, chỉ Alignment fusion có kết quả trên toàn G0, toàn C0 và lát 3.036 câu theo bộ lọc G0. LLM correction được đánh giá trên C1 và các lát Dev, trong đó lát tiếng Việt có 300 câu.

## 4. Khả năng khái quát trên các bộ tiếng Việt công khai

### 4.1. SyER theo giao thức VietNote

Phép so sánh dùng 9.476 bản ghi cố định. Theo model card [1], VietNote gốc đã dùng phần train của FLEURS [9] và VIVOS [12], còn VietMed [13] và GigaSpeech2 [14] nằm ngoài dữ liệu huấn luyện của mô hình gốc. Với FLEURS + VIVOS, chúng tôi cộng số lỗi và số âm tiết của cả hai bộ trước khi tính SyER.

**Bảng 8. SyER (%) trên các bộ công khai, Offline FP32, chuẩn hóa VietNote 1.3**

| Bộ đánh giá | Số câu | Base | Full FT | Upper FT | $\Delta$ Full FT (so với Base) [95% CI] | $\Delta$ Upper FT (so với Base) [95% CI] |
|---|---:|---:|---:|---:|---|---|
| FLEURS vi | 857 | 5,71 | 5,76 | 5,76 | +0,05 [−0,10 đến +0,19] | +0,05 [−0,08 đến +0,17] |
| VIVOS | 760 | 5,57 | 5,65 | 5,65 | +0,08 [−0,15 đến +0,29] | +0,08 [−0,13 đến +0,26] |
| FLEURS + VIVOS | 1.617 | 5,68 | 5,73 | 5,73 | +0,06 [−0,07 đến +0,17] | +0,06 [−0,05 đến +0,16] |
| VietMed | 3.437 | 13,56 | 13,77 | 13,91 | +0,21 [+0,00 đến +0,37] | +0,35 [+0,01 đến +0,59] |
| GigaSpeech2 vi | 4.422 | 9,67 | 9,03 | 9,10 | −0,64 [−0,74 đến −0,54] | −0,57 [−0,66 đến −0,47] |

Với FLEURS + VIVOS, Base có 1.947 lỗi và mỗi biến thể fine-tuning có 1.966 lỗi trên 34.283 âm tiết. Hiệu chưa làm tròn là 0,05542 điểm, hiển thị thành +0,06. Trừ hai giá trị đã hiển thị, 5,73 − 5,68, cho +0,05. Hai CI ở dòng gộp được tính lại từ bản chép lưu bằng bootstrap ghép cặp phân tầng theo bộ (Mục 2.3). Cùng số lỗi gộp vẫn có thể cho CI khác nhau do lỗi phân bố khác nhau theo cụm.

**Bảng 9. SyER (%) trên các bộ công khai, Streaming FP32, chuẩn hóa VietNote 1.3**

| Bộ đánh giá | Base | Full FT | Upper FT | $\Delta$ Full FT (so với Base) [95% CI] | $\Delta$ Upper FT (so với Base) [95% CI] |
|---|---:|---:|---:|---|---|
| FLEURS vi | 6,90 | 6,88 | 6,82 | −0,02 [−0,17 đến +0,14] | −0,08 [−0,21 đến +0,08] |
| VIVOS | 6,84 | 6,81 | 7,04 | −0,03 [−0,27 đến +0,23] | +0,21 [0,00 đến +0,39] |
| FLEURS + VIVOS | 6,88 | 6,86 | 6,87 | −0,02 [−0,16 đến +0,12] | −0,01 [−0,13 đến +0,12] |
| VietMed | 13,96 | 14,15 | 14,14 | +0,19 [+0,06 đến +0,32] | +0,18 [−0,04 đến +0,35] |
| GigaSpeech2 vi | 10,65 | 10,10 | 10,21 | −0,55 [−0,66 đến −0,45] | −0,44 [−0,54 đến −0,35] |

Trên GigaSpeech2, Full FT giảm SyER từ 9,67% xuống 9,03% ở Offline FP32 và từ 10,65% xuống 10,10% ở Streaming FP32, tương đương giảm khoảng 5,1% số lỗi ban đầu ở Streaming FP32. Upper FT cũng giảm SyER ở cả hai chế độ. Trên VietMed, Upper FT tăng SyER 0,35 điểm ở Offline FP32 và 0,18 điểm ở Streaming FP32. CI chỉ nằm hoàn toàn trên 0 ở Offline FP32. Trên FLEURS + VIVOS, các CI của chênh lệch so với Base đều bao gồm 0 ở cả hai chế độ.

### 4.2. Các hệ tham chiếu, hybrid và văn bản hoàn chỉnh

**Bảng 10. WER (%) trên các bộ công khai, chuẩn GIPBench, giải mã offline**

| Hệ offline | FLEURS vi | VietMed | GigaSpeech2 vi | VIVOS |
| --- | --- | --- | --- | --- |
| GipFormer 1.5 | 6,21 | 12,43 | 6,37 | 4,51 |
| VieGem-ASR | 7,36 | 14,83 | 9,50 | 6,68 |
| Whisper large-v3 | 7,54 | 41,65 | 12,66 | 8,83 |
| Qwen3-ASR-0.6B | — | — | — | 10,24 |
| VietNote Base | 5,56 | 13,56 | 9,62 | 5,54 |
| VietNote Full FT | 5,67 | 13,77 | 8,98 | 5,61 |
| VietNote Upper FT | 5,65 | 13,91 | 9,05 | 5,61 |
| Alignment fusion | 5,11 | 14,50 | 8,33 | 5,62 |

Điểm Qwen3-ASR-0.6B ở cột VIVOS lấy từ lát VIVOS của G0 (760 câu). Đợt đối chứng này chưa có lượt chấm Qwen trên FLEURS vi, VietMed và GigaSpeech2 vi theo cùng giao thức [17].

Trên GigaSpeech2, Alignment fusion giảm WER từ 8,98% của Full FT xuống 8,33% và tăng độ chính xác token giống tiếng Anh từ 43,16% lên 68,08%, gần mức 70,49% của Whisper. Trên VietMed, Alignment fusion tăng độ chính xác ở nhóm token này từ 53,33% lên 61,00%, đồng thời làm WER tăng từ 13,77% lên 14,50%. Sự thay đổi đồng thời ở hai chỉ số phản ánh khác biệt giữa độ chính xác của một nhóm token và toàn bộ bản chép.

Trên 857 câu FLEURS, sau khôi phục chữ hoa, dấu câu và cách viết số, WER chấm đủ định dạng lần lượt là 12,43%, 12,45% và 12,42% với Base, Full FT và Upper FT. Phụ lục A đối chiếu kết quả có và không tính dấu câu.

## 5. Thảo luận và kết luận

### 5.1. Cơ cấu lỗi và giới hạn của Dev cùng nguồn

Trên Dev, Upper FT giảm 31 lỗi thay thế và 45 lỗi chèn, đồng thời tăng một lỗi xóa, cho mức giảm ròng 75 lỗi trên 550 token Anh. Số lượt thuật ngữ đúng tăng từ 404 lên 434 trên 502 lượt. Trên C1, Upper FT chỉ giảm ba lỗi thay thế, đồng thời tăng 33 lỗi xóa và giảm 68 lỗi chèn. Mức giảm ròng 38 lỗi trên 2.918 token Anh đi kèm mức giảm từ 1.133 xuống 1.112 lượt thuật ngữ đúng trên 2.105 lượt. Trong thí nghiệm này, CS-WER gộp phản ánh một bản chép ít lỗi chèn hơn, trong khi Term recall thấp hơn theo ước lượng điểm. Hai CI tương ứng chạm hoặc bao gồm 0.

Để khảo sát vai trò của độ phủ từ vựng, chúng tôi chia các lượt thuật ngữ theo việc toàn bộ cụm chuẩn hóa xuất hiện trong các đoạn tiếng Anh đã gắn nhãn của 4.841 câu fine-tuning. Tỷ lệ lượt đã gặp là 279/502 (55,6%) trên Dev và 392/2.105 (18,6%) trên C1.

**Bảng 11. Lượt thuật ngữ đúng theo độ phủ trong dữ liệu fine-tuning, Offline FP32**

| Tập đánh giá | Thuật ngữ trong dữ liệu fine-tuning | Số lượt | Base nhận đúng | Upper FT nhận đúng | Chênh lệch số lượt đúng |
|---|---|---:|---:|---:|---:|
| Dev | Đã gặp | 279 | 234 | 252 | +18 |
| Dev | Chưa gặp | 223 | 170 | 182 | +12 |
| C1 | Đã gặp | 392 | 301 | 303 | +2 |
| C1 | Chưa gặp | 1.713 | 832 | 809 | −23 |

Trên C1, nhóm thuật ngữ chưa gặp chiếm hơn bốn phần năm số lượt và giảm 23 lượt đúng. Nhóm đã gặp tăng hai lượt đúng, so với mức tăng 18 lượt trên Dev. Thành phần từ vựng giải thích một phần khác biệt. Các lát này được phân tích sau thí nghiệm và chưa có CI riêng.

### 5.2. Đối chiếu cùng thuật ngữ giữa Dev và C1

Sau chuẩn hóa, 85 thuật ngữ xuất hiện ở cả hai tập, với 166 lượt trên Dev và 249 lượt trên C1. Quy tắc ở Mục 2.4 đếm tối đa số lượt thuật ngữ trong tham chiếu mỗi câu. Nếu tham chiếu có hai lượt “code” và bản chép chỉ có một lượt, điểm là một lượt đúng.

Trên 85 thuật ngữ chung, Upper FT nâng số lượt nhận đúng trên Dev từ 151 lên 156 (90,96% lên 93,98%, thêm 5 và mất 0). Trên C1, Upper FT giảm từ 198 xuống 193 (79,52% xuống 77,51%, thêm 2 và mất 7). Hai lượt phục hồi đều là “online”. Bảy lượt mất gồm hai lượt “code” và một lượt cho mỗi từ “group”, “link”, “online”, “team”, “user”. Số lượt của từng phiên bản VietNote cho cả 85 thuật ngữ được ghi trong tệp [Dữ liệu bổ trợ](raw_materials/shared_term_recall.csv).

**Bảng 12. Các đoạn trích tham chiếu và bản chép, Offline FP32**

| Tập và mã câu | Lời tham chiếu | Base | Upper FT |
|---|---|---|---|
| Dev · vss_0011254 | chuyện logistics về chuyện phân phối | chuyện logistic về chuyện phân phối | chuyện logistics về chuyện phân phối |
| C1 · c1_gg_pubadmin_115162 | như thế nào logistics cho cái các khu vực | như thế nào logistics cho các cái khu vực | như thế nào logistics cho các cái khu vực |
| Dev · vss_0013705 | những dòng code đó là do các bạn | những dòng code đó là do các bạn | những dòng code đó là do các bạn |
| C1 · c1_gg_tech_114552 | code đúng không thì mắc cro này là mọi người viết code để | code đúng không thì cái macro này là mọi người viết code | út đúng không thì cái macro này là mọi người viết code |
| Dev · vss_0011217 | mọi người phải mua hàng online | mọi người phải mua hàng online | mọi người phải mua hàng online |
| C1 · c1_gg_edu_115157 | trên cổng online chấm niu | trên cổng on lai chấm hiu | trên cổng online chấm hu |
| C1 · c1_gg_pubadmin_114002 | hưởng bảo hiểm thất nghiệp online | hưởng ô tô online | hưởng quyền thất nghiệp bao lai |

Với “logistics”, Upper FT sửa “logistic” thành “logistics” trên Dev, còn hai phiên bản đều viết đúng ở ví dụ C1. Trong câu C1 có hai lần “code”, Upper FT đổi lượt đầu thành “út” và giữ lượt sau. Với “online”, Upper FT sửa “on lai” thành “online” ở ví dụ cổng trực tuyến nhưng bỏ mất dạng đúng trong câu hành chính công. Những trích đoạn này thể hiện khác biệt giữa các bản chép. Cần nghe lại để xác định ảnh hưởng của phát âm và chất lượng tín hiệu.

Việc giữ cùng danh sách 85 thuật ngữ vẫn cho chiều thay đổi ngược nhau trên Dev và C1. Hai giả thuyết phù hợp với kết quả. Thứ nhất, fine-tuning có thể thích nghi với cách phát âm và ngữ cảnh chuyển ngữ thường gặp trong VietSuperSpeech. Việc chọn checkpoint trên Dev cùng nguồn làm khó việc tách hiệu ứng đó khỏi thiên lệch chọn mô hình. Thứ hai, ở miền mới, bộ giải mã có thể giảm phát token tiếng Anh khi tín hiệu hoặc ngữ cảnh kém rõ, phù hợp với việc lỗi chèn giảm và lỗi xóa tăng. Để phân biệt hai cơ chế, có thể kiểm soát tần suất và điều kiện thu, nghe lại các đoạn chuyển từ đúng sang sai và so sánh điểm phát token tại cùng vị trí âm thanh.

### 5.3. Nghịch lý miền y khoa (ViMedCSS)

ViMedCSS đóng góp 1,9847 trong 4,00 giờ code-switching huấn luyện, xấp xỉ một nửa. Dù vậy, Upper FT làm tăng CS-WER (S+D) trên toàn C0 thêm **1,91 điểm** (95% CI [+0,67 đến +3,33]) và làm tăng SyER Offline FP32 trên VietMed thêm **0,35 điểm** (95% CI [+0,01 đến +0,59]). Cả hai CI ghép cặp theo từng bộ nằm trên 0. Trên lát C0 tách theo video, CI của mức tăng CS-WER (S+D) bao gồm 0. Hai bộ y khoa cũng đo các đích khác nhau, gồm lỗi trên token tiếng Anh ở C0 và lỗi âm tiết toàn câu ở VietMed.

Một giả thuyết có thể kiểm tra là nhãn gốc ViMedCSS, được giữ ngoài bước lọc đồng thuận hai hệ, dùng cách viết thuật ngữ, viết tắt hoặc phiên âm khác với nhãn chấm của GIPBench và quy ước chuẩn hóa, từ vựng của VietNote. Hồ sơ C0 ghi nhãn gốc và nhãn GIPBench khác nhau ở 339/658 câu [17]. Con số này đo chênh lệch nhãn trên tập kiểm tra. Để xác định tác động lên huấn luyện, cần đối chiếu nhãn ở phần train theo cùng quy ước, rồi so sánh các lần fine-tuning có và không hiệu chỉnh nhãn trên tập y khoa tách video và kênh. Điều kiện thu và độ hẹp của vốn từ y khoa cũng cần được kiểm soát trong phép thử đó.

### 5.4. GigaSpeech2 và C1 đo hai đích từ vựng khác nhau

Upper FT nâng độ chính xác trên 2.857 token Latin được bộ lọc chính tả chọn ở GigaSpeech2 từ 35,00% lên 43,37%, tức **+8,37 điểm** (95% CI [+7,05 đến +9,79]). Trên C1, Term recall giảm **1,00 điểm**, từ 53,82% xuống 52,83% (95% CI [−2,05 đến +0,00]). Nhóm token GigaSpeech2 có thể gồm tên riêng, từ mượn thông dụng và đơn vị đo, trong khi C1 yêu cầu khớp các thuật ngữ gắn nhãn theo cách đọc trong từng miền, kể cả các cụm nhiều từ. Việc hai chỉ số thay đổi ngược chiều phù hợp với giả thuyết rằng thích nghi tốt trên nhóm từ phổ thông có thể đi kèm độ phủ hạn chế với thuật ngữ chuyên ngành hẹp. Cần gắn nhãn cùng quy ước và phân nhóm từ vựng trên hai bộ để định lượng đóng góp của từng nhóm.

Gộp tất cả âm tiết cũng làm giảm trọng số của mỗi thuật ngữ riêng lẻ trong SyER. Trên FLEURS + VIVOS, Upper FT đạt SyER Streaming FP32 6,87%, so với 6,88% của Base, với 95% CI của chênh lệch [−0,13 đến +0,12]. Kết quả theo nguồn ở Phụ lục A cho thấy WER giảm trên công nghệ và giáo dục, trong khi CI bao gồm 0 trên tài chính, hành chính công và C0 y khoa.

![Forest plot chênh lệch WER theo miền](raw_materials/figures/vietnote_wer_by_domain.png)

*Hình 3. Chênh lệch WER toàn câu giữa Upper FT và Base theo miền ở Offline FP32. Giá trị âm biểu thị WER thấp hơn. Các đoạn ngang là CI 95% ghép cặp của từng lát. Bốn hàng đầu lấy từ các lát của G0 trong Bảng A.1. Hàng y khoa lấy từ C0 đầy đủ trong Bảng 5.*

### 5.5. Giới hạn và kết luận

Upper FT có CS-WER thấp nhất trong ba phiên bản VietNote trên Dev ở cả bốn cấu hình. Full FT có SyER thấp nhất trong ba phiên bản trên GigaSpeech2 ở cả Offline FP32 và Streaming FP32. Thí nghiệm dùng một seed huấn luyện cho mỗi phương án. CI phản ánh biến động theo mẫu đánh giá, chưa bao quát biến động giữa các lần huấn luyện, ảnh hưởng của chọn mô hình hay hiệu chỉnh đồng thời cho nhiều phép so sánh.

Đối chiếu SHA-256 trên hỗn hợp fine-tuning kiểm tra trùng nguyên tệp trong phạm vi đã kiểm. Quy trình này chưa bảo đảm tách hoàn toàn người nói hoặc kênh với VietSuperSpeech, Common Voice vi 27 và FLEURS. Hồ sơ benchmark cũng ghi nhận các đoạn âm thanh tương tự trong những pool nguồn rộng hơn [17]. G-Group thiếu ID người nói, nên lấy mẫu lại theo câu có thể đánh giá thấp bất định khi nhiều câu thuộc cùng người nói hoặc cùng phiên ghi. Lát C0 tách video giảm giao theo ID video nhưng vẫn có thể trùng kênh hoặc người nói. Hai kết quả G0 và C1 chia sẻ bản ghi, nên cần đọc cùng cấu trúc giao nhau ở Mục 2.1.

Trên C1, Full FT đơn lẻ giảm WER nhưng có Term recall thấp hơn Base. Kết hợp Whisper nâng Term recall của cả hai hybrid lên trên Base và thêm một lượt suy luận. Cả hai hệ dùng Full FT để giữ cùng bản chép tiếng Việt đầu vào. Các đối chứng Base + Whisper và Upper FT + Whisper theo cùng quy tắc hợp nhất chưa được chạy, nên kết quả chưa tách được đóng góp riêng của fine-tuning. LLM correction còn cần gọi mô hình khi hai bản chép bất đồng. Kết quả G0 của Alignment fusion cho thấy số token giống tiếng Anh ngoài tham chiếu có thể tăng. Tỷ lệ tương ứng của LLM correction trên lát 3.036 câu và kết quả trên toàn G0, C0 chưa được đo. Hồ sơ chưa có CI ghép cặp trực tiếp giữa hai hybrid hoặc độ trễ đầu-cuối ghép cặp để so sánh chi phí.

Kết quả chính là sự phân kỳ giữa CS-WER và Term recall trên C1. Phân rã lỗi cho thấy vì sao CS-WER gộp có thể đưa đến kết luận sai về khả năng phục hồi thuật ngữ. Một phép đánh giá tiếp theo cần cố định checkpoint và ngưỡng trước khi chấm trên tập code-switching tách người nói, kênh và nguồn ghi, sau đó báo cáo đồng thời Term recall, CS-WER (S+D) và thông tin lỗi chèn.

## Phụ lục A. Kết quả chi tiết và thí nghiệm bổ trợ

### A.1. WER theo nguồn trên G0

**Bảng A.1. WER (%) theo nguồn trên G0, Offline FP32**

| Bộ đánh giá | Số câu | Base | Full FT | Upper FT | $\Delta$ Full FT (so với Base) [95% CI] | $\Delta$ Upper FT (so với Base) [95% CI] |
|---|---:|---:|---:|---:|---|---|
| VIVOS | 760 | 5,54 | 5,61 | 5,61 | +0,06 [−0,16 đến +0,28] | +0,06 [−0,14 đến +0,24] |
| Common Voice vi 27 | 1.593 | 8,78 | 8,30 | 8,63 | −0,48 [−0,80 đến −0,20] | −0,15 [−0,37 đến +0,06] |
| Công nghệ | 508 | 26,38 | 25,82 | 25,60 | −0,56 [−1,15 đến +0,05] | −0,78 [−1,37 đến −0,15] |
| Giáo dục | 495 | 26,19 | 25,48 | 25,48 | −0,71 [−1,32 đến −0,10] | −0,71 [−1,38 đến −0,05] |
| Tài chính | 529 | 26,65 | 27,04 | 26,92 | +0,39 [−0,19 đến +0,96] | +0,27 [−0,26 đến +0,86] |
| Hành chính công | 515 | 26,13 | 25,36 | 25,62 | −0,77 [−1,50 đến −0,03] | −0,51 [−1,20 đến +0,20] |

### A.2. Ảnh hưởng của quy tắc chấm

**Bảng A.2. WER / CER (%) theo chuẩn GIPBench, Offline FP32**

| Bộ đánh giá | Số câu | Base | Full FT | Upper FT | $\Delta$ Full FT (so với Base) [95% CI] | $\Delta$ Upper FT (so với Base) [95% CI] |
|---|---:|---:|---:|---:|---|---|
| FLEURS vi | 857 | 5,56 / 3,23 | 5,67 / 3,24 | 5,65 / 3,26 | +0,11 [−0,02 đến +0,23] | +0,09 [−0,02 đến +0,20] |
| VIVOS | 760 | 5,54 / 2,78 | 5,61 / 2,69 | 5,61 / 2,72 | +0,06 [−0,16 đến +0,28] | +0,06 [−0,14 đến +0,24] |
| VietMed | 3.437 | 13,56 / 10,88 | 13,77 / 11,22 | 13,91 / 11,39 | +0,21 [−0,00 đến +0,37] | +0,35 [+0,01 đến +0,59] |
| GigaSpeech2 vi | 4.422 | 9,62 / 5,67 | 8,98 / 5,34 | 9,05 / 5,41 | −0,64 [−0,74 đến −0,54] | −0,57 [−0,66 đến −0,47] |

Hai cột chênh lệch ở Bảng A.2 tính trên WER. Cận dưới −0,00 của Full FT trên VietMed là giá trị âm rất nhỏ sau làm tròn (−0,00313 điểm trước làm tròn).

**Bảng A.3. Kết quả trên 857 câu FLEURS ở ba cách chấm**

| Mô hình | WER đầy đủ (%) | WER bỏ dấu câu (%) | SyER (%) |
| --- | --- | --- | --- |
| VietNote Base | 12,43 | 9,33 | 5,71 |
| Full FT | 12,45 | 9,39 | 5,76 |
| Upper FT | 12,42 | 9,34 | 5,76 |

### A.3. Ablation và sàng lọc checkpoint

VE01 dùng hỗn hợp có nhiều tiếng Anh đơn ngữ và ít code-switching thật. VE02A dùng hỗn hợp 4,85 giờ xử lý trên Kaggle. Cả hai làm tăng WER trên lát tiếng Việt 300 câu. VE03-B chỉ cập nhật decoder và joiner. VE04-A lọc nhãn VietSuperSpeech và tăng trọng số thuật ngữ hiếm hoặc dễ nhầm, còn VE04-B bổ sung L2-ARCTIC [22]. Model soup ghép 40% Upper FT, 30% VE04-B và 30% Full FT sau WiSE-FT. CS-WER và Term recall tính trên 323 câu Dev, còn số token giống tiếng Anh phát sinh tính trên lát 300 câu. Hai decoder có điểm Base riêng. Tệp [Điểm sàng lọc theo checkpoint](raw_materials/ft_screening.csv) ghi kết quả chi tiết.

**Bảng A.4. Kết quả ablation và sàng lọc theo bộ giải mã**

| Phương án | Decoder | CS-WER | Term recall | Token phát sinh / 100 câu tiếng Việt |
| --- | --- | --- | --- | --- |
| Pilot mix (VE01) | ONNX beam | 37,82 | 80,48 | 3,00 |
| Restricted-data FT (VE02A) | ONNX beam | 31,45 | 82,87 | 0,67 |
| Full FT, epoch average | ONNX beam | 24,36 | 85,06 | 2,00 |
| Full FT, WiSE-FT 0,65 | ONNX beam | 29,09 | 84,66 | 0,67 |
| Upper FT, WiSE-FT 0,65 | ONNX beam | 25,45 | 86,45 | 1,33 |
| Upper FT, WiSE-FT 0,80 | ONNX beam | 24,36 | 86,25 | 1,67 |
| Rare-term sampling (VE04-A) | ONNX beam | 21,64 | 86,25 | 2,33 |
| Accented English (VE04-B) | ONNX beam | 27,09 | 84,86 | 1,33 |
| Base, greedy control | Greedy | 39,64 | 80,08 | 1,33 |
| Head-only FT (VE03-B), epoch 1 | Greedy | 40,91 | 68,53 | 2,00 |
| Model soup | Greedy | 27,09 | 84,86 | 2,00 |

Các pilot VietNote còn khảo sát learning rate (0,0045 và 0,0015) và giới hạn thời lượng (20 và 45 giây). Data replay, lọc nhãn giả và đồng thuận giữa hai hệ tham gia chuẩn bị dữ liệu. Các nhánh mining, distillation và TTS chưa cung cấp đối chứng để ước lượng ảnh hưởng riêng lên CS-WER.

### A.4. Thí nghiệm GipFormer và VieGem-ASR trước G0/C0/C1

Trên tập giữ riêng 1.000 câu, GipFormer [20] đạt CS-WER 83,28% với greedy search, 81,64% với beam search và 80,98% khi bổ sung hotwords. Chênh lệch của hotwords so với beam search là −0,66 điểm (95% CI [−3,41 đến +1,79]). Trong một phân tích chẩn đoán riêng, conditional blank penalty khôi phục tối đa 4/85 trường hợp gần đúng. Chỉnh trực tiếp joiner chưa đạt tiêu chí đã đăng ký. Xem [Conditional blank penalty](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/reports/phase3c_conditional_blank.md) và [Đánh giá held-out](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/reports/final_acceptance.md).

Ở nhánh VieGem-ASR [21], phép thử đệm 0,3 giây im lặng ở mỗi đầu clip giảm WER trên các nguồn G-Group khoảng 0,3–1,7 điểm. Beam search, KenLM và oracle hotwords được khảo sát riêng. Oracle hotwords sử dụng thông tin từ vựng bổ sung. Các bảng open-vocabulary dùng các lượt cùng điều kiện thông tin. Các cấu hình được mô tả trong [Hồ sơ giải mã](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/reports/general_asr_progress_vi.md).

## Phụ lục B. Kết quả tham chiếu do tác giả VietNote công bố

Các số liệu ở phụ lục này theo giao thức upstream [1]. Cột Dev CS dùng SyER, còn “Từ tiếng Anh đúng” là chỉ số upstream. Dev có **1.600 câu trong 4,6 giờ**, chia đều thành bốn nhóm gồm hội thoại Việt–Anh trên YouTube, lời nói đa vùng giọng, lời đọc và lời nói y khoa có thuật ngữ tiếng Anh. Lát API code-switching lấy 100 câu mỗi nhóm với seed 0. Lát tiếng Việt đọc lấy 200 câu FLEURS và 200 câu VIVOS. Upstream công bố kết quả gộp. Phụ lục C mô tả giới hạn tái lập ở cấp câu. Xem [Bảng điểm upstream](https://github.com/kaisye/vietnote-asr/blob/main/docs/BENCHMARK.en.md).

**Bảng B.1. Điểm công bố cho VietNote gốc ở Streaming và Offline FP32**

| Cấu hình gốc | VietMed | GigaSpeech2 vi | FLEURS + VIVOS | Dev CS SyER | Từ tiếng Anh đúng (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Streaming FP32 | 13,87 | 10,65 | 6,88 | 9,62 | 75,5% |
| Offline FP32 | 13,44 | 9,67 | 5,69 | 8,64 | 76,5% |

**Bảng B.2. Kết quả đối chiếu các hệ ASR do tác giả VietNote công bố (%)**

| Hệ công bố | VietMed | GigaSpeech2 | FLEURS + VIVOS | Dev CS SyER | Từ tiếng Anh đúng |
| --- | ---: | ---: | ---: | ---: | ---: |
| VietNote 78M streaming | 13,87 | 10,65 | 6,88 | 9,62 | 75,5 |
| hynt Zipformer 30M streaming | 14,30 | 8,87 | 7,73 | 12,58 | 24,7 |
| Moonshine streaming tiny vi | 19,74 | 14,38 | 10,50 | 22,10 | 20,8 |
| hynt Zipformer 150M | 11,90 | 7,20 | 5,14 | 10,81 | 35,5 |
| hynt Zipformer 30M | 12,93 | 7,40 | 6,06 | 11,01 | 28,9 |
| viet-asr (dangvansam) int8 | 17,33 | 14,71 | 15,21 | 16,52 | 5,0 |
| VietASR Zipformer 70k h | 14,19 | 6,75 | 7,50 | 13,22 | 14,3 |
| PhoWhisper large | 16,74 | — | 6,03 | 16,31 | 30,8 |
| Whisper large-v3 | 36,64 | — | 8,08 | 15,21 | 67,8 |

**Bảng B.3. Kết quả đối chiếu trên hai lát 400 câu (%)**

| Hệ trên hai lát API | Dev CS SyER | Từ tiếng Anh đúng | FLEURS + VIVOS SyER |
| --- | ---: | ---: | ---: |
| VietNote 78M offline | 8,40 | 77,3 | 5,32 |
| Gemini 4 Argon | 8,62 | 87,7 | 2,61 |
| VietNote 78M streaming | 9,54 | 75,6 | 6,45 |
| Soniox | 10,32 | 78,4 | 4,04 |
| GPT-audio | 11,67 | 79,1 | 7,24 |
| Whisper large-v3 | 15,03 | 66,7 | 7,99 |
| GPT-audio-mini | 15,15 | 71,4 | 8,47 |
| Gemini 3.8 Flash (low reasoning) | 16,51 | 81,1 | 12,02 |
| PhoWhisper large | 17,58 | 28,4 | 5,66 |

Trên 857 câu FLEURS chấm văn bản hoàn chỉnh, tác giả báo cáo Soniox 10,09%, VietNote offline kèm ITN và khôi phục dấu câu 12,42%, VietNote streaming với cùng pipeline 13,55%, Whisper large-v3 15,05%, PhoWhisper 20,57%, viet-asr 86M 21,08% và hynt 30M streaming 24,61%. Phép chấm tính cả chữ hoa, dấu câu và chữ số. Xem [Model card VietNote](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming#evaluation).

## Phụ lục C. Hồ sơ tái lập

**Bảng C.1. Hồ sơ kiểm tra và tái lập thí nghiệm**

| Hạng mục | Phạm vi và trạng thái | Nguồn |
|---|---|---|
| Mã và giao thức GIPBench | Commit `b8ffd8fc732dabac099a19004ce031b80bc8194e` | [Commit thí nghiệm](https://github.com/vbwork2/Gipbench/commit/b8ffd8fc732dabac099a19004ce031b80bc8194e), [Datasheet GIPBench](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/docs/datasheet_bench_v1.md), [Giao thức benchmark](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/docs/benchmark_protocol_v1.md). |
| Scorer và bootstrap | GIPBench strict cho WER, CER và chỉ số CS. Áp dụng paired bootstrap với 1.000 mẫu lặp, seed 0 | [Bộ đếm lỗi](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/src/gipbench/core/scoring.py), [Bootstrap ghép cặp](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/src/gipbench/core/evalstats.py). |
| Recipe, giải mã và Base | Hai cấu hình fine-tuning và script offline. Revision Base `69eec0a86fef25639996813d3e10fbe656659650` | [Full FT](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/configs/model/experiments/vietnote_ve02_real_cs.yaml), [Upper FT](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/configs/model/experiments/vietnote_ve03a_freeze_low_enc.yaml), [Script offline](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/scripts/experiments/decode_vietnote_offline.py), [Model card VietNote](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming). |
| Số liệu và dấu kiểm toàn vẹn | Phụ liệu kèm bản thảo gồm điểm số, checksum, manifest tham chiếu và cấu hình giải mã. Hồ sơ hybrid ghi đầu vào và so sánh ghép cặp | [Bảng điểm và checksum](raw_materials/benchmark_results.json), [Hồ sơ hybrid](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/reports/VIETNOTE_HYBRID_FUSION_VERIFICATION.md). |
| Trọng số fine-tuning và đầu ra theo câu | Hai checkpoint và log xác nhận hiện có trong repo cục bộ và đã được đối chiếu SHA-256. Gói GIPBench v1.1.3 cục bộ cung cấp benchmark và các mốc tham chiếu. Chưa xác minh được địa chỉ công bố checkpoint, manifest, bản chép theo câu hoặc log của riêng thí nghiệm fine-tuning. | [Trang Releases](https://github.com/vbwork2/Gipbench/releases). |
| Dev upstream | Tài liệu upstream công bố điểm tổng hợp, quy mô, thời lượng Dev và cách lấy mẫu hai lát API. Thông tin công bố chưa đủ để tái lập ở cấp câu, vì chưa xác minh được manifest ID, bản chép tham chiếu, danh sách ID hoặc thời lượng riêng của hai lát 400 câu. | [Giao thức upstream](https://github.com/kaisye/vietnote-asr/blob/main/docs/BENCHMARK.en.md). |

## Tài liệu tham khảo

[1] Kaisye. *VietNote ASR — Streaming Vietnamese–English Code-Switching Speech Recognition*. Hồ sơ mô hình, 2026. [VietNote-Zipformer-78M-Streaming](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming).

[2] Yao, Z. và cộng sự. *Zipformer — A Faster and Better Encoder for Automatic Speech Recognition*. ICLR, 2024. [arXiv:2310.11230](https://arxiv.org/abs/2310.11230).

[3] Nguyen, T. X. và cộng sự. *ViMedCSS — A Vietnamese Medical Code-Switching Speech Dataset & Benchmark*. LREC, 2026, tr. 5657–5665. [ACL Anthology](https://aclanthology.org/2026.lrec-1.445/).

[4] Do, L. và cộng sự. *VietSuperSpeech — A Large-Scale Vietnamese Conversational Speech Dataset for ASR Fine-Tuning in Chatbot, Customer Support, and Call Center Applications*. 2026. [arXiv:2603.01894](https://arxiv.org/abs/2603.01894).

[5] Wortsman, M. và cộng sự. *Robust Fine-Tuning of Zero-Shot Models*. CVPR, 2022. [arXiv:2109.01903](https://arxiv.org/abs/2109.01903).

[6] MMLab-UIT. *VietSpeech — Vietnamese Social Voice Dataset*. [Hồ sơ dữ liệu chính thức](https://huggingface.co/datasets/NhutP/VietSpeech).

[7] capleaf. *viVoice*. [Hồ sơ dữ liệu chính thức](https://huggingface.co/datasets/capleaf/viVoice).

[8] DataHive AI. *Multilingual Conversations*. [Hồ sơ bản mẫu chính thức](https://huggingface.co/datasets/datahiveai/multilingual-conversations-sample).

[9] Conneau, A. và cộng sự. *FLEURS — Few-shot Learning Evaluation of Universal Representations of Speech*. [arXiv:2205.12446](https://arxiv.org/abs/2205.12446).

[10] Mozilla Common Voice. *Common Voice Scripted Speech 27.0 — Vietnamese*. [Danh mục phát hành chính thức](https://commonvoice.mozilla.org/vi/datasets).

[11] Van Dinh, N. và cộng sự. *Multi-Dialect Vietnamese — Task, Dataset, Baseline Models and Challenges*. EMNLP, 2024. [ACL Anthology](https://aclanthology.org/2024.emnlp-main.426/).

[12] Luong, H.-T. và Vu, H.-Q. *VIVOS — Vietnamese Speech Corpus for ASR*. AILAB, HCMUS, 2016. [Zenodo](https://zenodo.org/records/7068130).

[13] Le-Duc, K. *VietMed — A Dataset and Benchmark for Automatic Speech Recognition of Vietnamese in the Medical Domain*. LREC-COLING, 2024. [ACL Anthology](https://aclanthology.org/2024.lrec-main.1509/).

[14] Yang, Y. và cộng sự. *GigaSpeech 2 — An Evolving, Large-Scale and Multi-domain ASR Corpus for Low-Resource Languages with Automated Crawling, Transcription and Refinement*. [arXiv:2406.11546](https://arxiv.org/abs/2406.11546).

[15] Qwen. *Qwen3-ASR-0.6B*. [Hồ sơ mô hình chính thức](https://huggingface.co/Qwen/Qwen3-ASR-0.6B).

[16] OpenAI. *Whisper large-v3*. [Hồ sơ mô hình chính thức](https://huggingface.co/openai/whisper-large-v3).

[17] GIPBench. *Datasheet benchmark v1.1*. [Hồ sơ dữ liệu ở commit thí nghiệm](https://github.com/vbwork2/Gipbench/blob/b8ffd8fc732dabac099a19004ce031b80bc8194e/docs/datasheet_bench_v1.md).

[18] nhatminh. *code_switch_OM*. [Hồ sơ dữ liệu](https://huggingface.co/datasets/nhatminh/code_switch_OM).

[19] OpenAI. *GPT-4o-mini*. [Hồ sơ mô hình chính thức](https://developers.openai.com/api/docs/models/gpt-4o-mini).

[20] G-Group AI Lab. *GipFormer 1.5 — 68M RNN-T*. [Hồ sơ mô hình chính thức](https://huggingface.co/g-group-ai-lab/gipformer1.5-68M-rnnt).

[21] 5CD-AI. *VieGem-ASR*. [Hồ sơ mô hình chính thức](https://huggingface.co/5CD-AI/VieGem-ASR).

[22] Zhao, G. và cộng sự. *L2-ARCTIC — A Non-Native English Speech Corpus*. Interspeech, 2018. [Trang bộ dữ liệu](https://psi.engr.tamu.edu/l2-arctic-corpus/).
