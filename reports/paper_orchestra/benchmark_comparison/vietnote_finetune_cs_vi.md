# Fine-tuning VietNote có giúp nhận đúng từ tiếng Anh trong câu tiếng Việt?

Bản thảo nghiên cứu · 30/11/2026

## Tóm tắt

Một bản chép có thể chính xác hơn ở phần tiếng Việt nhưng vẫn sai ngay thuật ngữ tiếng Anh mà người nói muốn nhắc tới. Chúng tôi đánh giá vấn đề này bằng cách fine-tune VietNote trên 10 giờ tiếng nói, sau đó chấm riêng độ chính xác toàn câu và khả năng khôi phục thuật ngữ. Trên 323 câu dùng để lựa chọn mô hình, upper-layer fine-tuning nâng term recall từ 80,48% lên 86,45%. Mô hình vừa ít bỏ sót hoặc thay sai từ tiếng Anh, vừa ít chèn từ quanh vị trí chuyển ngôn ngữ. Trên 1.260 câu thuộc bốn lĩnh vực khác, mô hình vẫn chép toàn câu chính xác hơn, nhưng phần cải thiện ở đoạn tiếng Anh chủ yếu đến từ việc giảm chèn từ. Term recall ở đây là 52,83%, so với 53,82% của VietNote gốc. Khi đánh giá trên lời nói tiếng Việt đa chủ đề, cả hai cách fine-tuning đều giảm lỗi âm tiết trên GigaSpeech2 ở chế độ offline decoding và streaming decoding. Khi kết hợp Full FT và Whisper large-v3 trên tập đa miền, alignment-based fusion đạt CS-WER 46,61% và LLM-based correction đạt term recall 61,52%, so với 54,15% và 53,16% của Full FT đơn lẻ. Các phép đo cho thấy khả năng thích nghi với lời nói code-switching, đồng thời xác định giới hạn của việc dùng kết quả trên development set để dự đoán độ chính xác thuật ngữ ở miền mới.

## 1. Câu hỏi nghiên cứu

Trong một đoạn hội thoại về công nghệ hoặc y khoa, một thuật ngữ tiếng Anh có thể chỉ chiếm vài âm tiết nhưng mang phần lớn thông tin của câu. Khi hệ nhận dạng bỏ sót tên kỹ thuật, phần tiếng Việt xung quanh vẫn có thể được chép đúng. Một dạng lỗi khác xuất hiện khi hệ tự thêm từ tiếng Anh tại vị trí code-switching. Hai lỗi này đòi hỏi hai khả năng khác nhau: nhận ra thuật ngữ thực sự được nói và tránh phát sinh thuật ngữ ngoài lời nói.

VietNote là mô hình nhận dạng song ngữ Việt–Anh có thể xử lý tiếng nói ngay trong khi người dùng đang nói. Nghiên cứu đặt câu hỏi liệu một lượng nhỏ dữ liệu code-switching bổ sung có cải thiện hai khả năng trên hay không. Chúng tôi so sánh hai cách fine-tuning trên cùng dữ liệu, kiểm tra xem hiệu quả có chuyển sang lĩnh vực khác hay không, rồi đo ảnh hưởng lên chất lượng nhận dạng tiếng Việt nói chung.

## 2. Dữ liệu và phương pháp

### Từ nguồn tiếng nói đến training set

Trong 39,67 giờ bản ghi khả dụng sau khâu thu thập và sàng lọc, chúng tôi chọn 4.841 phát ngôn, tương đương 10,00 giờ, cho cả hai thí nghiệm. Theo thời lượng, 40% là câu tiếng Việt có xen tiếng Anh, 20% là hội thoại thuần Việt và 40% là tiếng Việt đọc. Phần code-switching cung cấp 2.415 đoạn tiếng Anh trong 1.535 phát ngôn, với 1.095 thuật ngữ khác nhau. Hai nhóm còn lại cho mô hình tiếp xúc với hội thoại và lời đọc tiếng Việt trong quá trình thích nghi. Thiết kế này cho phép theo dõi cả lợi ích trên từ tiếng Anh lẫn nguy cơ chèn từ tiếng Anh vào câu thuần Việt.

| Loại lời nói | Giờ | Nguồn |
| --- | ---: | --- |
| Code-switching Việt-Anh nội câu | 4,00 | VietSuperSpeech 1,9894 h, ViMedCSS 1,9847 h, DataHive 0,0264 h |
| Hội thoại tiếng Việt | 2,00 | VietSpeech 1,0834 h, viVoice 0,7226 h, DataHive 0,1952 h |
| Tiếng Việt đọc | 4,00 | FLEURS vi 3,3391 h, Common Voice vi 27 đã lọc 0,6632 h |

Chất lượng bản chép được kiểm tra theo nguồn. Với các cuộc hội thoại DataHive, chúng tôi chia theo cuộc trước khi cắt câu, dành năm cuộc cho huấn luyện và ba cuộc cho phát triển. Khi cần tạo nhãn tự động, chúng tôi đối chiếu bản chép của Qwen3-ASR và Whisper large-v3, chỉ giữ đoạn code-switching khi hai hệ thống nhất về phần tiếng Anh sau chuẩn hóa. Mười một đoạn qua được bước kiểm tra này, còn 313 đoạn có bất đồng được dành để rà soát. Với ViMedCSS, cả hai hệ thường bỏ sót từ chuyên ngành trong mẫu kiểm tra, nên chúng tôi giữ bản chép y khoa do nguồn cung cấp. Với viVoice, chúng tôi loại 558 đoạn từ các kênh sách nói để nhóm hội thoại phản ánh đúng loại lời nói cần học.

### So sánh hai cách fine-tuning

Cả hai phương án xuất phát từ cùng một VietNote gốc, dùng chung kiến trúc Zipformer và bộ từ vựng song ngữ. Phương án **full fine-tuning** cho phép cập nhật toàn bộ 77,69 triệu tham số. Phương án **upper-layer fine-tuning** giữ cố định tầng biểu diễn đầu vào và ba cụm đầu của encoder, chỉ cập nhật ba cụm encoder còn lại cùng các thành phần dự đoán đầu ra của transducer, tổng cộng 59,29 triệu tham số. Giả thuyết của phương án thứ hai là các acoustic representation đã học ở tầng thấp vẫn hữu ích, trong khi tầng trên có thể thích nghi với cách phát âm và ngữ cảnh của thuật ngữ. Thí nghiệm đo hệ quả của lựa chọn này qua đầu ra nhận dạng.

Hai mô hình được huấn luyện trong ba epoch trên cùng một training set, cùng initial learning rate 0,0005 và cùng cách ghép câu thành lô theo thời lượng. Để hạn chế sự dịch chuyển quá xa mô hình gốc, chúng tôi dùng weight interpolation theo WiSE-FT. Ở các mô hình đem so sánh, chúng tôi kết hợp 65% trọng số trung bình đến cuối epoch đầu với 35% trọng số của VietNote gốc. Vì cả hai phương án cùng dùng weight interpolation, thí nghiệm cho biết hiệu quả của từng quy trình hoàn chỉnh. Việc xác định đóng góp riêng của weight interpolation cần thêm đối chứng.

Chúng tôi chọn ứng viên theo hai tiêu chí đồng thời: ít lỗi trên phần code-switching và ít từ tiếng Anh bị chèn vào câu thuần Việt. Một phương án tăng tỷ trọng thuật ngữ hiếm cho tỷ lệ lỗi code-switching thấp hơn trên tập chọn mô hình (21,64%), nhưng chèn 2,33 từ giống tiếng Anh trên 100 câu thuần Việt. Phương án upper-layer fine-tuning đạt 25,45% và 1,33 từ chèn trên 100 câu, đáp ứng cả hai ngưỡng đã dùng. Trong các bảng, **Base** chỉ VietNote gốc, **Full FT** chỉ full fine-tuning và **Upper FT** chỉ upper-layer fine-tuning.

### Hai phương pháp hybrid

Cả hai hệ hybrid đều bắt đầu bằng hai bản chép độc lập của cùng audio: VietNote **Full FT** và Whisper large-v3. Bản chép Full FT cung cấp ngữ cảnh tiếng Việt. Whisper cung cấp phương án thứ hai cho từ tiếng Anh. Khi hai bản chép khác nhau, vấn đề là chọn đúng đoạn cần sửa mà vẫn giữ các từ đã đúng ở xung quanh.

**Alignment fusion** căn chỉnh hai chuỗi rồi xét những đoạn mà Whisper đưa ra từ giống tiếng Anh còn thiếu trong Full FT. Một đoạn phải qua kiểm tra độ dài và độ tương đồng ký tự hoặc khung phụ âm trước khi được ghép. Phương pháp chạy cục bộ. **LLM correction** dùng GPT-4o-mini khi hai bản chép khác nhau về tập từ giống tiếng Anh. Mô hình nhận hai bản chép để hiệu đính, và hệ thống dùng lại bản Full FT khi đầu ra vi phạm điều kiện về độ dài, ký tự hoặc nội dung lặp. Cả hai phương pháp dùng thông tin có sẵn khi suy luận; reference transcript chỉ tham gia bước đánh giá. [Thiết kế và kiểm chứng hybrid](../../VIETNOTE_HYBRID_FUSION_VERIFICATION.md)

### Xây dựng bộ đánh giá và xác định lỗi

GIPBench cố định bản ghi, reference transcript và cách chấm trước khi so sánh mô hình. Tập tiếng Việt tổng hợp (G0) có 4.400 câu, bao gồm tiếng đọc và tiếng nói tự nhiên. Trong tập này, 1.260 câu có code-switching tạo thành multi-domain test set (C1), gồm 465 câu công nghệ, 346 câu giáo dục, 294 câu tài chính và 155 câu hành chính công. Nhóm chú thích xác định cách đọc của 445 thuật ngữ và kiểm tra riêng chín trường hợp dễ nhầm giữa từ “ai” và chữ viết tắt “AI”. Quyết định gắn nhãn dựa vào cách phát âm trong câu. Vì toàn bộ C1 thuộc G0, hai kết quả mô tả hai góc nhìn trên dữ liệu có phần giao nhau.

Tập y khoa (C0) gồm 658 câu khó từ 404 video của ViMedCSS. Đối chiếu tệp âm thanh không phát hiện bản sao nguyên tệp giữa tập fine-tuning và các tập đánh giá đã kiểm tra. Tuy vậy, 388 câu y khoa đến từ video cũng xuất hiện trong phần huấn luyện của ViMedCSS. Chúng tôi báo riêng kết quả trên 270 câu còn lại để xem nhận định có thay đổi khi nguồn video được tách hay không.

Mỗi mô hình nghe cùng các bản ghi. Sau khi chuẩn hóa đồng nhất bản chép dự đoán và tham chiếu, chúng tôi đếm ba loại lỗi: substitution, deletion và insertion. **Word error rate (WER)** là tổng số lỗi chia cho số đơn vị trong lời tham chiếu. Với cách tách theo khoảng trắng, đơn vị tiếng Việt thường tương ứng với một âm tiết. **Code-switching word error rate (CS-WER)** tính lỗi quy về phần tiếng Anh, gồm cả insertion sát ranh giới chuyển ngôn ngữ. **Term recall** tính trên số lần thuật ngữ thực sự xuất hiện. Chỉ số cuối trả lời trực tiếp câu hỏi người đọc quan tâm: trong các thuật ngữ đã được nói, bao nhiêu thuật ngữ được chép đúng?

Chúng tôi thử offline decoding và streaming decoding, mỗi cách được đánh giá ở hai cấu hình: 32-bit floating point (FP32) và 8-bit integer quantization (INT8). Trong chế độ streaming, âm thanh được cấp từng đoạn 100 mili giây. Với mỗi phép so sánh, hai mô hình dùng cùng điều kiện giải mã. 95% confidence interval (95% CI) được ước lượng bằng 1.000 lần paired bootstrap, giữ kết quả của các mô hình trên cùng câu hoặc cụm câu đi cùng nhau. Chênh lệch trong bài tính bằng điểm phần trăm từ số liệu trước khi làm tròn.

## 3. Kết quả nhận dạng code-switching

### Trên development set, mô hình vừa nghe đúng thêm thuật ngữ vừa bớt chèn từ

Trên 323 câu chứa 550 đơn vị tiếng Anh, cả hai phương án đều giảm CS-WER trong cả bốn chế độ giải mã. Mức giảm lớn nhất của phương án Upper FT xuất hiện khi dùng offline decoding ở FP32: từ 39,09% xuống 25,45%, giảm 13,64 điểm. Khi phải đưa ra dự đoán theo dòng âm thanh, mức giảm vẫn đạt 10,00 điểm với FP32 và 10,91 điểm với INT8. Như vậy, lợi ích quan sát trên tập này còn hiện diện khi mô hình bị giới hạn về ngữ cảnh hoặc độ chính xác số học.

| Cấu hình | Base | Full FT | Upper FT | Δ Upper FT [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Offline FP32 | 39,09 | 29,09 | 25,45 | −13,64 [−18,41, −9,38] |
| Offline INT8 | 39,45 | 26,73 | 26,55 | −12,91 [−17,25, −8,82] |
| Streaming FP32 | 41,09 | 32,00 | 31,09 | −10,00 [−15,09, −5,30] |
| Streaming INT8 | 38,55 | 28,91 | 27,64 | −10,91 [−15,87, −6,62] |

Phân rã lỗi cho biết điều gì đã thay đổi. Khi offline decoding ở FP32, cứ 100 lượt thuật ngữ xuất hiện, phương án Upper FT nhận đúng thêm khoảng sáu lượt so với bản gốc. Đồng thời, cả lỗi thay hoặc bỏ sót từ tiếng Anh và insertion ở ranh giới đều giảm. Trên 1.691 câu thuần Việt dùng để kiểm tra, WER thay đổi rất ít, từ 9,20% xuống 9,16% (CI của chênh lệch từ −0,11 đến +0,02 điểm).

| Chỉ số (%) | Base | Upper FT | Δ | 95% CI của Δ |
|---|---:|---:|---:|---|
| Term recall | 80,48 | 86,45 | +5,98 | [+3,71, +8,02] |
| CS-WER chỉ tính thay và xóa | 19,09 | 13,64 | −5,45 | [−7,60, −3,15] |
| Boundary insertion rate | 19,45 | 11,45 | −8,00 | [−11,11, −4,79] |

Tập 323 câu đã được dùng để lựa chọn mô hình. Độ lớn của cải thiện vì thế cần được kiểm tra trên nguồn khác. Trên một tập chẩn đoán gồm 72 câu tách theo nguồn, CS-WER offline FP32 bằng 74,67% ở cả bản gốc và bản Upper FT. Mẫu nhỏ này cho thấy hiệu quả trên 323 câu chưa lặp lại ở mọi nhóm phát ngôn.

### Trên lời nói đa miền, insertion giảm nhưng thuật ngữ vẫn khó nhận dạng

Trên 1.260 câu đa miền, phương án Upper FT giảm WER toàn câu từ 25,87% xuống 25,06% (chênh lệch −0,80 điểm, 95% CI từ −1,21 đến −0,43). Tuy nhiên, khi chỉ xét phần tiếng Anh, số insertion giảm từ 409 xuống 341, còn số lỗi thay và bỏ sót tăng từ 1.184 lên 1.214. Giảm được 68 insertion đủ để kéo CS-WER xuống, dù mô hình mắc thêm 30 lỗi ở chính những từ cần nhận dạng. Term recall giảm nhẹ từ 53,82% xuống 52,83%. CI của chênh lệch CS-WER bao gồm 0, nên bằng chứng về cải thiện toàn câu ở đây rõ hơn bằng chứng về cải thiện phần tiếng Anh.

| Tập (số câu) | Chỉ số (%) | Base | Full FT | Upper FT | Δ Upper FT [95% CI] |
| --- | --- | --- | --- | --- | --- |
| G0 (4.400) | WER | 17,94 | 17,60 | 17,68 | −0,26 [−0,46, −0,06] |
| C1 (1.260) | WER | 25,87 | 25,10 | 25,06 | −0,80 [−1,21, −0,43] |
| C1 (1.260) | CS-WER | 54,59 | 54,15 | 53,29 | −1,30 [−2,80, +0,14] |
| C1 (1.260) | CS-WER (S+D) | 40,58 | 41,71 | 41,60 | +1,03 [+0,00, +1,99] |
| C1 (1.260) | Term recall | 53,82 | 53,16 | 52,83 | −1,00 [−2,05, +0,00] |
| C0 (658) | WER | 18,65 | 18,74 | 18,62 | −0,03 [−0,30, +0,24] |
| C0 (658) | CS-WER | 80,57 | 81,18 | 81,48 | +0,92 [−1,39, +2,90] |
| C0 (658) | CS-WER (S+D) | 66,56 | 68,09 | 68,48 | +1,91 [+0,67, +3,33] |
| C0, tách video (270) | CS-WER | 82,35 | 80,00 | 80,94 | −1,41 [−6,28, +2,81] |
| C0, tách video (270) | CS-WER (S+D) | 68,00 | 68,94 | 69,41 | +1,41 [−0,58, +3,66] |

Tiếng Việt tổng hợp có WER giảm từ 17,94% xuống 17,60% khi full fine-tuning và xuống 17,68% khi upper-layer fine-tuning. Riêng 3.036 câu được xếp vào nhóm thuần Việt, bản Upper FT và bản gốc đều có 3,19 từ giống tiếng Anh bị chèn trên 100 câu. Ở y khoa, CS-WER của bản Upper FT tăng từ 80,57% lên 81,48% trên cả tập, nhưng giảm từ 82,35% xuống 80,94% trên 270 câu tách video. Cả hai CI đều chứa 0. Kết quả hiện có chưa xác lập được lợi ích của fine-tuning đối với thuật ngữ y khoa ở nguồn mới.

![So sánh chênh lệch lỗi và nhận đúng thuật ngữ trên hai tập](raw_materials/figures/hieu_qua_chuyen_ma.png)

*Hình 1. Thay đổi sau upper-layer fine-tuning so với VietNote gốc khi dùng offline decoding ở FP32. Mỗi điểm biểu diễn chênh lệch trên cùng các câu, đoạn ngang biểu diễn CI 95%. Development set gồm 323 câu, multi-domain test set gồm 1.260 câu.*

### Xếp hạng mô hình thay đổi theo mục tiêu nhận dạng

GipFormer có WER toàn câu thấp nhất trên tập tiếng Việt tổng hợp (15,21%). Trên tập code-switching đa miền, GipFormer vẫn đạt WER 24,66%, tốt hơn mức 25,06% của VietNote Upper FT, nhưng CS-WER lên tới 70,25%, so với 53,29% của VietNote Upper FT. Whisper large-v3 cho một ví dụ khác: WER toàn câu là 35,51% nhưng CS-WER đạt 53,91%, gần mức của VietNote Upper FT. Các con số giải thích vì sao việc chọn mô hình cho lời nói song ngữ cần xét trực tiếp phần tiếng Anh. Các hệ tham chiếu dùng cách giải mã riêng, nên thứ hạng phản ánh hiệu quả của từng hệ hoàn chỉnh. CS-WER có thể vượt 100% khi có nhiều insertion.

| Hệ thống | G0 WER | C1 WER | C1 CS-WER | C0 WER | C0 CS-WER |
| --- | --- | --- | --- | --- | --- |
| GipFormer 1.5 | 15,21 | 24,66 | 70,25 | 21,92 | 107,12 |
| VieGem-ASR | 22,27 | 34,38 | 82,39 | 21,05 | 84,54 |
| Whisper large-v3 | 27,55 | 35,51 | 53,91 | 26,25 | 88,52 |
| Qwen3-ASR-0.6B | 28,49 | 37,00 | 74,71 | — | — |
| VietNote gốc | 17,94 | 25,87 | 54,59 | 18,65 | 80,57 |
| VietNote Full FT | 17,60 | 25,10 | 54,15 | 18,74 | 81,18 |
| VietNote Upper FT | 17,68 | 25,06 | 53,29 | 18,62 | 81,48 |
| Alignment fusion | 17,46 | 24,13 | 46,61 | 18,28 | 71,08 |
| LLM correction | — | 23,87 | 46,78 | — | — |

### Hybrid cải thiện phần nào của bản chép?

Trên C1, alignment fusion đạt CS-WER thấp nhất, giảm 7,54 điểm so với chính Full FT (95% CI từ −9,64 đến −5,58). LLM correction đạt term recall cao nhất, thêm 8,36 điểm so với Full FT. Hai hệ chỉ chênh 0,17 điểm CS-WER theo điểm ước lượng; chưa có cơ sở ở đây để kết luận thứ hạng đó ổn định. Trên 323 câu development set, Whisper đơn lẻ có CS-WER 13,27%, so với 18,36% của alignment fusion và 17,27% của LLM correction. Tuy vậy, WER toàn câu của Whisper là 7,54%, cao hơn hai hệ hybrid (4,92% và 4,98%). Việc kết hợp hai bản chép có lợi nhất khi cần giữ cả ngữ cảnh tiếng Việt và thuật ngữ tiếng Anh.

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

Trên 270 câu y khoa tách video, alignment fusion giảm CS-WER từ 82,35% của Base xuống 67,53% (Δ −14,82 điểm, 95% CI từ −25,89 đến −5,77). Trên 3.036 câu G0 thuần Việt, nó lại tăng số từ giống tiếng Anh chèn thêm từ 3,19 lên 4,51 trên 100 câu. Trên tập chẩn đoán y khoa 72 câu, CS-WER của Full FT, Whisper, alignment fusion và LLM correction lần lượt là 77,33%, 72,00%, 64,00% và 82,00%. Các kết quả hybrid dùng Full FT làm đầu vào; hiện thiếu đối chứng Base + Whisper hoặc Upper FT + Whisper theo cùng quy tắc. Vì vậy mức tăng so với Base là lợi ích của cả hệ thống. Dấu gạch trong bảng biểu thị thiếu phép đo tương ứng. [Kết quả theo track](../../VIETNOTE_FULL_BENCHMARK_REPORT.md) · [So sánh hybrid ghép cặp](../../VIETNOTE_HYBRID_FUSION_VERIFICATION.md)

## 4. Khả năng khái quát trên các bộ tiếng Việt công khai

### Cải thiện lặp lại trên GigaSpeech2 ở cả hai cách giải mã

Chúng tôi đánh giá ba mô hình trên cùng 9.476 bản ghi của FLEURS tiếng Việt, VIVOS, VietMed và GigaSpeech2 tiếng Việt. Để đối chiếu với tác giả VietNote, chúng tôi dùng quy tắc đưa chữ về dạng thường, chuyển chữ số thành cách đọc và bỏ dấu câu trước khi tính syllable error rate (SyER). FLEURS và VIVOS có phần huấn luyện đã được tác giả sử dụng để xây VietNote gốc. Theo công bố của tác giả, VietMed và GigaSpeech2 là hai bộ ngoài training data của mô hình gốc. Khi gộp FLEURS và VIVOS, chúng tôi cộng số lỗi và số âm tiết của hai bộ rồi mới tính tỷ lệ.

| Bộ đánh giá | Số câu | Base | Full FT | Upper FT | Δ SyER [95% CI] |
| --- | --- | --- | --- | --- | --- |
| FLEURS vi | 857 | 5,71 | 5,76 | 5,76 | +0,05 [−0,08, +0,17] |
| VIVOS | 760 | 5,57 | 5,65 | 5,65 | +0,08 [−0,13, +0,26] |
| FLEURS + VIVOS | 1.617 | 5,68 | 5,73 | 5,73 | +0,06 |
| VietMed | 3.437 | 13,56 | 13,77 | 13,91 | +0,35 [+0,01, +0,59] |
| GigaSpeech2 vi | 4.422 | 9,67 | 9,03 | 9,10 | −0,57 [−0,66, −0,47] |

Trên 4.422 câu GigaSpeech2, full fine-tuning giảm SyER từ 9,67% xuống 9,03% khi dùng offline decoding và từ 10,65% xuống 10,10% khi dùng streaming decoding. Phương án tầng trên cũng cải thiện ở cả hai chế độ. Một phép phân tích bổ sung cho thấy độ chính xác của bản Upper FT trên 2.857 đơn vị chữ Latin có hình thức giống tiếng Anh tăng từ 35,00% lên 43,37%. Nhóm này chứa cả tên riêng và đơn vị đo, nên chỉ cung cấp dấu hiệu hỗ trợ. Độ chính xác trên thuật ngữ code-switching vẫn cần được xác nhận trên các đoạn do người chú thích.

| Bộ đánh giá | Base | Full FT | Upper FT | Δ Full FT [95% CI] | Δ Upper FT [95% CI] |
|---|---:|---:|---:|---|---|
| FLEURS vi | 6,90 | 6,88 | 6,82 | −0,02 [−0,17, +0,14] | −0,08 [−0,21, +0,08] |
| VIVOS | 6,84 | 6,81 | 7,04 | −0,03 [−0,27, +0,23] | +0,21 [0,00, +0,39] |
| FLEURS + VIVOS | 6,88 | 6,86 | 6,87 | −0,02 [−0,16, +0,12] | −0,01 [−0,13, +0,12] |
| VietMed | 13,96 | 14,15 | 14,14 | +0,19 [+0,06, +0,32] | +0,18 [−0,04, +0,35] |
| GigaSpeech2 vi | 10,65 | 10,10 | 10,21 | −0,55 [−0,66, −0,45] | −0,44 [−0,54, −0,35] |

Miền y khoa cho kết quả khác. Khi offline decoding trên VietMed, SyER của bản Upper FT tăng từ 13,56% lên 13,91% (CI của chênh lệch từ +0,01 đến +0,59 điểm). Ở chế độ streaming, mức tăng tương ứng là 0,18 điểm, với CI bao gồm 0. Trên FLEURS và VIVOS gộp, các thay đổi ở chế độ streaming đều nhỏ và CI cũng bao gồm 0. Vì vậy, kết quả GigaSpeech2 cho thấy khả năng thích nghi với tiếng nói đa chủ đề, còn dữ liệu y khoa hiện tại chưa cho thấy lợi ích tương tự.

### Hybrid và các hệ tham chiếu trên public test set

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
| LLM correction | — | — | — | — |

Ở GigaSpeech2, alignment fusion giảm WER từ 8,98% của Full FT xuống 8,33%. Độ chính xác trên các từ có hình thức giống tiếng Anh tăng từ 43,16% lên 68,08%, gần mức 70,49% của Whisper. Ở VietMed, cùng phép ghép lại làm WER tăng từ 13,77% lên 14,50%, dù độ chính xác trên nhóm từ này tăng từ 53,33% lên 61,00%. Nhóm từ được xác định tự động và có cả tên riêng. Chỉ số này khác term recall trên C1, nơi phần tiếng Anh có nhãn. [Kết quả public test và giao thức](../../VIETNOTE_HF_BENCHMARK_COMPARISON.md)

### Đối chiếu kết quả tác giả công bố

Khi chạy lại VietNote gốc ở chế độ streaming, chúng tôi thu được SyER 10,65% trên GigaSpeech2 và 6,88% trên FLEURS cùng VIVOS, trùng với số công bố đến hai chữ số thập phân. Trên VietMed, hai kết quả lần lượt là 13,96% và 13,87%. Các mức cải thiện trong nghiên cứu được tính so với bản gốc chạy trong cùng điều kiện. Trên development set code-switching riêng gồm 1.600 câu, tác giả báo cáo VietNote streaming nhận đúng 75,5% từ tiếng Anh. Do chưa có danh sách câu và reference transcript tương ứng, nghiên cứu này chưa đo được hai mô hình fine-tuning trên chính tập đó.

| Cấu hình gốc | VietMed | GigaSpeech2 vi | FLEURS + VIVOS | Tập code-switching | Từ Anh đúng (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Streaming FP32 | 13,87 | 10,65 | 6,88 | 9,62 | 75,5% |
| Offline FP32 | 13,44 | 9,67 | 5,69 | 8,64 | 76,5% |

Trên 857 câu FLEURS, chúng tôi còn đánh giá đầu ra cuối cùng sau khôi phục chữ hoa, dấu câu và cách viết số. Khi chấm cả dấu câu, WER của bản gốc là 12,43%, bản Full FT 12,45% và bản Upper FT 12,42%. Như vậy, lợi ích lớn quan sát trên tập code-switching phát triển chỉ đi kèm thay đổi rất nhỏ về độ chính xác của văn bản hoàn chỉnh trên FLEURS.

## 5. Thảo luận và kết luận

### Vì sao cùng giảm CS-WER mà khả năng nhận đúng thuật ngữ lại khác nhau?

**Điều quan sát được từ bản chép.** Trên 323 câu phát triển, upper-layer fine-tuning giảm số từ tiếng Anh bị thay sai từ 97 xuống 66, số từ bị bỏ sót tăng từ 8 lên 9, và số từ chèn quy về đoạn tiếng Anh giảm từ 110 xuống 65. Tổng cộng giảm 75 lỗi trên 550 đơn vị tiếng Anh tham chiếu, tương ứng 13,64 điểm CS-WER. Riêng số lượt thuật ngữ được nhận đúng tăng từ 404 lên 434 trong 502 lượt xuất hiện. Trên 1.260 câu đa miền, số từ bị thay sai chỉ giảm từ 1.029 xuống 1.026, số từ bị bỏ sót tăng từ 155 lên 188, trong khi số từ chèn giảm từ 409 xuống 341. Kết quả ròng là giảm 38 lỗi trên 2.918 đơn vị tiếng Anh, nhưng mất 21 lượt thuật ngữ nhận đúng (1.133 còn 1.112 trên 2.105 lượt). Số liệu giải thích trực tiếp sự khác biệt giữa hai chỉ số. Trên multi-domain test set, mô hình tiết kiệm được nhiều lỗi nhất ở những từ trước đây bị chèn thừa, trong khi thêm 33 từ thực sự được nói lại bị bỏ qua.

**Khác biệt đo được về nguồn và từ vựng.** Cả 323 câu phát triển đến từ VietSuperSpeech, cũng là một nguồn của dữ liệu fine-tuning. Multi-domain test set lấy từ bốn lĩnh vực của G-Group. Chúng tôi thực hiện phân tích bổ sung trên bản chép offline FP32, chia các lượt thuật ngữ theo việc cả cụm từ sau chuẩn hóa đã xuất hiện trong phần tiếng Anh được gắn nhãn của 4.841 câu fine-tuning hay chưa. “Đã gặp” ở đây chỉ mô tả dữ liệu fine-tuning mà chúng tôi kiểm tra được. Tỷ lệ lượt thuật ngữ đã gặp là 279/502 (55,6%) trên development set và 392/2.105 (18,6%) trên multi-domain test set.

| Tập đánh giá | Thuật ngữ trong dữ liệu fine-tuning | Số lượt | Base nhận đúng | Upper FT nhận đúng | Chênh lệch số lượt đúng |
|---|---|---:|---:|---:|---:|
| Dev | Đã gặp | 279 | 234 | 252 | +18 |
| Dev | Chưa gặp | 223 | 170 | 182 | +12 |
| Multi-domain | Đã gặp | 392 | 301 | 303 | +2 |
| Multi-domain | Chưa gặp | 1.713 | 832 | 809 | −23 |

Trên development set, mô hình tiến bộ cả với thuật ngữ đã gặp lẫn chưa gặp. Trên multi-domain test set, toàn bộ mức giảm ròng của recall tập trung ở nhóm chưa gặp, vốn chiếm hơn bốn phần năm số lượt. Ngay trong nhóm đã gặp, 18 lượt đúng tăng thêm trên 279 lượt ở development set cũng lớn hơn mức tăng 2 trên 392 ở multi-domain test set. Vì thế, riêng tỷ lệ thuật ngữ quen thuộc chưa giải thích hết khác biệt giữa hai tập. Đây là phân tích mô tả sau thí nghiệm, chưa có CI riêng cho từng nhóm.

### Khi cùng một thuật ngữ xuất hiện ở hai tập

Để so sánh trên cùng vốn từ, chúng tôi giữ những thuật ngữ có cả cụm tiếng Anh trùng nhau sau chuẩn hóa ở hai bộ tham chiếu. Có **85 thuật ngữ chung**, xuất hiện 166 lượt trên development set và 249 lượt trên multi-domain test set. Với mỗi câu, chúng tôi đếm số lần thuật ngữ xuất hiện đúng trong bản chép, tối đa bằng số lần nó xuất hiện trong tham chiếu. Vì vậy, một câu có hai lần “code” nhưng bản chép chỉ giữ một lần sẽ được tính đúng một lượt.

Khi chỉ chấm 85 thuật ngữ này, trên development set số lượt nhận đúng tăng từ 151 lên 156 (90,96% lên 93,98%; thêm 5, mất 0). Trên multi-domain test set, số lượt nhận đúng giảm từ 198 xuống 193 (79,52% xuống 77,51%; thêm 2, mất 7). Cả hai lượt được phục hồi ở multi-domain test set đều là “online”. Bảy lượt bị mất gồm hai lần “code” và mỗi từ “group”, “link”, “online”, “team”, “user” một lần. Các tỷ lệ này tính theo lượt xuất hiện; một từ xuất hiện nhiều được tính nhiều lần. [Số lượt đúng của từng mô hình cho cả 85 thuật ngữ](raw_materials/shared_term_recall.csv)

**Cùng từ, khác câu.** Bảng dưới trích liên tục từ lời tham chiếu và hai bản chép FP32 offline đã lưu. Các đoạn trích giữ cách viết của từng bản và chỉ bỏ dấu đánh nhãn tiếng Anh ở tham chiếu. Mã câu cho phép tìm lại ngữ cảnh. Đây là đối chiếu văn bản; cách phát âm và chất lượng tín hiệu của từng đoạn chưa được thẩm định bằng nghe lại.

| Tập và mã câu | Lời tham chiếu | VietNote gốc | Upper-layer fine-tuning |
|---|---|---|---|
| Dev · vss_0011254 | chuyện logistics về chuyện phân phối | chuyện logistic về chuyện phân phối | chuyện logistics về chuyện phân phối |
| Multi-domain · c1_gg_pubadmin_115162 | như thế nào logistics cho cái các khu vực | như thế nào logistics cho các cái khu vực | như thế nào logistics cho các cái khu vực |
| Dev · vss_0013705 | những dòng code đó là do các bạn | những dòng code đó là do các bạn | những dòng code đó là do các bạn |
| Multi-domain · c1_gg_tech_114552 | code đúng không thì mắc cro này là mọi người viết code để | code đúng không thì cái macro này là mọi người viết code | út đúng không thì cái macro này là mọi người viết code |
| Dev · vss_0011217 | mọi người phải mua hàng online | mọi người phải mua hàng online | mọi người phải mua hàng online |
| Multi-domain · c1_gg_edu_115157 | trên cổng online chấm niu | trên cổng on lai chấm hiu | trên cổng online chấm hu |
| Multi-domain · c1_gg_pubadmin_114002 | hưởng bảo hiểm thất nghiệp online | hưởng ô tô online | hưởng quyền thất nghiệp bao lai |

Với **logistics**, bản Upper FT sửa “logistic” thành “logistics” trong câu phát triển; ở câu đa miền cả hai mô hình đã viết đúng. Đây là khác biệt về dạng từ theo quy tắc khớp chính xác. Với **code**, cả hai bản giữ đúng “những dòng code”, nhưng trong câu đa miền có hai lần “code”, bản fine-tuning đổi lần đầu thành “út” và giữ đúng lần sau. Với **online**, ngay trong multi-domain test set có cả hai hướng: bản bản Upper FT sửa “on lai” thành “online” trong ngữ cảnh cổng trực tuyến, rồi mất từ mà bản gốc đã viết đúng trong ngữ cảnh nộp hồ sơ. Những câu này được chọn để minh họa các kiểu thay đổi; các tổng số ở trên bao gồm mọi câu đủ điều kiện.

**Phạm vi suy luận.** Chiều thay đổi của recall vẫn trái nhau giữa hai tập khi thu hẹp về cùng danh sách thuật ngữ. Thành phần từ vựng riêng của từng tập vì thế chỉ giải thích được một phần khác biệt. Mỗi tập vẫn có tần suất, người nói và ngữ cảnh riêng; phép so sánh chưa cô lập ảnh hưởng nhân quả của bất kỳ yếu tố nào trong số đó. Riêng việc đổi “online” theo hai chiều trong cùng một tập cho thấy fine-tuning không dẫn đến một cách viết cố định cho mọi lần xuất hiện của từ.

**Hai giả thuyết về nguyên nhân.** Thứ nhất, fine-tuning có thể giúp mô hình học những cách phát âm hoặc ngữ cảnh chuyển ngữ phổ biến trong VietSuperSpeech. Giả thuyết này phù hợp với việc mô hình nhận đúng thêm cả thuật ngữ chưa gặp trên development set cùng nguồn. Tuy nhiên, tập này cũng đã được dùng để chọn mô hình. Thực nghiệm hiện tại chưa tách được ảnh hưởng của nguồn ghi, thành phần thuật ngữ và việc chọn mô hình theo điểm phát triển. Thứ hai, với tín hiệu tiếng Anh khó nhận diện ở miền mới, mô hình sau fine-tuning có thể ít đưa từ vào bản chép hơn. Việc đồng thời giảm 68 từ chèn và tăng 33 từ bỏ sót trên multi-domain test set phù hợp với cách giải thích đó. Các số đếm sau giải mã chưa cho biết thay đổi nằm ở acoustic representation hay ở bước lựa chọn chuỗi từ. Để phân biệt hai giả thuyết, cần kiểm soát tần suất và điều kiện thu khi so sánh cùng thuật ngữ, nghe lại các câu đổi kết quả và kiểm tra xác suất phát từ trên chính những đoạn âm thanh có kết quả thay đổi.

### Mức cải thiện nhỏ trên các bộ test gốc có phải do lỗi đo?

**Kiểm tra phép đo.** Chúng tôi đọc lại bản chép đã lưu của ba mô hình trên cùng 9.476 câu thuộc bốn bộ công khai. Sau khi chuẩn hóa bằng quy tắc VietNote 1.3, chúng tôi tính lại edit distance trên chuỗi âm tiết bằng một phép tính độc lập với hàm chấm gốc. Số lỗi và mẫu số khớp ở cả 24 tổ hợp (ba mô hình, bốn bộ và hai chế độ FP32). Với các lượt streaming, chúng tôi còn đối chiếu danh sách câu, dấu kiểm toàn vẹn của bản chép và các tệp mô hình. Ba encoder có trọng số khác nhau. Bản gốc đo lại khớp mức công bố sau làm tròn trên GigaSpeech2 và FLEURS + VIVOS ở chế độ streaming. Trên VietMed vẫn còn chênh 0,09 điểm so với công bố. Những kiểm tra này chưa cho thấy lỗi tính SyER hoặc việc dùng nhầm cùng bộ trọng số cho ba lượt streaming. Chúng xác nhận các điểm số từ đầu ra đã lưu; việc kiểm tra toàn bộ đường suy luận từ âm thanh cần một phép thử riêng.

**Ý nghĩa của mức thay đổi.** Trên FLEURS + VIVOS, nhận xét rằng lợi ích rất nhỏ là xác đáng. Ở chế độ streaming, bản Upper FT đạt 6,87% so với 6,88% của bản gốc (95% CI của chênh lệch từ −0,13 đến +0,12 điểm). Trên GigaSpeech2, bản Full FT giảm từ 10,65% xuống 10,10%, tương ứng khoảng 5,1% số lỗi ban đầu; cả hai cách fine-tuning đều giảm lỗi ở cả hai chế độ. Trên VietMed, bản Upper FT lại tăng lỗi offline từ 13,56% lên 13,91%. Mức thay đổi phụ thuộc miền. Ngoài ra, SyER tính trên mọi âm tiết nên một thuật ngữ được phục hồi chỉ đóng góp theo số âm tiết của nó trong cả tập. Khả năng hiệu ứng code-switching bị pha loãng trong điểm toàn câu là một giả thuyết hợp lý; muốn định lượng cần nhãn code-switching trên các bộ công khai. Riêng tập code-switching của tác giả VietNote vẫn thiếu danh sách câu và tham chiếu cần thiết để so trực tiếp trước và sau fine-tuning.

### Khi nào hybrid thay đổi kết luận?

Trên C1, Full FT đơn lẻ giảm WER toàn câu nhưng có term recall thấp hơn Base. Sau khi thêm Whisper, cả hai hệ fusion đều vượt Base về term recall. Điều này ủng hộ việc kết hợp các bản chép có lỗi khác nhau. Lợi ích có hai giới hạn thực nghiệm: có thêm lượt suy luận Whisper và rủi ro đưa từ mới vào câu thuần Việt; riêng LLM correction còn cần thêm một lời gọi mô hình khi hai bản chép bất đồng. Chưa có số đo latency đầu-cuối ghép cặp đủ để xếp hạng chi phí giữa hai hybrid.

### Giới hạn và bước kiểm tra tiếp theo

Hai cách fine-tuning cũng phục vụ các mục tiêu khác nhau. Trong số ba mô hình VietNote, phương án Upper FT đạt CS-WER thấp nhất trên development set ở cả bốn chế độ, còn phương án Full FT đạt SyER thấp nhất trên GigaSpeech2 ở cả hai chế độ FP32. Sự khác biệt phù hợp với giả thuyết rằng phạm vi cập nhật tham số ảnh hưởng đến khả năng thích nghi theo miền. Thí nghiệm mới dùng một lần khởi tạo ngẫu nhiên cho quá trình fine-tuning. CI mô tả biến động theo mẫu đánh giá, chưa bao quát biến động giữa các lần huấn luyện hay tác động của quá trình chọn mô hình. Với multi-domain test set thiếu thông tin người nói, việc lấy mẫu lại theo câu còn có thể đánh giá thấp độ bất định.

Một phép kiểm tiếp theo là cố định mô hình sau giai đoạn phát triển, rồi đánh giá một lần trên tập code-switching mới, tách theo cả người nói và nguồn ghi. Khi báo riêng tỷ lệ thuật ngữ nhận đúng và insertion, phép kiểm đó sẽ xác định được liệu mô hình thực sự khôi phục thêm thuật ngữ ở miền mới hay chủ yếu tạo bản chép ít từ thừa hơn.

## Phụ lục. Kết quả chi tiết và nguồn đối chiếu

### Chất lượng tiếng Việt theo nguồn

Trong tập tiếng Việt tổng hợp, bản Upper FT giảm WER ở nhóm công nghệ và giáo dục, với CI nằm dưới 0 cho cả hai nhóm. Ở nhóm tài chính, WER tăng nhẹ và CI bao gồm 0. Vì các miền đóng góp số câu khác nhau, mức thay đổi trung bình trên toàn tập cần được đọc cùng kết quả từng nguồn.

| Bộ đánh giá | Số câu | Base | Full FT | Upper FT | Δ WER [95% CI] |
| --- | --- | --- | --- | --- | --- |
| VIVOS | 760 | 5,54 | 5,61 | 5,61 | +0,06 [−0,14, +0,24] |
| Common Voice vi 27 | 1.593 | 8,78 | 8,30 | 8,63 | −0,15 [−0,37, +0,06] |
| Công nghệ | 508 | 26,38 | 25,82 | 25,60 | −0,78 [−1,37, −0,15] |
| Giáo dục | 495 | 26,19 | 25,48 | 25,48 | −0,71 [−1,38, −0,05] |
| Tài chính | 529 | 26,65 | 27,04 | 26,92 | +0,27 [−0,26, +0,86] |
| Hành chính công | 515 | 26,13 | 25,36 | 25,62 | −0,51 [−1,20, +0,20] |

### Ảnh hưởng của quy tắc chấm

Bảng dưới dùng quy tắc chuẩn hóa tiếng Việt của GIPBench. Mỗi ô mô hình lần lượt cho word error rate (WER) và character error rate (CER). Cả hai phép đo đều giảm trên GigaSpeech2 và tăng trên VietMed sau khi upper-layer fine-tuning, cùng chiều với kết quả dùng quy tắc chấm âm tiết của VietNote.

| Bộ đánh giá | Số câu | Base | Full FT | Upper FT | Δ WER [95% CI] |
| --- | --- | --- | --- | --- | --- |
| FLEURS vi | 857 | 5,56 / 3,23 | 5,67 / 3,24 | 5,65 / 3,26 | +0,09 [−0,02, +0,20] |
| VIVOS | 760 | 5,54 / 2,78 | 5,61 / 2,69 | 5,61 / 2,72 | +0,06 [−0,14, +0,24] |
| VietMed | 3.437 | 13,56 / 10,88 | 13,77 / 11,22 | 13,91 / 11,39 | +0,35 [+0,01, +0,59] |
| GigaSpeech2 vi | 4.422 | 9,62 / 5,67 | 8,98 / 5,34 | 9,05 / 5,41 | −0,57 [−0,66, −0,47] |

Khi giữ nguyên chữ hoa, chữ số và dấu câu trong tham chiếu FLEURS, một bản chép có thể sai về cách trình bày dù mô hình nhận dạng đúng âm tiết. Bảng sau tách ảnh hưởng của cách chấm đó.

| Mô hình | WER đầy đủ (%) | WER bỏ dấu câu (%) | SyER (%) |
| --- | --- | --- | --- |
| VietNote gốc | 12,43 | 9,33 | 5,71 |
| Full FT | 12,45 | 9,39 | 5,76 |
| Upper FT | 12,42 | 9,34 | 5,76 |

### Ablation và checkpoint selection

VE01 phối nhiều tiếng Anh đơn ngữ và ít câu code-switching thật. VE02A dùng hỗn hợp 4,85 giờ có thể xử lý trên Kaggle. Cả hai đều tăng WER tiếng Việt trên 300 câu retention. VE03-B chỉ cập nhật decoder và joiner. VE04-A lọc nhãn của VietSuperSpeech rồi tăng trọng số thuật ngữ hiếm hoặc dễ nhầm; VE04-B bổ sung L2-ARCTIC. Model soup kết hợp ba bộ trọng số đã qua WiSE-FT theo tỷ lệ 40% Upper FT, 30% VE04-B và 30% Full FT. CS-WER và term recall trong bảng tính trên 323 câu development, còn số insertion tính trên 300 câu thuần Việt. Hai decoder có điểm Base khác nhau. Bảng kèm liệt kê từng epoch, checkpoint averaging và hệ số WiSE-FT đã chấm ở các vòng screening. [Chi tiết từng cấu hình](raw_materials/ft_screening.csv) · [Giao thức và ablation](../../VIETNOTE_CS_FT_RESULTS.md)

| Phương án | Decoder | CS-WER | Term recall | Chèn / 100 câu VI |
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

Các pilot VietNote còn khảo sát learning rate (0,0045 và 0,0015) và giới hạn thời lượng (20 và 45 giây). Data replay, pseudo-label filtering và teacher agreement tham gia khâu chuẩn bị dữ liệu; các nhánh mining, distillation và TTS có mức hoàn thiện khác nhau. Các kết quả hiện có chưa tách được đóng góp độc lập của từng kỹ thuật đó vào CS-WER. [Kiểm kê phương pháp và pilot](../../VIETNOTE_DATA_AND_STRATEGY_AUDIT.md)

### Các thí nghiệm GipFormer ở giai đoạn trước

Trước benchmark G0/C0/C1, dự án đã thử GipFormer với greedy search, beam search, hotword biasing ở nhiều mức, pilot fine-tuning A4, partial-encoder fine-tuning E3 và kết hợp fine-tuning với hotwords. Trên held-out riêng gồm 1.000 câu, CS-WER lần lượt là 83,28% với greedy, 81,64% với beam và 80,98% với hotwords. Mức giảm 0,66 điểm của hotwords so với beam có 95% CI từ −1,79 đến +3,41 điểm khi biểu diễn theo chiều cải thiện. Các chẩn đoán tiếp theo khảo sát global và conditional blank penalty, event replay, joiner units, trigger và static joiner edits. Conditional blank penalty khôi phục tối đa 4/85 near misses; static edit không đạt tiêu chí đã đăng ký trên cả hai fold. Leaderboard lịch sử giữ riêng B1–B5, cùng chỉ số của từng cấu hình. [Leaderboard B1–B5](../../../results/golden/check_8ad0f9b/leaderboard/leaderboard.csv) · [Held-out decoding](../../final_acceptance.md) · [Conditional blank penalty](../../phase3c_conditional_blank.md) · [Event replay](../../phase4_event_replay.md) · [Joiner trigger](../../phase5_joiner_trigger.md) · [Static edit](../../phase6_joiner_null_edit.md)

Ở nhánh VieGem-ASR, chẩn đoán đệm 0,3 giây im lặng ở hai đầu clip giảm WER trên các nguồn G-Group khoảng 0,3–1,7 điểm. Repo cũng có cấu hình beam search, KenLM và oracle hotwords. Oracle hotwords có thông tin từ vựng riêng; bảng open-vocabulary dùng các lượt chấm cùng điều kiện thông tin. [Báo cáo decoding và giới hạn](../../general_asr_progress_vi.md)

### Toàn bộ hệ tham chiếu trong model card VietNote

Tác giả VietNote chấm các hệ sau trên cùng bộ chuẩn hóa upstream. Cột CS dev là SyER, còn English words là tỷ lệ từ tiếng Anh đúng. Bảng thứ hai dùng 400 câu CS và 400 câu FLEURS + VIVOS, được lấy mẫu riêng cho phép so với API. Các điểm upstream có phạm vi khác với kết quả GIPBench của bài này. [Model card VietNote](https://huggingface.co/Kaisye/VietNote-Zipformer-78M-Streaming#evaluation)

| Hệ công bố | VietMed | GigaSpeech2 | FLEURS + VIVOS | CS dev | English words |
| --- | --- | --- | --- | --- | --- |
| VietNote 78M streaming | 13,87 | 10,65 | 6,88 | 9,62 | 75,5 |
| hynt Zipformer 30M streaming | 14,30 | 8,87 | 7,73 | 12,58 | 24,7 |
| Moonshine streaming tiny vi | 19,74 | 14,38 | 10,50 | 22,10 | 20,8 |
| hynt Zipformer 150M | 11,90 | 7,20 | 5,14 | 10,81 | 35,5 |
| hynt Zipformer 30M | 12,93 | 7,40 | 6,06 | 11,01 | 28,9 |
| viet-asr (dangvansam) int8 | 17,33 | 14,71 | 15,21 | 16,52 | 5,0 |
| VietASR Zipformer 70k h | 14,19 | 6,75 | 7,50 | 13,22 | 14,3 |
| PhoWhisper large | 16,74 | – | 6,03 | 16,31 | 30,8 |
| Whisper large-v3 | 36,64 | – | 8,08 | 15,21 | 67,8 |

| Hệ trên subset | CS dev SyER | English words | FLEURS + VIVOS SyER |
| --- | --- | --- | --- |
| VietNote 78M offline | 8,40 | 77,3 | 5,32 |
| Gemini 4 Argon | 8,62 | 87,7 | 2,61 |
| VietNote 78M streaming | 9,54 | 75,6 | 6,45 |
| Soniox | 10,32 | 78,4 | 4,04 |
| GPT-audio | 11,67 | 79,1 | 7,24 |
| Whisper large-v3 | 15,03 | 66,7 | 7,99 |
| GPT-audio-mini | 15,15 | 71,4 | 8,47 |
| Gemini 3.8 Flash (low reasoning) | 16,51 | 81,1 | 12,02 |
| PhoWhisper large | 17,58 | 28,4 | 5,66 |

Trên 857 câu FLEURS chấm finished text, tác giả cũng báo cáo Soniox 10,09%, VietNote offline với ITN và punctuation 12,42%, VietNote streaming với cùng pipeline 13,55%, Whisper large-v3 15,05%, PhoWhisper 20,57%, viet-asr 86M 21,08% và hynt 30M streaming 24,61%. Bài chấm này tính cả casing, punctuation và digits.

### Hồ sơ thí nghiệm

Tập đánh giá, quy tắc chú thích và công thức tính lỗi được mô tả trong [hồ sơ dữ liệu GIPBench](../../../docs/datasheet_bench_v1.md) và [giao thức đánh giá](../../../docs/benchmark_protocol_v1.md). Thành phần ngữ liệu và các quyết định lọc nhãn được lưu trong [kiểm kê training data](../../VIETNOTE_DATA_FOUNDATION_REPORT.md).

Số liệu trên development set có thể đối chiếu theo từng phương án trong [kết quả full fine-tuning](../../../data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/confirm_report.json) và [kết quả upper-layer fine-tuning](../../../data/work/vietnote/runs/ve03a_wise065/confirm/confirm_report.json). Các phép đo mở rộng có trong [bảng điểm và thông tin tái lập](raw_materials/benchmark_results.json), [kết quả streaming decoding](../../../data/work/vietnote/benchmarks/hf_streaming_fp32/summary.json) và [bảng so sánh các hệ tham chiếu](../../VIETNOTE_FULL_BENCHMARK_REPORT.md).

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


