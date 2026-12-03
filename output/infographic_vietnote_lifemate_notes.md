# Lời trình bày · Infographic VietNote × LifeMate

Tổng thời lượng khoảng 12 phút: 10 phút cho infographic và 2–3 phút demo. Mỗi khối gồm: ý chính, câu nói mẫu, số cần đọc to, điều cần nói kèm, và câu chuyển ý.

Số trong file này đã được đối chiếu với `Zip_Final_Report`, `GIPBench_LifeMate_Tong_Hop_Report` và `reports/`. Dòng nào ghi "theo infographic" là số chưa tìm được nguồn để đối chiếu. Khối EDA dùng thêm `lifemate/docs/research/e2e-gap-analysis/asr-generalization.md` (số LifeMate) và một số chỉ số tính lại từ manifest (ghi rõ trong khối).

---

## Sửa hoặc nói khác trước khi trình bày

| Chỗ trên infographic | Báo cáo ghi | Khi nói |
|---|---|---|
| Khối 02, cơ chế 3: "GigaSpeech2: **CS-WER tăng** +8,37 (35,00→43,37%)" | **Độ chính xác** trên 2.857 token Latin tăng từ 35,00% lên 43,37% (+8,37, CI [+7,05; +9,79]). Đây là cải thiện. | "Trên từ tiếng Anh phổ thông ở GigaSpeech2, độ chính xác tăng 8 điểm." |
| KPI 3 và Biểu đồ 4: ASR → Oracle **+5,72**, LLM "gấp **3,5×**" | Bảng 4 trong báo cáo tổng hợp: GipFormer FT → bản chép chuẩn là **+5,39** [0,61; 9,94], dùng agent GPT-4.1-mini. Phép đổi agent +19,84 dùng GPT-4o-mini. | Đọc +5,39. Vì hai phép thử dùng agent khác nhau, nói "lớn hơn nhiều", không nói "gấp 3,5 lần". Nếu +5,72 lấy từ REPORT.md của LifeMate thì kiểm lại nguồn đó. |
| Biểu đồ 5: "+5,85 · Gipformer FT → trộn WiSE-FT α=0,5" | +5,85 là GipFormer **gốc → FT**, dùng agent GPT-4.1-mini (47,82 → 53,67). | Nói "fine-tune GipFormer +5,85". Không gán con số này cho α=0,5. |
| KPI 4: "52,07 ★ Public tốt nhất" | Đây là điểm public **do người dùng tự báo**, cấu hình GipFormer FT + **agent API**. Số 16,53 là cấu hình local đời trước. Gói Docker 16/11 chưa có điểm xác minh. | Xem mục 03. Không nói 52,07 là điểm của hệ offline đã nộp. |
| Biểu đồ 2 đặt 9 hệ chung một "vùng tối ưu" | Luật L8: báo hệ một model và hệ hybrid riêng, không xếp hạng chung. | Nói rõ: hai chấm hybrid cần thêm Whisper large-v3 chạy GPU, và một chấm còn gọi thêm GPT-4o-mini (API đám mây). |
| Biểu đồ 1: "D +33"; Insight 01: "+30" | Cả hai đúng: lỗi thay (S) giảm 3, lỗi xoá (D) tăng 33, nên S+D tăng 30. | Chỉ nói một số: "lỗi thay và xoá tăng 30". |
| Cơ chế 2: "**do** khác chuẩn gán nhãn trên 339/658 câu" | Báo cáo gọi đây là **giả thuyết có thể kiểm tra**. 339/658 là mức chênh nhãn trên tập test. | Nói "giả thuyết của chúng tôi là…". |

---

## Mở đầu và khối 01 · Bản đồ tổng quan (≈1,5 phút)

**Ý chính:** Cùng một câu hỏi được đo ở hai tầng. Câu hỏi là: khi người Việt chêm tiếng Anh, hệ thống có giữ đúng từ đó không? Tầng thứ nhất là ASR chép lời (VietNote trên GIPBench). Tầng thứ hai là agent thực thi lệnh (LifeMate).

> "Trong một câu nói chêm tiếng Anh, chính từ tiếng Anh mới mang thông tin: tên ứng dụng, thuật ngữ, tên sản phẩm. Chúng tôi đo việc giữ đúng những từ này ở hai tầng: chép lời và thực thi lệnh."

**Giới thiệu 4 thẻ KPI theo thứ tự, mỗi thẻ một câu:**
1. **−13,64 và −1,30:** "Fine-tune giảm CS-WER mạnh trên Dev, nhưng sang dữ liệu miền khác thì gần như đứng yên." Đây là câu dẫn cho khối 02.
2. **46,61 / 61,52:** "Hybrid có kết quả tốt nhất trên thuật ngữ, nhưng cần thêm Whisper chạy GPU và một LLM."
3. **+19,84:** "Ở LifeMate, đổi agent mạnh hơn cải thiện nhiều hơn hẳn so với làm ASR hoàn hảo." Đọc +5,39, không đọc +5,72.
4. **52,07:** chỉ nói "điểm phát triển, dùng agent API", rồi chuyển ý.

**Chuyển ý:** "Trước khi xem kết quả, xem dữ liệu đã: dữ liệu train, Dev và C1 khác nhau thế nào."

---

## Khối EDA · Dữ liệu train, Dev và C1 (≈1 phút)

**Ý chính:** Dev giống dữ liệu train, còn C1 thì không, cả về thời lượng câu, mật độ tiếng Anh, domain lẫn độ phủ thuật ngữ. Vì vậy kết quả trên Dev không dự báo được C1.

> "Dữ liệu fine-tune gồm 10 giờ: 4 giờ code-switch, 2 giờ hội thoại, 4 giờ đọc. Một nửa số giờ code-switch là y khoa từ ViMedCSS. Dev lấy từ cùng nguồn VietSuperSpeech với train, câu dài khoảng 13 giây và tiếng Anh chỉ chiếm 3% số token. C1 thì câu ngắn khoảng 3,5 giây, tiếng Anh chiếm gần 19% số token, và thuộc bốn domain công nghệ, giáo dục, tài chính, hành chính công. Bốn domain này chỉ chiếm chưa tới 4% số giờ code-switch khi train."

| Đọc to | Số |
|---|---|
| Thành phần train (E1) | 10,00 h = 4,00 CS + 2,00 hội thoại + 4,00 đọc; ViMedCSS 1,98 / 4,00 h CS |
| Thời lượng trung vị (E2) | Dev 13,3 s · C1 3,5 s (85,8% câu dưới 5 s) |
| Domain (E3) | 4 domain của C1 = 3,8% giờ CS train (42 câu); y khoa 49,8% |
| Độ phủ thuật ngữ (E4) | Đã gặp khi train: Dev 55,6% · C1 18,6% |

**Cần nói kèm:**
- Dev 100% nằm trong dải 10–20 s là do cách dựng tập, không phải đặc điểm của nguồn.
- Nhãn domain của VSS là suy luận tự động; 82% câu VSS train là "chưa phân loại". Nói "chưa tới 4%", không nói như một con số đo chính xác.
- Mật độ tiếng Anh, tỷ trọng domain, thời lượng và số thuật ngữ xuất hiện một lần là số tính lại từ manifest, không có trong báo cáo. Thời lượng C0 trong manifest làm tròn theo giây.
- Recall theo nhóm đã gặp / chưa gặp (E4) là lát cắt sau thí nghiệm, chưa có CI.

**LifeMate (E5, E6), nói một câu nếu còn thời gian:** "Ở LifeMate, public test giống train về âm học (thời lượng, SNR) nhưng có 11 app chưa từng xuất hiện trong train, và 64,7% mẫu public cài ít nhất một app mới. Ở nhóm này, tỷ lệ từ lạ cao gấp 2,4 lần."

**Giữ tổng thời lượng 12 phút:** ở khối 02, cơ chế 1 (độ phủ từ vựng) chỉ cần chỉ lại Biểu đồ E4, không đọc lại số.

**Chuyển ý:** "Với dữ liệu như vậy, bắt đầu với con số gây hiểu lầm nhất: CS-WER."

---

## Khối 02 · VietNote trên GIPBench (≈4 phút)

### Biểu đồ 1: CS-WER giảm nhưng recall thuật ngữ không tăng

**Ý chính:** Trên C1, CS-WER giảm vì mô hình chèn ít từ thừa hơn, không phải vì nhận đúng thêm thuật ngữ.

> "Trên Dev, Upper FT giảm CS-WER từ 39 xuống 25 và nâng recall thuật ngữ từ 80 lên 86. Trên 1.260 câu C1 thuộc bốn miền khác, CS-WER chỉ giảm 1,3 điểm. Phần giảm này đến từ 68 lỗi chèn ít hơn, trong khi lỗi thay và xoá lại tăng 30, và số thuật ngữ nhận đúng giảm từ 1.133 xuống 1.112."

| Đọc to | Số |
|---|---|
| Dev CS-WER | 39,09 → 25,45 (−13,64) |
| Dev recall | 80,48 → 86,45 |
| C1 CS-WER | 54,59 → 53,29 (−1,30, CI [−2,80; +0,14]) |
| C1 recall | 53,82 → 52,83 (−1,00, CI [−2,05; 0,00]) |
| C1 lỗi chèn / lỗi thay + xoá | 409 → 341 / 1.184 → 1.214 |

**Cần nói kèm:** Cả hai khoảng tin cậy chạm hoặc chứa 0. Hãy nói "**không cải thiện rõ** trên thuật ngữ", đừng nói "tệ đi". Phần cải thiện rõ trên C1 là WER toàn câu: 25,87 → 25,06, CI [−1,21; −0,43].

> "Bài học về đo đạc: nếu chỉ nhìn CS-WER gộp, ta sẽ tưởng mô hình đã học thêm thuật ngữ. Vì vậy chúng tôi luôn báo tách lỗi chèn, lỗi thay và xoá, và recall."

### Ba cơ chế gây lệch miền

1. **Độ phủ từ vựng** (cơ chế quan trọng nhất). Lượt thuật ngữ đã xuất hiện trong dữ liệu fine-tune chiếm 55,6% trên Dev (279/502) nhưng chỉ 18,6% trên C1 (392/2.105).
   > "Dev gần với dữ liệu train, C1 thì không. Ngay cả trên 85 thuật ngữ có mặt ở cả hai tập, recall trên Dev tăng từ 91 lên 94%, còn trên C1 lại giảm từ 79,5 xuống 77,5%."
   - Ví dụ nếu được hỏi: 7 lượt bị mất gồm "code" ×2, "group", "link", "online", "team", "user".
2. **Y khoa (ViMedCSS).** ViMedCSS chiếm khoảng một nửa số giờ code-switch khi train (1,98/4,00 giờ). Dù vậy, CS-WER (S+D) trên C0 tăng 1,91 điểm, CI [+0,67; +3,33], và SyER trên VietMed tăng 0,35 điểm. Đây là khối duy nhất có CI nằm hẳn trên 0.
   > "Giả thuyết của chúng tôi là quy ước gán nhãn: nhãn gốc ViMedCSS và nhãn GIPBench khác nhau ở 339/658 câu C0. Giả thuyết này chưa được kiểm chứng."
3. **GigaSpeech2.** Độ chính xác trên token Latin tăng 35,00 → 43,37%.
   > "Với từ tiếng Anh phổ thông, mô hình có tiến bộ. Với thuật ngữ chuyên ngành hẹp thì không. Hai bộ này đo hai loại từ vựng khác nhau."

**Công thức fine-tune** (nói nhanh, chỉ vào thẻ trên infographic): Upper FT cập nhật 59,29 triệu tham số và khoá 18,39 triệu (embedding và encoder 0–2). Dữ liệu 4.841 câu, 3 epoch, 2.698 bước trên RTX 3050 4 GiB. Sau đó trộn WiSE-FT: 0,65 × FT + 0,35 × Base.

### Biểu đồ 2 và hybrid

**Ý chính:** Các hệ một model đều dừng quanh 53–55% CS-WER. Muốn vượt mức đó phải dùng hybrid, và hybrid có giá phải trả.

> "Trong nhóm một model, VietNote ba phiên bản và Whisper large-v3 đều quanh 53–55% CS-WER. GipFormer có WER toàn câu tốt nhất, nhưng CS-WER 70%, và GipFormer có thể đã thấy dữ liệu G-Group khi pretrain. Hai chấm ở góc trên là **một nhóm khác**: VietNote ghép với Whisper large-v3 trên GPU."

- **Ghép đoạn (align splice):** C1 CS-WER 46,61%, recall 58,76%. So với VietNote gốc: −7,98 điểm, CI [−10,38; −5,66], có ý nghĩa. Trên 270 câu y khoa từ video chưa gặp: 82,35 → 67,53.
- **Hiệu đính bằng LLM (GPT-4o-mini):** recall 61,52%, cao nhất, nhưng cần gọi API.
- **Giá phải trả**, cần nói ra:
  > "Trên 3.036 câu thuần Việt, số token kiểu tiếng Anh bị chèn nhầm tăng từ 3,19 lên 4,51 trên 100 câu. Trên VietMed (audio 8 kHz), WER tăng từ 13,77 lên 14,50 vì Whisper kém ở audio băng hẹp."
- **Giới hạn:** cả hai hệ hybrid dùng ve02 (Full FT) cho lượt nhận dạng đầu. Chưa có đối chứng Base + Whisper hoặc Upper FT + Whisper, nên −7,98 là lợi ích của **cả hệ thống**.

**Chuyển ý sang demo:** "Bây giờ nghe vài câu thật để thấy các con số này trông như thế nào."

---

## Chen demo (≈2–3 phút) · mục "Câu mẫu code-switch"

Mở trang ở **câu 2**, không mở câu 1 vì nhãn câu 1 còn nghi ngờ (xem bên dưới). Bấm nghe trước, rồi chỉ vào chỗ tô xanh và gạch đỏ. Thứ tự đề xuất: 2 → 6 → 7 → 10. Câu 4, 5, 3 để dự phòng.

| Câu | Nghe gì | Chỉ vào đâu | Câu nói |
|---|---|---|---|
| **2** · Giáo dục | "…trang web studentaid gov…" | VietNote gốc, ve02 và ve03a chép thành "student a **dog gulf**" / "student a **dark gulf**"; hybrid ra "studentaid gov" (4/4) | "Tên miền là từ ngoài vốn từ (OOV) điển hình. Model nhỏ nghe thành chuỗi từ tiếng Anh gần âm; Whisper biết tên này nên hybrid sửa được." |
| **6** · Công nghệ | "backend … api response" | Mọi VietNote đúng 3/3; Whisper ra "**Respond**"; hybrid v1 chép theo Whisper "respond" (2/3); hybrid v2 giữ "response" (3/3) | "Hybrid không phải lúc nào cũng tốt hơn. Whisper sai thì hybrid v1 sai theo. Bản v2 thêm cổng độ tin cậy để tránh lỗi này." |
| **7** · Hành chính | "bản đồ google maps…" | VietNote gốc "**gu gồ mác**" → ve02/ve03a "google **mác**" → hybrid "google maps". Từ "wrap": không hệ nào chép ra, đa số chép "ráp" (ve03a chép "rác") | "Fine-tune và hybrid cải thiện từng nấc. Còn 'wrap' thì không hệ nào chép ra, đa số nghe thành 'ráp'. Có thể người nói dùng từ tiếng Việt 'ráp', tức là nhãn cũng có chỗ tranh cãi." |
| **10** · Y khoa | "Mucormycosis … Mucorales" | Mọi hệ 0/2. Hybrid ra "mucomicosis", rất gần nhưng vẫn tính trượt | "Thuật ngữ y khoa hiếm vẫn là điểm mù của mọi hệ. Phép chấm khớp nguyên từ, nên gần đúng vẫn bị tính là sai." |
| 4 · Tài chính | "dogecoin, bitcoin, elon musk" | Gốc "doge coin **pi coin**" (1/3) → FT "bitcoin" (2/3) → hybrid 3/3 | Ví dụ ba nấc giống câu 7. |
| 5 · Công nghệ | "body can, comfort can, ecu" | VietNote "body **ken** và **combo kèn**"; hybrid sửa được "comfort can" nhưng chưa sửa "body can" | VietNote Việt hoá âm tiếng Anh. |
| 3 · Tài chính | "bollinger band, rsi" | VietNote ra "**polysaccharide**"; chỉ GipFormer đúng 2/2; hybrid v1 lấy "rfi" của Whisper nên 0/2 | Đừng đổ lỗi cho fine-tune hay ViMedCSS: bản gốc cũng ra "polysaccharide". |

**Lưu ý khi demo:**
- Router R2 có kết quả trùng hybrid v2 ở cả 10 câu, vì router chọn nhánh hybrid cho tất cả. Đừng giới thiệu nó như một kết quả riêng.
- Hybrid v2 và Router **chưa có số trên toàn bộ test**; sẽ chấm ở lượt đánh giá cuối (06/12). Trên demo chỉ dùng chúng làm minh hoạ.
- Câu 1 (nhãn ghi "sparkon", Whisper chép "Spark.org"), câu 8 (bị cắt ở "…giữa asean và") và câu 10 (Whisper chèn chữ "khăn." ở đầu): nghe trước buổi trình bày. Chỉ dùng câu 10 nếu nghe thấy ổn.
- Bảng số cuối trang demo khớp với infographic: base 54,59, ve02 54,15, ve03a 53,29, hybrid v1 46,61 / 58,76.

---

## Khối 03 · LifeMate (≈2,5 phút)

**Ý chính:** Khi đo đến tầng tác vụ, nút thắt lớn nhất là agent, không phải ASR.

**Kiến trúc** (nói một câu): "Pipeline A chép lời bằng GipFormer, pipeline B là agent LLM gọi công cụ, mỗi mẫu có một môi trường công cụ riêng. Ràng buộc: dưới 6 tỷ tham số, tối đa 30 giây mỗi mẫu, chạy hoàn toàn offline."

**Biểu đồ 3, WiSE-FT α=0,5:**
> "Fine-tune GipFormer hoàn toàn hạ WER trong miền từ 17,00 xuống 8,74%, nhưng WER ngoài miền tăng 2,67 điểm trên FLEURS và 3,20 điểm trên VietMed. Trộn 50% trọng số giữ khoảng 84% mức giảm trong miền (10,09%), còn mức tăng ngoài miền chỉ 0,25 và 0,36 điểm."
- Đây là sợi chỉ chung với VietNote: VietNote cũng dùng WiSE-FT, với hệ số 0,65.
- Cần nói kèm: bản α=0,5 chưa có phép đo ghép cặp ở cấp tác vụ với Qwen chạy local.

**Biểu đồ 4, R-GAP:**
> "Giữ nguyên bản chép, chỉ đổi agent từ Qwen3-4B sang GPT-4o-mini, điểm tăng 19,84, từ 33,83 lên 53,67. Thay bản chép của ASR bằng bản chép chuẩn chỉ tăng 5,39. Lỗi số một của Qwen3-4B là đọc xong rồi dừng, không ghi: 44 trên 300 mẫu, dù 33 mẫu trong số đó đã đọc được dữ liệu. Model cũng chỉ hỏi lại đúng 15 trên 41 trường hợp cần hỏi."
- Cần nói kèm: hai phép thử dùng agent khác nhau (GPT-4o-mini và GPT-4.1-mini), và đều chấm trên 300 mẫu dev đã dùng nhiều lần khi phát triển.

**Điểm số** (nói chính xác):
> "Điểm public cao nhất ghi nhận là 52,07, với cấu hình GipFormer fine-tune và agent gọi API. Đây là số dùng khi phát triển, không phải cấu hình offline. Gói Docker nộp ngày 16/11 gồm GipFormer 1.5 gốc và Qwen3-4B BF16, khoảng 4,09 tỷ tham số, chạy offline. Gói này chưa có điểm xác minh. Việc chạy end-to-end trên GPU và giới hạn 30 giây mỗi mẫu cũng chưa được kiểm trên image cuối."

**Biểu đồ 5, kỷ luật ablation** (theo infographic, nói lướt): "Giữ 8 thay đổi, loại 11 thay đổi, chỉ giữ khi kiểm nội bộ cho kết quả dương." Có thể đọc B-27 +5,94 [2,11; 10,00] vì số này có trong báo cáo.

**Chuyển ý:** "Gom lại thành ba bài học."

---

## Khối 04 · 6 insight và kết (≈1 phút)

Không đọc hết 6 thẻ. Chọn ba ý:
1. **Đo đạc:** "CS-WER gộp có thể gây hiểu lầm. Hãy báo tách lỗi chèn, lỗi thay và xoá, và recall, trên dữ liệu khác nguồn phát triển." (Insight 01)
2. **Dữ liệu:** "Độ phủ từ vựng quan trọng hơn số giờ train: 55,6% so với 18,6%." (Insight 02)
3. **Hệ thống:** "Hybrid và LLM cứu được thuật ngữ, nhưng tốn GPU và chèn nhầm nhiều hơn trên câu thuần Việt. Ở LifeMate, phần còn thiếu lớn nhất nằm ở agent." (Insight 03 và 05)

**Kết:**
> "Bước tiếp theo là nối hai nhánh: thay GipFormer bằng VietNote trong LifeMate, chạy ghép cặp trên cùng mẫu, và xem việc giữ đúng tên ứng dụng hay thuật ngữ có giúp agent điền đúng tham số trong giới hạn 30 giây không."

---

## Chuẩn bị hỏi đáp

| Câu hỏi | Trả lời ngắn |
|---|---|
| CS-WER C1 giảm 1,30 có ý nghĩa không? | Không rõ: CI [−2,80; +0,14] chứa 0. WER toàn câu giảm rõ: −0,80, CI [−1,21; −0,43]. |
| Vì sao CS-WER giảm mà recall không tăng? | Lỗi chèn giảm 68, lỗi thay và xoá tăng 30; CS-WER cộng cả ba loại lỗi. |
| Vì sao không có Upper FT + Whisper? | Chưa chạy đối chứng này. Hybrid v1 dùng ve02. Hybrid v2 (ve03a + Whisper) sẽ được chấm ở lượt đánh giá cuối. Ngưỡng của nó được chọn trên một tập dev riêng và chốt ngày 06/12. |
| Hybrid tốt vậy sao không dùng luôn? | Cần Whisper large-v3 trên GPU (RTF ≈ 0,2). Câu thuần Việt bị chèn nhầm tăng 3,19 → 4,51 trên 100 câu. VietMed 8 kHz kém hơn. Bản LLM còn cần gọi API. |
| GipFormer có WER C1 tốt nhất? | Có thể được lợi vì đã thấy dữ liệu G-Group khi pretrain. CS-WER của nó vẫn 70%. |
| Vì sao thêm dữ liệu y khoa mà y khoa lại kém đi? | Giả thuyết: nhãn ViMedCSS gốc khác quy ước GIPBench (khác ở 339/658 câu C0). Cần thí nghiệm hiệu chỉnh nhãn để xác nhận. |
| 52,07 có phải điểm của hệ offline? | Không. Đó là điểm public do người dùng báo, với agent API. Bản Docker offline chưa có điểm xác minh. |
| LLM bottleneck "gấp 3,5 lần" là sao? | So sánh thô giữa hai phép thử dùng agent khác nhau: +19,84 khi đổi agent, +5,39 khi dùng bản chép chuẩn. |
| Demo chọn câu thế nào, có chọn câu đẹp không? | Luật chọn cố định: ít nhất 2 thuật ngữ, 3–10 giây, audio rõ, có ít nhất một hệ trượt. Các câu được chọn để minh hoạ, không đại diện cho cả bộ test; số đại diện nằm ở bảng. |
