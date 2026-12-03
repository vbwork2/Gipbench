# Checklist biên tập cuối bản thảo VietNote trên GIPBench

[Bản thảo Markdown](vietnote_finetune_cs_vi_revised.md) · [Bản PDF](../../../output/pdf/vietnote_finetune_cs_vi_final.pdf)

| Mức | Hạng mục đã kiểm tra | Kết quả |
|---|---|---|
| P0 | Ba thẻ trong bản thảo | Đã thay bằng câu nêu giới hạn ở Mục 3.1 và Bảng C.1. Danh sách cụ thể ở dưới. |
| P0 | Tám nhãn liên kết và cột Nguồn | Các nhãn có đích liên kết và dấu câu. Tách các nguồn trong Bảng C.1 bằng dấu phẩy. Các liên kết CSV trỏ tới phụ liệu kèm bản thảo. |
| P0 | Hai bảng nháp dưới hình | Đã bỏ hai bảng nháp. Giữ Hình 2–3 và các số liệu trong hình, chú thích và bảng kết quả tương ứng. |
| P0 | Công thức Mục 2.4 | Thống nhất chỉ số câu u cho token tiếng Anh, dùng c_r và tổng theo u, t trong Term recall, dùng phép nhân với 100 và hàm chỉ báo cho tỷ lệ token giống tiếng Anh. |
| P0 | Cột bảng và tên mô hình | Căn lại Bảng A.2 và B.2. Thống nhất GPT-4o-mini ở Mục 2.3 và tài liệu [19]. |
| P1 | Hai hệ hybrid | Giải thích vì sao dùng chung Full FT, bổ sung WER Dev của Base, Full FT và Upper FT, đối chiếu thứ hạng Whisper trên Dev và C1. Trên C1, LLM correction giảm CS-WER 7,37 điểm so với Full FT (95% CI [−9,40 đến −5,17]). CI này dùng Full FT làm mốc. Chưa có CI ghép cặp trực tiếp với Alignment fusion, kết quả G0/C0 hay tỷ lệ chèn trên lát G0 gồm 3.036 câu. |
| P1 | Bảng các bộ công khai | Bỏ hàng LLM correction thiếu toàn bộ số liệu. Ghi nguồn điểm Qwen 10,24% trên lát VIVOS của G0. |
| P1 | Phụ lục A.4 | Lược bỏ các mã nội bộ và giữ kết quả kiểm chứng. Đổi quy ước hotwords trừ beam search thành −0,66 điểm [−3,41 đến +1,79]. |
| P2 | Ký tự và định dạng số | Kiểm tra ký hiệu Δ, ngoặc kép tiếng Việt, dấu phẩy thập phân và nhãn trục Hình 3. |
| P2 | Lỗi cục bộ và đánh số | Rà tỷ số 1.535/1.536, chú thích làm tròn tham số, chính tả và hàng ví dụ chứa “online”. Đánh số Bảng 1–12 cho thân bài, A.1–A.4, B.1–B.3 và C.1 cho phụ lục. |

## Các chỗ chuyển sang câu nêu giới hạn

- **Mục 3.1.** Đối chiếu FP32/INT8 trên Dev xác định thay đổi về lỗi chèn. Chưa xác định được đóng góp riêng của encoder, decoder và joiner.
- **Bảng C.1, hàng trọng số và đầu ra.** Đã đối chiếu hai checkpoint cục bộ với log SHA-256. Chưa xác minh được địa chỉ công bố riêng của checkpoint, manifest, bản chép và log thí nghiệm. [Trang Releases](https://github.com/vbwork2/Gipbench/releases)
- **Bảng C.1, hàng Dev upstream.** Tài liệu có quy mô, thời lượng Dev và quy tắc chọn hai lát API. Chưa xác minh được manifest, bản chép tham chiếu, danh sách ID và thời lượng riêng của hai lát. [Giao thức upstream](https://github.com/kaisye/vietnote-asr/blob/main/docs/BENCHMARK.en.md)

## Hồ sơ xác minh

- WER của ba phiên bản VietNote trên Dev và cấu hình FP32/INT8. [Nhật ký fine-tuning](../../VIETNOTE_CS_FT_RESULTS.md)
- WER, CS-WER và CI ghép cặp của hai hệ hybrid. [Hồ sơ kiểm chứng hybrid](../../VIETNOTE_HYBRID_FUSION_VERIFICATION.md)
- Nguồn kết quả Qwen trên VIVOS và quy tắc chấm. [Datasheet GIPBench](../../../docs/datasheet_bench_v1.md)
- SHA-256 khớp log xác nhận cho Full FT `f879aef878b02b3ae46c87952b51a88f81b4fb31e5892f47224e93b3dbf3c577` và Upper FT `a6ff33a1feee38a2317f24d4cf95c82d619415938920ba0fe421ea050e323d04`.
