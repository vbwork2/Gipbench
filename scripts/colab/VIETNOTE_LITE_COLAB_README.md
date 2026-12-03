# vietnote_lite_colab: chạy S1 (`zipformer-asr-lite`) + S2 (`vieneu-tts-lite` A/B) trên Google Colab GPU

Thư mục này chứa toàn bộ mã nguồn `gipbench` nhánh `feature/vietnote-lite-integration`, catalog `train-v1`, từ điển `tts_lexicon.tsv` và model `VietNote-78M` offline FP32 (~295 MB). **Không chứa bất kỳ audio bench hoặc dev khóa nào.**

## Các bước chạy trên Colab

1. Vào Google Drive của tài khoản **buiquangvinh.work** → **My Drive**.
2. Tải lên **nguyên thư mục `vietnote_lite_colab`** vào `My Drive` (giữ nguyên tên thư mục).
3. Mở file `vietnote_lite_colab.ipynb` trong thư mục đó bằng **Google Colab**.
4. Chọn **Runtime → Change runtime type → GPU** (`T4` 16 GB hoặc `L4` 24 GB).
5. Kiểm tra ô **Tham số** (mặc định `LIMIT = 50`, `WORKERS = 16`, `MAX_CLIP_FRAC = 0.001`), rồi bấm **Runtime → Run all**.
6. Sau khi chạy xong, toàn bộ báo cáo và phiếu nghe mù được đồng bộ về:
   `My Drive/vietnote_lite_colab/results/<RUN_NAME>/`
   - `triage_comparison.json`: tỷ lệ qua lọc `verify.py` của Arm A (`plain_text`) so với Arm B (`tts_lexicon.tsv`), RTF trên GPU (`CUDAExecutionProvider`) và test audio dài 60 giây.
   - `ab_summary.json` / `ab_summary.md`
   - `blind_review.csv`, `blind_key.csv`, `blind_audio/`: phiếu nghe mù để kiểm tra chất lượng bằng tai.
   - `vieneu_server.log`: log `vieneu-tts-lite` (gồm kết quả `codec_check`).

## Mang kết quả về máy

Chép thư mục `My Drive/vietnote_lite_colab/results/<RUN_NAME>/` về `data/work/vietnote/colab_lite/<RUN_NAME>/` trong repo.
