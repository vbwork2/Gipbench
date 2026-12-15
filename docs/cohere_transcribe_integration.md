# Tích hợp Cohere Transcribe 2.0 (2B & 450M Nano)

Adapter: `src/gipbench/infer/adapters/cohere_transcribe.py`  
Config:
- `configs/bench/asr_models/cohere_transcribe_2_0.yaml`
- `configs/bench/asr_models/cohere_transcribe_2_0_nano.yaml`

Colab notebook:
- `scripts/colab/cohere_transcribe_bench_colab.ipynb` (sinh bằng `scripts/colab/make_cohere_bench_notebook.py`)

## 1. Thông tin model (đã kiểm từ HF model card & config.json)

| Mục | `cohere-transcribe-2.0` | `cohere-transcribe-2.0-nano` |
| --- | --- | --- |
| HF repo | `CohereLabs/cohere-transcribe-2.0` | `CohereLabs/cohere-transcribe-2.0-nano` |
| Revision ghim | `48365bd792a8542f8a833ee468c261106a9dc80d` | `5c711e69110b7a9759876fe2e1ad4d831ab7bdc8` |
| Kích thước | ~2B tham số | ~450M tham số |
| Kiến trúc | `CohereAsrV2ForConditionalGeneration` (FastConformer encoder + Transformer decoder GQA) | cùng kiến trúc (thu gọn) |
| Ngôn ngữ | 14 ngôn ngữ (gồm `vi`, `en`, `zh`, `ja`, `ko`, ...) hoặc `language: null` để tự nhận dạng |
| Transcript mode | `verbatim` (mặc định, giữ từ đệm/lặp) hoặc `clean` |
| Audio dài (> 35s) | `CohereAsrV2Processor` tự cắt tại điểm yên tĩnh và ghép lại qua `audio_chunk_index` |
| License | Apache-2.0 | Apache-2.0 |
| Yêu cầu | Python >= 3.11 + `transformers>=5.27.0` (có sẵn `cohere_asr_v2`, đã kiểm trên `5.27.0`) |

## 2. Lưu ý khi tích hợp vào `gipbench`

1. **Audio rỗng (0 sample)**: Tập `external_v1_1` có file WAV 44 byte không có sample (`e0_vimedcss_test_Med_CS-4072_1-13`). `CohereTranscribeAdapter.transcribe_batch` lọc trước các file `len(wav) == 0` để trả về `""`, chỉ đưa các audio hợp lệ qua `apply_transcription_request`.
2. **`audio_chunk_index`**: `CohereAsrV2Processor.apply_transcription_request` trả về `audio_chunk_index` trong `BatchFeature`. Adapter tách (`pop`) khoá này trước khi gọi `model.generate(**inputs)` rồi truyền lại vào `processor.decode(..., audio_chunk_index=audio_chunk_index)`.
3. **`dtype: auto`**: Trên GPU hỗ trợ `bf16` (L4/A100/RTX 30xx+) dùng `torch.bfloat16`; trên T4 (Colab miễn phí, không hỗ trợ `bf16` phần cứng) tự rơi về `torch.float16`; trên CPU dùng `torch.float32`.
4. **Dấu câu & viết hoa**: Cohere Transcribe 2 xuất văn bản có dấu câu và viết hoa; bộ chấm `gipbench` chuẩn hoá theo hồ sơ (`gipbench_strict_v1`, `legacy_v0`) nên so sánh công bằng với các hệ thống khác.

## 3. Kiểm tra đã chạy cục bộ (WSL + RTX 3050 4GB)

- `python -m gipbench.bench.registry`: đạt (19 nguồn, 12 benchmark hợp lệ).
- `tests/infer/test_adapters.py` và `tests/bench/test_registry.py`: tất cả đạt.
- `python -m gipbench.bench.transcribe --dry-run`: đạt cho cả 2 model trên `general_v1`, `code_switch_v1_1`, `cs_ggroup_v1`, `external_v1_1`.
- Kiểm tra tích hợp CUDA với `transformers==5.27.0` + `AutoProcessor` thật từ snapshot cache của `cohere-transcribe-2.0-nano` + `CohereAsrV2ForConditionalGeneration` thu nhỏ (2 lớp, khởi tạo ngẫu nhiên để kiểm tra API/tensor shape, do băng thông tải `model.safetensors` 870 MB từ HF trên máy cục bộ ~100 KB/s):
  - Đã chạy `run_manifest` trên 4 audio thật của `general_v1` + 1 WAV rỗng (0 sample) + 1 WAV 40s (>35s chunking qua `audio_chunk_index`), xác nhận `dtype: auto -> bf16`, `empty -> ""`, ghép chunk >35s bình thường và `gipbench.bench.evaluate --mode diagnostic` chạy ra kết quả sạch.

## 4. Chạy trên máy cục bộ (WSL) hoặc Colab

### Google Colab (khuyến nghị để tải nhanh & chạy đủ cả 2B và Nano)

Mở `scripts/colab/cohere_transcribe_bench_colab.ipynb` trên Google Colab (GPU T4 trở lên). Notebook tự đọc gói trong `MyDrive/cohere_transcribe_colab/` (`gipbench_code.tar.gz` và `gipbench_bench_data.tar`), giải nén vào `/content/cohere_bench`, chạy smoke test (`SMOKE_PER_DATASET = 5`) rồi bật `RUN_FULL = True` để chạy đủ `general_v1`, `code_switch_v1_1`, `cs_ggroup_v1` và lưu kết quả lên `MyDrive/cohere_transcribe_colab/results/`.

### Máy cục bộ (WSL)

```bash
uv venv -p 3.11 ~/.venvs/gipbench-cohere
uv pip install --python ~/.venvs/gipbench-cohere/bin/python "torch==2.15.0" --index-url https://download.pytorch.org/whl/cu132
uv pip install --python ~/.venvs/gipbench-cohere/bin/python "transformers>=5.27.0" scipy soundfile soxr pyyaml numpy huggingface-hub

# Lưu ý: trên WSL nên đặt HF_HUB_DISABLE_XET=1 để tránh treo khi tải từ Hugging Face
export HF_HUB_DISABLE_XET=1 PYTHONPATH=$PWD/src GIPBENCH_DATA=/mnt/d/code/ZAIC/gipbench/data
~/.venvs/gipbench-cohere/bin/python -m gipbench.bench.transcribe \
  --model configs/bench/asr_models/cohere_transcribe_2_0_nano.yaml \
  --benchmark general_v1 --per-dataset 2 --out /tmp/cohere_smoke/general_v1
```
