#!/usr/bin/env python3
"""Sinh notebook Colab scripts/colab/cohere_transcribe_bench_colab.ipynb để chạy benchmark gipbench
cho CohereLabs/cohere-transcribe-2.0 và CohereLabs/cohere-transcribe-2.0-nano trên GPU Colab.

  python scripts/colab/make_cohere_bench_notebook.py
"""
import json
from pathlib import Path

cells = []


def md(s: str):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s: str):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(keepends=True)})


md(r"""
# Benchmark Cohere Transcribe 2.0 (2B & Nano 450M) trên Google Colab

Notebook chạy bộ benchmark **gipbench** (`general_v1`, `code_switch_v1_1`, `cs_ggroup_v1`) cho:
- `CohereLabs/cohere-transcribe-2.0` (`cohere_transcribe_2_0.yaml`, 2B)
- `CohereLabs/cohere-transcribe-2.0-nano` (`cohere_transcribe_2_0_nano.yaml`, 450M)

**Cách chạy (1-click):**
1. **Runtime > Change runtime type > GPU** (T4 16GB đủ cho cả bản Nano lẫn 2B; L4/A100 chạy nhanh hơn với `bf16`).
2. Notebook tự đọc gói `gipbench_code.tar.gz` và `gipbench_bench_data.tar` trong `MyDrive/cohere_transcribe_colab`, giải nén ra `/content/cohere_bench` cho tốc độ I/O nhanh.
3. Chọn **Run all**: mặc định chạy smoke test (`SMOKE_PER_DATASET = 5`) trước; khi thấy ổn, đặt `RUN_FULL = True` ở ô **Tham số** và chạy lại để lấy điểm đầy đủ (lưu kết quả bền vững lên `MyDrive/cohere_transcribe_colab/results`, có resume).
""")

code(r"""
from pathlib import Path
import json, os, shutil, subprocess, sys

# ---- Tham số ----
DRIVE_DIR = Path("/content/drive/MyDrive/cohere_transcribe_colab")
WORK_ROOT = Path("/content/cohere_bench")
REPO_DIR = WORK_ROOT / "repo"
DATA_DIR = WORK_ROOT / "data"
RESULTS_DIR = DRIVE_DIR / "results"

MODELS = [
    "cohere_transcribe_2_0_nano",
    "cohere_transcribe_2_0",
]
BENCHMARKS = [
    "general_v1",
    "code_switch_v1_1",
    "cs_ggroup_v1",
]

SMOKE_PER_DATASET = 5    # 0 = bỏ qua smoke test
RUN_FULL = False         # True = chạy đủ benchmark + chấm điểm chế độ final
BATCH_OVERRIDE = None    # None = dùng batch mặc định trong YAML (nano=8, 2B=4); có thể tăng lên 16 trên L4/A100

if sys.version_info < (3, 11):
    raise RuntimeError(f"Cohere Transcribe 2 yêu cầu Python >= 3.11, hiện tại {sys.version.split()[0]}")
if not shutil.which("nvidia-smi"):
    raise RuntimeError("Runtime chưa có GPU: Runtime > Change runtime type > GPU.")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
import torch
print("Python", sys.version.split()[0], "| torch", torch.__version__,
      "| CUDA", torch.cuda.is_available(), "| bf16_supported", torch.cuda.is_bf16_supported())
""")

md(r"""
## 1. Mount Google Drive, giải nén gói & cài `transformers >= 5.27.0`
Giải nén `gipbench_code.tar.gz` và `gipbench_bench_data.tar` từ Drive vào `/content/cohere_bench` (bỏ qua nếu đã giải nén đúng kích thước).
""")

code(r"""
from google.colab import drive
drive.mount("/content/drive")

code_tar = DRIVE_DIR / "gipbench_code.tar.gz"
data_tar = DRIVE_DIR / "gipbench_bench_data.tar"
for p in (code_tar, data_tar):
    if not p.is_file():
        raise FileNotFoundError(f"Thiếu {p}: kiểm tra thư mục MyDrive/cohere_transcribe_colab trên Drive.")

stamp_expected = json.dumps({
    "code_size": code_tar.stat().st_size,
    "data_size": data_tar.stat().st_size,
}, sort_keys=True)
marker = WORK_ROOT / ".unpacked.json"
if not (marker.is_file() and marker.read_text(encoding="utf-8") == stamp_expected
        and (REPO_DIR / "src" / "gipbench").is_dir() and (DATA_DIR / "benchmarks").is_dir()):
    REPO_DIR.mkdir(parents=True, exist_ok=True)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Đang giải nén gipbench_code.tar.gz ...")
    subprocess.run(["tar", "-xzf", str(code_tar), "-C", str(REPO_DIR)], check=True)
    print("Đang giải nén gipbench_bench_data.tar ...")
    subprocess.run(["tar", "-xf", str(data_tar), "-C", str(DATA_DIR)], check=True)
    marker.write_text(stamp_expected, encoding="utf-8")
else:
    print("Đã giải nén sẵn tại", WORK_ROOT)

subprocess.run([
    sys.executable, "-m", "pip", "install", "-q", "--upgrade",
    "transformers>=5.27.0", "scipy", "soundfile", "soxr", "pyyaml", "huggingface_hub", "numpy",
], check=True)

import transformers
from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
assert "cohere_asr_v2" in CONFIG_MAPPING_NAMES, f"transformers {transformers.__version__} chưa có cohere_asr_v2!"
print("transformers:", transformers.__version__, "| cohere_asr_v2: OK")
""")

md(r"""
## 2. Kiểm tra registry & biến môi trường
""")

code(r"""
if not (REPO_DIR / "src" / "gipbench").is_dir():
    raise FileNotFoundError(f"Không thấy repo tại {REPO_DIR}.")
if not (DATA_DIR / "benchmarks").is_dir():
    raise FileNotFoundError(f"Không thấy benchmarks trong {DATA_DIR}.")

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ENV = {
    **os.environ,
    "PYTHONPATH": str(REPO_DIR / "src"),
    "GIPBENCH_DATA": str(DATA_DIR),
    "GIPBENCH_RESULTS": str(RESULTS_DIR),
    "PYTHONIOENCODING": "utf-8",
}

subprocess.run([sys.executable, "-m", "gipbench.bench.registry"], cwd=REPO_DIR, env=ENV, check=True)
""")

md(r"""
## 3. Smoke test nhanh (`--per-dataset`) + dry-run
Kiểm tra cả quá trình decode lẫn `gipbench.bench.evaluate --mode diagnostic` trên một tập con nhỏ trước khi chạy toàn bộ.
""")

code(r"""
def run_bench_one(model_name: str, bench_name: str, out_dir: Path, eval_dir: Path,
                  per_dataset: int = 0, mode: str = "diagnostic", dry_run: bool = False):
    model_yaml = REPO_DIR / "configs" / "bench" / "asr_models" / f"{model_name}.yaml"
    cmd_t = [
        sys.executable, "-m", "gipbench.bench.transcribe",
        "--model", str(model_yaml),
        "--benchmark", bench_name,
        "--out", str(out_dir),
    ]
    if per_dataset > 0:
        cmd_t += ["--per-dataset", str(per_dataset)]
    if BATCH_OVERRIDE is not None:
        cmd_t += ["--batch", str(BATCH_OVERRIDE)]
    if dry_run:
        cmd_t.append("--dry-run")
    print("==>", " ".join(cmd_t))
    subprocess.run(cmd_t, cwd=REPO_DIR, env=ENV, check=True)
    if dry_run:
        return

    cmd_e = [
        sys.executable, "-m", "gipbench.bench.evaluate",
        "--benchmark", bench_name,
        "--hyps", str(out_dir / "hyps.jsonl"),
        "--out", str(eval_dir),
        "--mode", mode,
    ]
    print("==>", " ".join(cmd_e))
    subprocess.run(cmd_e, cwd=REPO_DIR, env=ENV, check=True)

if SMOKE_PER_DATASET > 0:
    smoke_root = Path("/content/cohere_smoke")
    for m in MODELS:
        for b in BENCHMARKS[:2]:
            run_bench_one(
                m, b,
                out_dir=smoke_root / b / m,
                eval_dir=smoke_root / b / f"{m}_eval",
                per_dataset=SMOKE_PER_DATASET,
                mode="diagnostic",
            )
else:
    print("SMOKE_PER_DATASET = 0: bỏ qua smoke test.")
""")

md(r"""
## 4. Chạy full benchmark (`RUN_FULL = True`)
Kết quả `hyps.jsonl`, `run_meta.json`, `summary.json`, `report.md` được ghi trực tiếp vào `RESULTS_DIR` trên Drive (nếu Colab ngắt giữa chừng, chạy lại ô này sẽ tự resume từ `hyps.partial.jsonl`).
""")

code(r"""
import json

if RUN_FULL:
    rows_summary = []
    for b in BENCHMARKS:
        for m in MODELS:
            out_dir = RESULTS_DIR / b / m
            eval_dir = RESULTS_DIR / b / f"{m}_eval"
            run_bench_one(m, b, out_dir=out_dir, eval_dir=eval_dir, per_dataset=0, mode="final")
            meta = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
            summ = json.loads((eval_dir / "summary.json").read_text(encoding="utf-8"))
            ov = summ.get("overall") or {}
            rows_summary.append({
                "benchmark": b,
                "model": m,
                "n_utts": meta.get("n_utts"),
                "rtf": round(meta["rtf"], 4) if meta.get("rtf") is not None else None,
                "wer": ov.get("wer", {}).get("val") if isinstance(ov.get("wer"), dict) else ov.get("wer"),
                "cs_wer": ov.get("cs_wer", {}).get("val") if isinstance(ov.get("cs_wer"), dict) else ov.get("cs_wer"),
                "cer": ov.get("cer", {}).get("val") if isinstance(ov.get("cer"), dict) else ov.get("cer"),
            })
    print("\n=== TÓM TẮT KẾT QUẢ ===")
    print(json.dumps(rows_summary, ensure_ascii=False, indent=2))
else:
    print("RUN_FULL = False: chưa chạy full benchmark. Đặt RUN_FULL = True rồi chạy lại ô này.")
""")

nb = {
    "cells": cells,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    },
    "nbformat": 4,
    "nbformat_minor": 0,
}

out_path = Path(__file__).resolve().parent / "cohere_transcribe_bench_colab.ipynb"
out_path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {out_path} ({len(cells)} cells)")
