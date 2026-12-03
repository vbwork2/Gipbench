#!/usr/bin/env python3
"""Generate Colab notebook scripts/colab/vietnote_lite_colab.ipynb for S1 + S2 GPU runs."""

import json
from pathlib import Path

cells = []


def md(s: str) -> None:
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(keepends=True)})


def code(s: str) -> None:
    cells.append(
        {
            "cell_type": "code",
            "metadata": {},
            "execution_count": None,
            "outputs": [],
            "source": s.strip("\n").splitlines(keepends=True),
        }
    )


md(
    r"""
# VietNote-Lite (S1 `zipformer-asr-lite` + S2 `vieneu-tts-lite` A/B Pilot) trên Google Colab

1. Upload **nguyên thư mục `vietnote_lite_colab`** vào **MyDrive** (giữ nguyên tên).
2. Chọn **Runtime → Change runtime type → GPU** (T4 16 GB hoặc L4 24 GB).
3. Chạy **Run all**. Notebook tự giải nén, cài thư viện (giữ nguyên PyTorch CUDA của Colab), bật server `vieneu-tts-lite`, chạy thí nghiệm A/B 50 câu (S2), tắt TTS để giải phóng VRAM, rồi chạy `zipformer-asr-lite` trên GPU cho cả lọc ASR lẫn audio dài 60 giây (S1).
4. Kết quả tự đồng bộ về `MyDrive/vietnote_lite_colab/results/<RUN_NAME>/`.
"""
)

code(
    r"""
from pathlib import Path
import json, os, re, shutil, subprocess, sys, time

# ---- Tham số ----
DRIVE_DIR = Path("/content/drive/MyDrive/vietnote_lite_colab")
ROOT = Path("/content/vietnote_lite")
WORK = Path("/content/work")
RUN_NAME = "lite_ab_gpu_v1"
LIMIT = 50
SEED = 0
MAX_STREAMS = 16
WORKERS = 16
MAX_CLIP_FRAC = 0.001
RUN_TTS_AB = True
RUN_ASR_GPU = True

if not shutil.which("nvidia-smi"):
    raise RuntimeError("Runtime chưa có GPU: Runtime > Change runtime type > GPU, rồi chạy lại từ đầu.")
subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv"], check=True)
import torch
print("Python", sys.version.split()[0], "| torch", torch.__version__, "| CUDA", torch.version.cuda)
if not torch.cuda.is_available():
    raise RuntimeError("torch.cuda.is_available() == False")
WORK.mkdir(parents=True, exist_ok=True)
"""
)

md(
    r"""
## 1. Mount Drive & Giải nén gói `vietnote_lite_colab.tar`
"""
)

code(
    r"""
from google.colab import drive
drive.mount("/content/drive")

meta_path = DRIVE_DIR / "bundle_meta.json"
tar_path = DRIVE_DIR / "vietnote_lite_colab.tar"
if not meta_path.is_file() or not tar_path.is_file():
    raise FileNotFoundError(f"Thiếu {meta_path} hoặc {tar_path}: kiểm tra đã upload nguyên thư mục vietnote_lite_colab vào MyDrive chưa.")

bmeta = json.loads(meta_path.read_text(encoding="utf-8"))
if tar_path.stat().st_size != bmeta["tar_size"]:
    raise RuntimeError(f"vietnote_lite_colab.tar sai dung lượng ({tar_path.stat().st_size} != {bmeta['tar_size']}): đợi Drive upload xong.")

marker = ROOT / ".unpacked_meta.json"
if not (marker.is_file() and marker.read_text(encoding="utf-8") == meta_path.read_text(encoding="utf-8")):
    if ROOT.exists():
        shutil.rmtree(ROOT)
    ROOT.mkdir(parents=True, exist_ok=True)
    subprocess.run(["tar", "-xf", str(tar_path), "-C", str(ROOT)], check=True)
    shutil.copyfile(meta_path, marker)

os.environ["PYTHONPATH"] = f"{ROOT / 'src'}"
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
print("Unpacked OK | branch:", bmeta.get("branch"), "| commit:", bmeta.get("commit"))
"""
)

md(
    r"""
## 2. Cài đặt phụ thuộc (`onnxruntime-gpu` + `vieneu-tts-lite`)
Ghim đúng bản `torch` đang có của Colab qua constraints file để không làm gãy CUDA.
"""
)

code(
    r"""
import importlib.metadata
torch_ver = str(torch.__version__)
constraints = Path("/content/torch-constraints.txt")
pins = [f"torch=={torch_ver}"]
for pkg in ("torchaudio", "torchvision"):
    try:
        pins.append(f"{pkg}=={importlib.metadata.version(pkg)}")
    except importlib.metadata.PackageNotFoundError:
        pass
constraints.write_text("\n".join(pins) + "\n", encoding="utf-8")

def pip_install(*pkgs):
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-c", str(constraints), *pkgs],
        capture_output=True,
        text=True,
    )
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:], file=sys.stderr)
        raise subprocess.CalledProcessError(r.returncode, r.args)

pip_install("onnxruntime-gpu", "onnx", "soundfile", "soxr", "pyyaml", "sentencepiece")
import onnxruntime as ort
print("onnxruntime:", ort.__version__, "| providers:", ort.get_available_providers())
if "CUDAExecutionProvider" not in ort.get_available_providers():
    raise RuntimeError(f"onnxruntime-gpu thiếu CUDAExecutionProvider: {ort.get_available_providers()}")

VIENEU_REPO = Path("/content/vieneu-tts-lite")
if not VIENEU_REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/dotieuthien/vieneu-tts-lite.git", str(VIENEU_REPO)], check=True)

# Install vieneu runtime deps without torch==2.8.0 (from [cuda] extra) or CPU onnxruntime
pip_install(
    "sea-g2p>=0.9.1",
    "kaldi-native-fbank>=1.20",
    "safetensors",
    "librosa>=0.11.0",
    "tokenizers>=0.20",
    "huggingface_hub",
    "transformers==4.57.6",
    "fastapi==0.120.2",
    "uvicorn==0.38.0",
    "requests==2.32.5",
)
subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps", "vieneu==3.8.3"], check=True)
import vieneu, vieneu_utils, transformers
ort_after = ort.get_available_providers()
assert "CUDAExecutionProvider" in ort_after, f"Lost CUDAExecutionProvider: {ort_after}"
print("Installed vieneu-tts-lite dependencies OK | vieneu 3.8.3 | transformers", transformers.__version__)
"""
)

md(
    r"""
## 3. Khởi động server `vieneu-tts-lite` & lấy danh sách giọng
"""
)

code(
    r"""
from gipbench.dataset.synth.vieneu_lite import VieNeuLiteClient

SERVER_URL = "http://127.0.0.1:8000"
vieneu_proc = None
if RUN_TTS_AB:
    env = dict(
        os.environ,
        PORT="8000",
        MAX_STREAMS=str(MAX_STREAMS),
        OVERLAP_CODEC="1",
        CODEC_GRAPHS="1",
        CODEC_RING="1",
        CODEC_VERIFY="1",
        WATERMARK="0",
    )
    log_path = WORK / "vieneu_server.log"
    log_f = open(log_path, "w", encoding="utf-8")
    vieneu_proc = subprocess.Popen(
        [sys.executable, "serve.py"],
        cwd=str(Path("/content/vieneu-tts-lite/lite")),
        env=env,
        stdout=log_f,
        stderr=subprocess.STDOUT,
    )
    client = VieNeuLiteClient(base_url=SERVER_URL, timeout=10.0)
    deadline = time.time() + 300
    health = None
    while time.time() < deadline:
        if vieneu_proc.poll() is not None:
            log_f.flush()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"vieneu-tts-lite server exited early ({vieneu_proc.returncode}):\n{tail}")
        try:
            health = client.health()
            if health.get("status") == "ok":
                break
        except Exception:
            time.sleep(3)
    if not health or health.get("status") != "ok":
        raise TimeoutError("Timed out waiting for vieneu-tts-lite /health")
    print("Health:", json.dumps(health, ensure_ascii=False, indent=2))
    preset_voices = client.voices()
    print("Preset voices:", preset_voices)
    picked = preset_voices[:6] or ["default"]
    voices_tsv = WORK / "vieneu_voices.tsv"
    lines = ["voice\tbackend_voice\tref_audio\tgender\tregion"]
    for idx, vname in enumerate(picked):
        vid = re.sub(r"[^a-zA-Z0-9_-]+", "_", vname).strip("_") or f"v{idx}"
        lines.append(f"{vid}\t{vname}\t\tu\tunk")
    voices_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Wrote", voices_tsv)
"""
)

md(
    r"""
## 4. Chạy thí nghiệm A/B S2 (`plain_text` vs `tts_lexicon.tsv`) trên GPU
"""
)

code(
    r"""
ab_dir = WORK / "ab_pilot"
try:
    if RUN_TTS_AB:
        script_dir = WORK / "script"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src/gipbench/dataset/synth/make_text.py"),
                "--catalog",
                str(ROOT / "data/releases/catalog/train-v1/catalog.tsv"),
                "--reserved-terms",
                str(ROOT / "configs/dataset/reserved_terms_v1.txt"),
                "--require-lexicon",
                "--seed",
                str(SEED),
                "--out-dir",
                str(script_dir),
            ],
            check=True,
        )
        t0 = time.perf_counter()
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/dataset/vietnote_tts_lexicon_ab.py"),
                "--script",
                str(script_dir / "tts_script.jsonl"),
                "--voices",
                str(WORK / "vieneu_voices.tsv"),
                "--backend",
                "vieneu_lite",
                "--backend-opt",
                f"base_url={SERVER_URL}",
                "--workers",
                str(WORKERS),
                "--max-clip-frac",
                str(MAX_CLIP_FRAC),
                "--limit",
                str(LIMIT),
                "--seed",
                str(SEED),
                "--out-dir",
                str(ab_dir),
            ],
            check=True,
        )
        ab_wall = round(time.perf_counter() - t0, 2)
        ab_sum = json.loads((ab_dir / "ab_summary.json").read_text(encoding="utf-8"))
        ab_sum["wall_sec"] = ab_wall
        (ab_dir / "ab_summary.json").write_text(json.dumps(ab_sum, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"A/B synthesis finished in {ab_wall}s")
finally:
    if vieneu_proc is not None and vieneu_proc.poll() is None:
        vieneu_proc.terminate()
        try:
            vieneu_proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            vieneu_proc.kill()
    torch.cuda.empty_cache()
    print("Released VieNeu-TTS server & GPU memory")
"""
)

md(
    r"""
## 5. Chạy S1 `zipformer-asr-lite` trên GPU CUDA (`CUDAExecutionProvider`) + ASR Triage + Test Audio dài 60s
"""
)

code(
    r"""
import numpy as np
import soundfile as sf
from gipbench.core.manifest import read_jsonl, write_jsonl
from gipbench.infer.hybrid import vn_words

if RUN_ASR_GPU:
    model_dir = ROOT / "models/vietnote78/offline/fp32"
    catalog = ROOT / "data/releases/catalog/train-v1/catalog.tsv"
    comparison = {}
    for arm, man_rel in [("arm_a_plain", "arm_a_plain/manifest.jsonl"), ("arm_b_lexicon", "arm_b_lexicon/manifest.jsonl")]:
        man = ab_dir / man_rel
        hyps_out = WORK / f"{arm}_hyps.jsonl"
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/experiments/decode_vietnote_lite.py"),
                "--model-dir",
                str(model_dir),
                "--manifest",
                str(man),
                "--out",
                str(hyps_out),
                "--profile",
                "gpu_12gb",
                "--device",
                "cuda",
                "--batch",
                "16",
            ],
            check=True,
        )
        triage_out = WORK / f"{arm}_triage.jsonl"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "gipbench.dataset.synth.verify",
                "--manifest",
                str(man),
                "--hyps",
                f"vietnote_lite={hyps_out}",
                "--catalog",
                str(catalog),
                "--out",
                str(triage_out),
                "--min-agree",
                "1",
            ],
            check=True,
        )
        total = len(read_jsonl(str(man)))
        kept = len(read_jsonl(str(triage_out)))
        hyps_rows = [json.loads(l) for l in hyps_out.read_text(encoding="utf-8").splitlines() if l.strip()]
        vn_ok = sum(1 for r in hyps_rows if vn_words(r) is not None)
        dmeta = json.loads(Path(str(hyps_out) + ".meta.json").read_text(encoding="utf-8"))
        comparison[arm] = {
            "total": total,
            "triage_kept": kept,
            "pass_rate": round(kept / max(1, total), 4),
            "vn_words_valid": f"{vn_ok}/{len(hyps_rows)}",
            "ort_provider": dmeta.get("ort_provider"),
            "rtf": dmeta.get("rtf"),
        }

    # Test audio dài >= 60s với sliding window 30s (né lỗi Reshape >45s)
    arm_b_rows = read_jsonl(str(ab_dir / "arm_b_lexicon/manifest.jsonl"))
    chunks, total_s = [], 0.0
    for r in arm_b_rows:
        x, sr = sf.read(r["_audio_path"], dtype="float32")
        chunks.append(x)
        total_s += len(x) / sr
        if total_s >= 60.0:
            break
    long_wav = WORK / "long60s.wav"
    sf.write(long_wav, np.concatenate(chunks), 16000, subtype="PCM_16")
    long_man = WORK / "long60s_manifest.jsonl"
    write_jsonl(long_man, [{"id": "long_60s", "audio": str(long_wav), "duration": round(total_s, 3)}])
    long_hyps = WORK / "long60s_hyps.jsonl"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/experiments/decode_vietnote_lite.py"),
            "--model-dir",
            str(model_dir),
            "--manifest",
            str(long_man),
            "--out",
            str(long_hyps),
            "--profile",
            "gpu_12gb",
            "--device",
            "cuda",
            "--window-s",
            "30.0",
            "--extra-s",
            "2.0",
        ],
        check=True,
    )
    long_res = json.loads(long_hyps.read_text(encoding="utf-8").splitlines()[0])
    long_meta = json.loads(Path(str(long_hyps) + ".meta.json").read_text(encoding="utf-8"))
    comparison["long_60s_test"] = {
        "duration_sec": round(total_s, 2),
        "n_tokens": len(long_res.get("tokens") or []),
        "rtf": long_meta.get("rtf"),
        "ort_provider": long_meta.get("ort_provider"),
        "hyp_preview": (long_res.get("hyp") or "")[:160],
    }
    (WORK / "triage_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))
"""
)

md(
    r"""
## 6. Đồng bộ kết quả về Google Drive (`MyDrive/vietnote_lite_colab/results/<RUN_NAME>/`)
"""
)

code(
    r"""
out_drive = DRIVE_DIR / "results" / RUN_NAME
out_drive.mkdir(parents=True, exist_ok=True)
for fname in (
    "triage_comparison.json",
    "vieneu_server.log",
    "vieneu_voices.tsv",
    "arm_a_plain_hyps.jsonl",
    "arm_a_plain_hyps.jsonl.meta.json",
    "arm_a_plain_triage.jsonl",
    "arm_b_lexicon_hyps.jsonl",
    "arm_b_lexicon_hyps.jsonl.meta.json",
    "arm_b_lexicon_triage.jsonl",
    "long60s_hyps.jsonl",
    "long60s_hyps.jsonl.meta.json",
):
    src = WORK / fname
    if src.is_file():
        shutil.copy2(src, out_drive / fname)

for fname in ("ab_summary.json", "ab_summary.md", "blind_review.csv", "blind_key.csv"):
    src = ab_dir / fname
    if src.is_file():
        shutil.copy2(src, out_drive / fname)

if (ab_dir / "blind_audio").is_dir():
    shutil.copytree(ab_dir / "blind_audio", out_drive / "blind_audio", dirs_exist_ok=True)

print("Synced results to:", out_drive)
"""
)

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

out_nb = Path(__file__).resolve().parent / "vietnote_lite_colab.ipynb"
out_nb.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Wrote {out_nb} ({len(cells)} cells)")
