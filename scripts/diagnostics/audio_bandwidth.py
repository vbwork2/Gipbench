#!/usr/bin/env python3
"""Ước lượng băng tần hiệu dụng của audio (TODO_pro mục 3.8): tần số cao nhất mà phổ công suất trung bình còn cao hơn
(đỉnh − DROP_DB). Audio thoại 8 kHz đã nâng lên 16 kHz cho khoảng 4 kHz; audio băng rộng thường > 6 kHz.

  .venv/gipbench-win/Scripts/python.exe scripts/diagnostics/audio_bandwidth.py \
      --manifest data/releases/dev/dev_v2_vi@1/manifest.jsonl --out data/work/vietnote/pro/bandwidth/dev_v2_vi.jsonl
  --self-test: kiểm trên chính vài câu đầu, bản gốc so với bản lọc 4 kHz.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from gipbench.core.manifest import read_jsonl
from gipbench.infer.adapters.base import load_audio

DROP_DB = 50.0
NFFT = 512
HOP = 256


def bandwidth_khz(x: np.ndarray, sr: int, drop_db: float = DROP_DB) -> float:
    if len(x) < NFFT:
        return float("nan")
    win = np.hanning(NFFT)
    frames = np.lib.stride_tricks.sliding_window_view(x.astype(np.float64), NFFT)[::HOP] * win
    energy = (frames ** 2).sum(1)
    keep = energy > np.percentile(energy, 50)  # nửa khung to nhất: bỏ khoảng lặng
    spec = (np.abs(np.fft.rfft(frames[keep], axis=1)) ** 2).mean(0)
    db = 10 * np.log10(spec + 1e-20)
    db = np.convolve(db, np.ones(5) / 5, mode="same")
    ok = np.where(db > db.max() - drop_db)[0]
    return float(ok.max() * sr / NFFT / 1000.0) if len(ok) else float("nan")


def lowpass(x: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    spec = np.fft.rfft(x.astype(np.float64))
    spec[int(len(spec) * cutoff_hz / (sr / 2)):] = 0
    return np.fft.irfft(spec, n=len(x)).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out")
    ap.add_argument("--self-test", type=int, default=0, help="số câu đầu dùng để tự kiểm (0 = tắt)")
    args = ap.parse_args()
    rows = read_jsonl(args.manifest)
    if args.self_test:
        for r in rows[: args.self_test]:
            x, sr = load_audio(r["_audio_path"], target_sr=16000)
            print(r["id"], f"gốc {bandwidth_khz(x, sr):.2f} kHz", f"lọc 4 kHz {bandwidth_khz(lowpass(x, sr, 4000), sr):.2f} kHz")
        return
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            x, sr = load_audio(r["_audio_path"], target_sr=16000)
            f.write(json.dumps({"id": r["id"], "bandwidth_khz": round(bandwidth_khz(x, sr), 3)}) + "\n")
    print(f"ghi {out}")


if __name__ == "__main__":
    main()
