#!/usr/bin/env python3
"""Giải mã VietNote (sherpa-onnx offline) và lưu thông tin từng token cho hybrid v2 (TODO_pro mục 3.8).

Dùng đúng adapter và cấu hình của `confirm` (scripts/diagnostics/vietnote_parity.decode): offline, modified beam search
beam 4, 4 luồng, batch 1, case lower, blank_penalty 0, audio ở tần số gốc. Ngoài `hyp` còn ghi `tokens`, `timestamps`
(giây, theo frame encoder) và `ys_log_probs`. Text phải trùng hyps cũ cùng cấu hình (kiểm bằng --parity-against).

  .venv/gipbench-win/Scripts/python.exe scripts/experiments/decode_vietnote_tokens.py \
      --model-dir models/vietnote78/offline/fp32 --manifest data/releases/dev/dev_v2_vi@1/manifest.jsonl \
      --out data/work/vietnote/pro/tokens/base/dev_v2_vi.jsonl \
      --parity-against data/work/vietnote/runs/_pretrained_sherpa_cache/dev_v2_vi_offline_fp32.jsonl
  --bandlimit-hz 8000: lọc thông thấp lý tưởng (FFT) ở 4 kHz, hạ mẫu xuống 8 kHz rồi để sherpa tự nâng lại 16 kHz
  (lát băng hẹp giả lập, không ghi WAV).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import read_jsonl
from gipbench.infer.adapters import build_adapter
from gipbench.infer.adapters.base import load_audio


def bandlimit(x: np.ndarray, sr: int, target_hz: int):
    """Trả (x_hạ_mẫu, target_hz). Chỉ hỗ trợ sr là bội nguyên của target_hz."""
    if sr % target_hz:
        raise ValueError(f"sr {sr} không chia hết cho {target_hz}")
    step = sr // target_hz
    spec = np.fft.rfft(x.astype(np.float64))
    cut = int(len(spec) * (target_hz / 2) / (sr / 2))
    spec[cut:] = 0
    y = np.fft.irfft(spec, n=len(x))[::step]
    return np.ascontiguousarray(y.astype(np.float32)), target_hz


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--quantize", choices=["fp32", "int8"], default="fp32")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--blank-penalty", type=float, default=0.0)
    ap.add_argument("--bandlimit-hz", type=int, default=0)
    ap.add_argument("--max-single-sec", type=float, default=40.0,
                    help="câu dài hơn ngưỡng này cắt đoạn --chunk-sec (ONNX offline lỗi Reshape với câu ~45 giây trở lên)")
    ap.add_argument("--chunk-sec", type=float, default=20.0)
    ap.add_argument("--parity-against", help="hyps cũ cùng cấu hình: báo số câu text khác (phải bằng 0)")
    args = ap.parse_args()

    rows = read_jsonl(args.manifest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        for r in read_jsonl(str(out)):
            done[r["id"]] = r
    cfg = {"engine": "sherpa_transducer", "system": out.stem,
           "model": {"id": "VietNote-Zipformer-78M", "dir": str(Path(args.model_dir).resolve())},
           "inference_mode": "open_vocab",
           "decode": {"streaming": False, "quantize": args.quantize, "threads": args.threads,
                      "decoding_method": "modified_beam_search", "beam": args.beam, "case": "lower",
                      "blank_penalty": args.blank_penalty}, "batch": 1}
    adapter = build_adapter(cfg, out.parent)
    adapter.load()
    rec = adapter.rec
    audio_s = proc_s = 0.0
    chunked = []
    pending = [r for r in rows if r["id"] not in done]
    print(f"[TOKENS] {out.name}: tổng {len(rows)}, đã có {len(done)}, cần giải mã {len(pending)}", flush=True)
    with open(out, "a", encoding="utf-8") as f:
        for k, r in enumerate(pending, 1):
            x, sr = load_audio(r["_audio_path"], target_sr=None)
            if args.bandlimit_hz and len(x):
                x, sr = bandlimit(x, sr, args.bandlimit_hz)
            item = {"id": r["id"], "hyp": "", "tokens": [], "timestamps": [], "ys_log_probs": []}
            if len(x):
                # Câu quá dài: cắt đoạn chunk_sec như decode_vietnote_offline.py (báo cáo HF), nối token và dời timestamp.
                step = int(round(args.chunk_sec * sr)) if len(x) / sr > args.max_single_sec else len(x)
                if step < len(x):
                    chunked.append(r["id"])
                texts = []
                for start in range(0, len(x), step):
                    seg = x[start:start + step]
                    if len(seg) < int(0.05 * sr):
                        continue
                    s = rec.create_stream()
                    s.accept_waveform(sr, np.ascontiguousarray(seg, dtype="float32"))
                    t0 = time.perf_counter()
                    rec.decode_stream(s)
                    proc_s += time.perf_counter() - t0
                    res = s.result
                    off = start / sr
                    if res.text.strip():
                        texts.append(res.text.strip())
                    item["tokens"] += list(res.tokens)
                    item["timestamps"] += [round(t + off, 3) for t in res.timestamps]
                    item["ys_log_probs"] += [round(v, 4) for v in (res.ys_log_probs or [])]
                item["hyp"] = " ".join(texts) if step < len(x) else res.text
            audio_s += len(x) / sr if len(x) else 0.0
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
            done[r["id"]] = item
            if k % 100 == 0 or k == len(pending):
                print(f"[TOKENS] {k}/{len(pending)}", flush=True)
    ordered = [done[r["id"]] for r in rows]
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered), encoding="utf-8")
    meta = {"manifest": args.manifest, "manifest_sha256": sha256_file(args.manifest), "model_dir": args.model_dir,
            "model_files": adapter.info.extra.get("model_files"), "decode": cfg["decode"],
            "bandlimit_hz": args.bandlimit_hz or None, "max_single_sec": args.max_single_sec, "chunk_sec": args.chunk_sec,
            "chunked_ids_this_run": chunked, "rtf": proc_s / audio_s if audio_s else None,
            "hyps_sha256": sha256_file(out)}
    if args.parity_against:
        old = {r["id"]: r["hyp"] for r in read_jsonl(args.parity_against)}
        diff = [r["id"] for r in ordered if r["id"] in old and old[r["id"]] != r["hyp"]]
        meta["parity"] = {"against": args.parity_against, "compared": sum(r["id"] in old for r in ordered),
                          "text_mismatch": len(diff), "examples": diff[:10]}
        print(f"[TOKENS] parity: {meta['parity']['compared']} câu so, {len(diff)} khác", flush=True)
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.parity_against and meta["parity"]["text_mismatch"]:
        sys.exit(2)


if __name__ == "__main__":
    main()
