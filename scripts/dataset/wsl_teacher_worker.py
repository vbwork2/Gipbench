"""Run Qwen3-ASR-0.6B or faster-whisper large-v3 in WSL with audio_sha256 caching."""

import argparse
import json
import time
from pathlib import Path


def load_done(cache_path: Path) -> set[str]:
    done: set[str] = set()
    if not cache_path.is_file():
        return done
    with cache_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            sha = rec.get("audio_sha256")
            if sha:
                done.add(sha)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", choices=["qwen3-asr", "faster-whisper"], required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--compute-type", default="int8_float16")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--language", default=None)
    ap.add_argument("--beam-size", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    args = ap.parse_args()

    rows = [json.loads(l) for l in args.manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    done = load_done(args.cache)
    todo = []
    seen_req = set()
    for r in rows:
        sha = r["audio_sha256"]
        if sha in done or sha in seen_req:
            continue
        seen_req.add(sha)
        todo.append(r)

    print(f"[{args.engine}] total={len(rows)} cached={len(rows) - len(todo)} todo={len(todo)}", flush=True)
    if not todo:
        return

    args.cache.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    if args.engine == "faster-whisper":
        import gc
        import numpy as np
        import soundfile as sf
        from scipy.signal import resample_poly
        from math import gcd
        from faster_whisper import WhisperModel
        import ctranslate2

        def load_16k_mono(p: str) -> np.ndarray:
            wav, sr = sf.read(p, dtype="float32")
            if wav.ndim > 1:
                wav = wav.mean(axis=1)
            if sr != 16000:
                g = gcd(int(sr), 16000)
                wav = resample_poly(wav, 16000 // g, int(sr) // g).astype(np.float32)
            return np.ascontiguousarray(wav, dtype=np.float32)

        model_id = args.model or "large-v3"
        dev = args.device
        ctype = args.compute_type
        if dev == "auto":
            dev = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            ctype = "int8_float16" if dev == "cuda" else "int8"
        try:
            model = WhisperModel(model_id, device=dev, compute_type=ctype, cpu_threads=6)
        except Exception as exc:
            print(f"[faster-whisper] fallback to CPU int8 due to: {exc}", flush=True)
            dev, ctype = "cpu", "int8"
            model = WhisperModel(model_id, device=dev, compute_type=ctype, cpu_threads=6)
        lang = args.language or "vi"
        print(f"[faster-whisper] loaded {model_id} on {dev} ({ctype}) lang={lang} beam={args.beam_size} in {time.perf_counter() - t0:.1f}s", flush=True)
        with args.cache.open("a", encoding="utf-8") as out:
            for idx, r in enumerate(todo, 1):
                wav = load_16k_mono(r["audio_wsl"])
                segs, _ = model.transcribe(
                    wav,
                    language=lang,
                    beam_size=args.beam_size,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                hyp = " ".join(s.text.strip() for s in segs).strip()
                out.write(json.dumps({
                    "audio_sha256": r["audio_sha256"],
                    "id": r.get("id"),
                    "hyp": hyp,
                    "engine": "faster-whisper",
                    "model": model_id,
                    "device": dev,
                    "compute_type": ctype,
                    "language": lang,
                }, ensure_ascii=False) + "\n")
                out.flush()
                del wav
                if idx % 20 == 0:
                    gc.collect()
                if idx % 10 == 0 or idx == len(todo):
                    print(f"[faster-whisper] {idx}/{len(todo)} elapsed={time.perf_counter() - t0:.1f}s", flush=True)
    else:
        import torch
        from qwen_asr import Qwen3ASRModel

        model_id = args.model or "Qwen/Qwen3-ASR-0.6B"
        dev = args.device
        if dev == "auto":
            dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        dtype = dtype_map[args.dtype] if dev != "cpu" else torch.float32
        model = Qwen3ASRModel.from_pretrained(
            model_id,
            dtype=dtype,
            device_map=dev,
            max_inference_batch_size=args.batch_size,
            max_new_tokens=args.max_new_tokens,
        )
        print(f"[qwen3-asr] loaded {model_id} on {dev} ({dtype}) lang={args.language} in {time.perf_counter() - t0:.1f}s", flush=True)
        todo_sorted = sorted(todo, key=lambda r: float(r.get("duration") or 0.0))
        with args.cache.open("a", encoding="utf-8") as out:
            for b0 in range(0, len(todo_sorted), args.batch_size):
                batch = todo_sorted[b0:b0 + args.batch_size]
                paths = [r["audio_wsl"] for r in batch]
                res = model.transcribe(audio=paths, language=args.language)
                for r, item in zip(batch, res):
                    out.write(json.dumps({
                        "audio_sha256": r["audio_sha256"],
                        "id": r.get("id"),
                        "hyp": item.text.strip(),
                        "engine": "qwen3-asr",
                        "model": model_id,
                        "device": dev,
                        "dtype": str(dtype),
                        "language": args.language,
                    }, ensure_ascii=False) + "\n")
                out.flush()
                done_n = min(b0 + args.batch_size, len(todo_sorted))
                if done_n % 40 == 0 or done_n == len(todo_sorted):
                    print(f"[qwen3-asr] {done_n}/{len(todo_sorted)} elapsed={time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
