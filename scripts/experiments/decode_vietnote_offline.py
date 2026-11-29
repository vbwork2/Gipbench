#!/usr/bin/env python3
"""Resumable sherpa-onnx OfflineRecognizer decoder for VietNote with 20s chunking on >40s clips."""
import argparse
import json
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import sherpa_onnx
import soundfile as sf

from gipbench.core.manifest import read_jsonl
from gipbench.infer.decode import pick


def load_existing(path: Path, want_ids: set) -> Dict[str, Dict]:
    existing: Dict[str, Dict] = {}
    if not path.is_file():
        return existing
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rid = rec.get("id")
            if rid in want_ids and isinstance(rec.get("hyp"), str):
                existing[rid] = rec
    return existing


def decode_one_stream(rec: sherpa_onnx.OfflineRecognizer, sr: int, x: np.ndarray) -> str:
    s = rec.create_stream()
    s.accept_waveform(sr, np.ascontiguousarray(x, dtype="float32"))
    rec.decode_streams([s])
    return s.result.text.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bench", type=Path, required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--quantize", choices=["fp32", "int8"], default="fp32")
    ap.add_argument("--decoding-method", default="modified_beam_search")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--blank-penalty", type=float, default=0.0)
    ap.add_argument("--max-single-sec", type=float, default=40.0)
    ap.add_argument("--chunk-sec", type=float, default=20.0)
    args = ap.parse_args()

    rows = read_jsonl(str(args.bench))
    want_ids = {r["id"] for r in rows}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    hyps_path = args.out_dir / "hyps.jsonl"
    existing = load_existing(hyps_path, want_ids)

    pending = [r for r in rows if r["id"] not in existing]
    print(
        f"[VIETNOTE_OFFLINE] system={args.system} bench={args.bench.name} "
        f"total={len(rows)} existing={len(existing)} pending={len(pending)}",
        flush=True,
    )

    md = args.model_dir
    kw = dict(
        encoder=str(pick(md, "encoder", args.quantize)),
        decoder=str(pick(md, "decoder", args.quantize)),
        joiner=str(pick(md, "joiner", args.quantize)),
        tokens=str(md / "tokens.txt"),
        num_threads=args.threads,
        decoding_method=args.decoding_method,
        max_active_paths=args.beam,
        blank_penalty=args.blank_penalty,
    )

    chunked_ids: List[str] = []
    audio_sec = 0.0
    proc_sec = 0.0

    if pending:
        rec = sherpa_onnx.OfflineRecognizer.from_transducer(**kw)
        with open(hyps_path, "a", encoding="utf-8") as f:
            for idx, r in enumerate(pending, 1):
                rid = r["id"]
                x, sr = sf.read(r["_audio_path"], dtype="float32", always_2d=True)
                x = np.ascontiguousarray(x.mean(axis=1))
                dur = len(x) / sr
                audio_sec += dur

                t0 = time.perf_counter()
                if dur > args.max_single_sec:
                    step = int(round(args.chunk_sec * sr))
                    parts: List[str] = []
                    for start in range(0, len(x), step):
                        seg = x[start : start + step]
                        if len(seg) < int(0.05 * sr):
                            continue
                        txt = decode_one_stream(rec, sr, seg)
                        if txt:
                            parts.append(txt)
                    hyp = " ".join(parts).strip()
                    chunked_ids.append(rid)
                else:
                    hyp = decode_one_stream(rec, sr, x)
                proc_sec += time.perf_counter() - t0

                rec_out = {"id": rid, "hyp": hyp}
                existing[rid] = rec_out
                f.write(json.dumps(rec_out, ensure_ascii=False) + "\n")
                f.flush()
                if idx % 200 == 0 or idx == len(pending):
                    print(f"[VIETNOTE_OFFLINE] {args.system} {args.bench.name}: {idx}/{len(pending)}", flush=True)

    # Rewrite in deterministic manifest order
    total_audio_sec = sum(float(r.get("duration") or 0.0) for r in rows)
    with open(hyps_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(existing[r["id"]], ensure_ascii=False) + "\n")

    summ = {
        "system": args.system,
        "total_utts": len(rows),
        "newly_decoded_utts": len(pending),
        "total_audio_sec": round(total_audio_sec, 4),
        "audio_sec_newly_decoded": round(audio_sec, 4),
        "proc_sec_newly_decoded": round(proc_sec, 4),
        "rtf": round(proc_sec / audio_sec, 4) if audio_sec > 0 else None,
        "threads": args.threads,
        "max_single_sec": args.max_single_sec,
        "chunk_sec": args.chunk_sec,
        "chunked_ids": chunked_ids,
        "model_files": {k: kw[k] for k in ("encoder", "decoder", "joiner")},
    }
    (args.out_dir / "decode_summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[VIETNOTE_OFFLINE_DONE] {args.system} {args.bench.name} rtf={summ['rtf']} chunked={chunked_ids} -> {hyps_path}", flush=True)


if __name__ == "__main__":
    main()
