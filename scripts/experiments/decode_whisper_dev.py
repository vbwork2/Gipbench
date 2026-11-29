#!/usr/bin/env python3
"""Resumable Whisper-large-v3 (faster-whisper int8 CUDA) decoder for VietNote DEV manifests.

Matches GipBench Whisper settings:
  model=large-v3, device=cuda, compute_type=int8, language="vi",
  beam_size=5, vad_filter=False, condition_on_previous_text=False.
"""
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List


def read_jsonl(path: Path) -> List[Dict]:
    rows: List[Dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def resolve_audio_path(row: Dict, manifest_dir: Path) -> Path:
    raw = row.get("_audio_path") or row.get("audio")
    if not raw:
        raise ValueError(f"Missing audio path for id={row.get('id')}")
    p = Path(raw)
    if p.is_absolute():
        return p
    return (manifest_dir / p).resolve()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only-human-verified", action="store_true")
    ap.add_argument("--reuse-cache", type=Path, nargs="*", default=[])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--compute-type", default="int8")
    ap.add_argument("--model", default="large-v3")
    ap.add_argument("--language", default="vi")
    ap.add_argument("--beam-size", type=int, default=5)
    args = ap.parse_args()

    manifest_path = args.manifest.resolve()
    manifest_dir = manifest_path.parent
    rows = read_jsonl(manifest_path)
    if args.only_human_verified:
        rows = [r for r in rows if r.get("human_verified")]

    want_ids = {r["id"] for r in rows}

    # Load already-written records from --out for resumability
    existing: Dict[str, Dict] = {}
    if args.out.is_file():
        for rec in read_jsonl(args.out):
            rid = rec.get("id")
            if rid in want_ids and isinstance(rec.get("hyp"), str):
                existing[rid] = rec

    # Load reuse-cache files for missing IDs (only if non-empty hyp)
    reused_count = 0
    cache_map: Dict[str, str] = {}
    for cp in args.reuse_cache:
        if not cp.is_file():
            continue
        for rec in read_jsonl(cp):
            rid = rec.get("id")
            hyp = rec.get("hyp")
            if rid in want_ids and isinstance(hyp, str) and hyp.strip() and rid not in cache_map:
                cache_map[rid] = hyp.strip()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending: List[Dict] = []
    newly_reused: List[Dict] = []
    for r in rows:
        rid = r["id"]
        if rid in existing:
            continue
        if rid in cache_map:
            rec = {
                "id": rid,
                "hyp": cache_map[rid],
                "audio_s": float(r.get("duration") or 0.0),
                "decode_s": 0.0,
                "reused_cache": True,
            }
            existing[rid] = rec
            newly_reused.append(rec)
            reused_count += 1
        else:
            pending.append(r)

    if newly_reused:
        with open(args.out, "a", encoding="utf-8") as f:
            for rec in newly_reused:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()

    print(
        f"[WHISPER_DEV] manifest={manifest_path.name} total={len(rows)} "
        f"existing={len(existing) - reused_count} reused={reused_count} pending={len(pending)}",
        flush=True,
    )

    load_s = 0.0
    if pending:
        import torch
        from faster_whisper import WhisperModel

        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is False")

        t0 = time.perf_counter()
        model = WhisperModel(args.model, device=args.device, compute_type=args.compute_type)
        load_s = time.perf_counter() - t0
        print(f"[WHISPER_DEV] Loaded {args.model} ({args.device}/{args.compute_type}) in {load_s:.2f}s", flush=True)

        with open(args.out, "a", encoding="utf-8") as f:
            for idx, r in enumerate(pending, 1):
                rid = r["id"]
                ap_path = resolve_audio_path(r, manifest_dir)
                if not ap_path.is_file():
                    raise FileNotFoundError(f"Audio file not found: {ap_path}")
                td0 = time.perf_counter()
                segs, info = model.transcribe(
                    str(ap_path),
                    language=args.language,
                    beam_size=args.beam_size,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                hyp = " ".join(s.text.strip() for s in segs).strip()
                decode_s = time.perf_counter() - td0
                audio_s = float(r.get("duration") or getattr(info, "duration", 0.0) or 0.0)
                rec = {
                    "id": rid,
                    "hyp": hyp,
                    "audio_s": round(audio_s, 4),
                    "decode_s": round(decode_s, 4),
                }
                existing[rid] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if idx % 20 == 0 or idx == len(pending):
                    print(f"[WHISPER_DEV] {idx}/{len(pending)} decoded (last={decode_s:.2f}s for {audio_s:.2f}s)", flush=True)

    # Re-order output deterministically to match manifest order
    ordered = [existing[r["id"]] for r in rows]
    with open(args.out, "w", encoding="utf-8") as f:
        for rec in ordered:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    total_audio_s = sum(float(rec.get("audio_s") or 0.0) for rec in ordered)
    decoded_recs = [rec for rec in ordered if not rec.get("reused_cache")]
    decoded_audio_s = sum(float(rec.get("audio_s") or 0.0) for rec in decoded_recs)
    decoded_time_s = sum(float(rec.get("decode_s") or 0.0) for rec in decoded_recs)
    meta = {
        "manifest": str(manifest_path),
        "out": str(args.out.resolve()),
        "total_utts": len(ordered),
        "reused_utts": sum(1 for rec in ordered if rec.get("reused_cache")),
        "newly_decoded_utts": len(pending),
        "total_audio_s": round(total_audio_s, 3),
        "decoded_audio_s": round(decoded_audio_s, 3),
        "decode_s": round(decoded_time_s, 3),
        "rtf_decoded": round(decoded_time_s / decoded_audio_s, 4) if decoded_audio_s > 0 else None,
        "load_s": round(load_s, 3),
        "model": args.model,
        "device": args.device,
        "compute_type": args.compute_type,
        "language": args.language,
        "beam_size": args.beam_size,
        "vad_filter": False,
        "condition_on_previous_text": False,
    }
    meta_path = args.out.with_suffix(args.out.suffix + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[WHISPER_DEV_DONE] {args.out} ({len(ordered)} utts, RTF={meta['rtf_decoded']})", flush=True)


if __name__ == "__main__":
    main()
