#!/usr/bin/env python3
"""Decode a manifest with the GPU Zipformer-lite engine and emit token info (hyp, tokens, timestamps, ys_log_probs).

Example:
  ~/.venvs/gipbench-ft/bin/python scripts/experiments/decode_vietnote_lite.py \
      --model-dir models/vietnote78/offline/fp32 \
      --manifest data/work/vietnote/torch_checks/parity12.jsonl \
      --out /tmp/vietnote_lite_parity12/hyps.jsonl \
      --profile rtx3050_4gb --device auto \
      --parity-against data/work/vietnote/torch_checks/pytorch_offline_greedy.jsonl
"""

import argparse
import json
import time
from pathlib import Path

from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import read_jsonl
from gipbench.infer.adapters import build_adapter
from gipbench.infer.zipformer_lite.engine import VRAM_PROFILES


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", choices=sorted(VRAM_PROFILES), default="rtx3050_4gb")
    ap.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--window-s", type=float, default=30.0)
    ap.add_argument("--extra-s", type=float, default=2.0)
    ap.add_argument("--blank-penalty", type=float, default=0.0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--parity-against", help="Optional reference hyps.jsonl to count exact text mismatches")
    args = ap.parse_args()

    rows = read_jsonl(args.manifest)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    done = {}
    if out.exists():
        for r in read_jsonl(str(out)):
            done[r["id"]] = r

    cfg = {
        "engine": "zipformer_lite",
        "system": out.stem,
        "model": {"id": "VietNote-Zipformer-78M", "dir": str(Path(args.model_dir).resolve())},
        "inference_mode": "open_vocab",
        "batch": args.batch,
        "decode": {
            "profile": args.profile,
            "device": args.device,
            "window_s": args.window_s,
            "extra_s": args.extra_s,
            "blank_penalty": args.blank_penalty,
            "threads": args.threads,
        },
    }
    adapter = build_adapter(cfg, out.parent)
    pending = [r for r in rows if r["id"] not in done]
    print(f"[LITE] {out.name}: total={len(rows)}, resumed={len(done)}, pending={len(pending)}", flush=True)

    t_load = time.perf_counter()
    load_sec = 0.0
    proc_sec = 0.0
    audio_sec = 0.0
    if pending:
        adapter.load()
        load_sec = time.perf_counter() - t_load

    try:
        with open(out, "a", encoding="utf-8") as handle:
            for i in range(0, len(pending), args.batch):
                chunk = pending[i : i + args.batch]
                t0 = time.perf_counter()
                results = adapter.transcribe_batch_tokens([r["_audio_path"] for r in chunk])
                proc_sec += time.perf_counter() - t0
                for r, res in zip(chunk, results):
                    audio_sec += float(r.get("duration") or 0.0)
                    item = {
                        "id": r["id"],
                        "hyp": res["hyp"],
                        "tokens": res["tokens"],
                        "timestamps": res["timestamps"],
                        "ys_log_probs": res["ys_log_probs"],
                    }
                    done[r["id"]] = item
                    handle.write(json.dumps(item, ensure_ascii=False) + "\n")
                handle.flush()
                print(f"[LITE] {min(i + args.batch, len(pending))}/{len(pending)}", flush=True)
    finally:
        adapter.close()

    ordered = [done[r["id"]] for r in rows]
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ordered), encoding="utf-8")

    meta = {
        "manifest": args.manifest,
        "manifest_sha256": sha256_file(args.manifest),
        "model_dir": args.model_dir,
        "model_files": adapter.info.extra.get("model_files"),
        "ort_provider": adapter.info.extra.get("ort_provider"),
        "device": adapter.info.device,
        "decode": cfg["decode"],
        "n_utts": len(rows),
        "n_decoded_this_run": len(pending),
        "load_sec": round(load_sec, 3),
        "proc_sec": round(proc_sec, 3),
        "audio_sec": round(audio_sec, 3),
        "rtf": round(proc_sec / audio_sec, 6) if audio_sec else None,
        "hyps_sha256": sha256_file(out),
    }

    if args.parity_against:
        ref = {r["id"]: r["hyp"] for r in read_jsonl(args.parity_against)}
        diffs = [
            {"id": r["id"], "ref": ref[r["id"]], "hyp": r["hyp"]}
            for r in ordered
            if r["id"] in ref and ref[r["id"]] != r["hyp"]
        ]
        meta["parity_against"] = args.parity_against
        meta["parity_checked"] = sum(1 for r in ordered if r["id"] in ref)
        meta["parity_diff_count"] = len(diffs)
        meta["parity_diffs"] = diffs[:20]
        print(f"[LITE] parity vs {args.parity_against}: {meta['parity_checked'] - len(diffs)}/{meta['parity_checked']} match", flush=True)

    meta_path = Path(str(out) + ".meta.json")
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[LITE] wrote {out} (RTF={meta['rtf']}, meta={meta_path})", flush=True)


if __name__ == "__main__":
    main()
