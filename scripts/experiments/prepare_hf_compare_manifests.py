#!/usr/bin/env python3
"""Extract locked fleurs_vi, vietmed, and gigaspeech2_vi subsets from external_v1_1 and verify 100% audio integrity."""
import json
import os
from collections import defaultdict
from pathlib import Path

from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import manifest_sha256, write_jsonl
from gipbench.core.paths import REPO

TARGETS = ("fleurs_vi", "vietmed", "gigaspeech2_vi")


def main() -> None:
    src_manifest = REPO / "data/benchmarks/external_v1_1/manifest.jsonl"
    out_dir = REPO / "data/work/vietnote/benchmarks/hf_compare/manifests"
    out_dir.mkdir(parents=True, exist_ok=True)

    src_sha = sha256_file(src_manifest)
    src_dir = src_manifest.parent

    buckets = defaultdict(list)
    with open(src_manifest, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            ds = row.get("dataset")
            if ds not in TARGETS:
                continue
            raw_audio = row.get("audio")
            if not raw_audio:
                raise ValueError(f"Missing audio field for {row.get('id')}")
            ap = Path(raw_audio) if Path(raw_audio).is_absolute() else (src_dir / raw_audio).resolve()
            if not ap.is_file():
                raise FileNotFoundError(f"Missing audio file on disk: {ap} (id={row.get('id')})")

            clean_row = dict(row)
            clean_row.pop("_audio_path", None)
            clean_row["audio"] = os.path.relpath(ap, out_dir).replace(os.sep, "/")
            buckets[ds].append(clean_row)

    meta = {
        "source_manifest": str(src_manifest),
        "source_manifest_file_sha256": src_sha,
        "datasets": {},
    }
    for ds in TARGETS:
        rows = buckets[ds]
        out_path = out_dir / f"{ds}.jsonl"
        write_jsonl(str(out_path), rows)
        hours = sum(float(r.get("duration") or 0.0) for r in rows) / 3600.0
        msha = manifest_sha256(rows)
        meta["datasets"][ds] = {
            "manifest": str(out_path),
            "n_utts": len(rows),
            "hours": round(hours, 4),
            "manifest_sha256": msha,
        }
        print(f"[PREP] {ds:16s}: {len(rows):5d} utts, {hours:.4f}h, manifest_sha256={msha[:16]} -> {out_path}", flush=True)

    meta_path = out_dir / "manifest_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[PREP_DONE] total={sum(len(buckets[d]) for d in TARGETS)} files verified -> {meta_path}", flush=True)


if __name__ == "__main__":
    main()
