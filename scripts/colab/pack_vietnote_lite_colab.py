#!/usr/bin/env python3
"""Pack a self-contained Drive/Colab bundle for S1 (zipformer-asr-lite) + S2 (vieneu-tts-lite A/B).

Includes only gipbench src, experiment scripts, TTS lexicon/templates, catalog/train-v1,
and Apache-2.0 VietNote-78M offline FP32 ONNX files (~295 MB). Contains ZERO bench/dev audio.

Usage:
  python scripts/colab/pack_vietnote_lite_colab.py --out C:/Users/goose/vietnote_lite_colab
  python scripts/colab/pack_vietnote_lite_colab.py --out C:/Users/goose/vietnote_lite_colab --dry-run
"""

import argparse
import datetime as dt
import hashlib
import json
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import List, Tuple

REPO = Path(__file__).resolve().parents[2]

EXPLICIT_FILES = [
    "scripts/experiments/decode_vietnote_lite.py",
    "scripts/dataset/vietnote_tts_lexicon_ab.py",
    "configs/dataset/synth/tts_lexicon.tsv",
    "configs/dataset/synth/tts_templates.tsv",
    "configs/dataset/reserved_terms_v1.txt",
    "configs/research/pro/zipformer_lite_parity.yaml",
    "configs/research/pro/tts_vieneu_v2.yaml",
    "configs/research/pro/hybrid_v21_trigger.yaml",
    "models/vietnote78/offline/fp32/encoder.onnx",
    "models/vietnote78/offline/fp32/decoder.onnx",
    "models/vietnote78/offline/fp32/joiner.onnx",
    "models/vietnote78/offline/fp32/tokens.txt",
    "models/vietnote78/README.md",
    "models/vietnote78/NOTICE",
    "models/vietnote78/model_card.json",
]

DIR_TREES = [
    "src/gipbench",
    "data/releases/catalog/train-v1",
]

FORBIDDEN_PREFIXES = (
    "data/dl/",
    "data/releases/bench/",
    "data/releases/dev/",
    "data/releases/pool/",
)

TOP_LEVEL = {
    "vietnote_lite_colab.ipynb": "scripts/colab/vietnote_lite_colab.ipynb",
    "README.md": "scripts/colab/VIETNOTE_LITE_COLAB_README.md",
}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _git_info() -> Tuple[str, str]:
    try:
        branch = subprocess.run(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True, check=True
        ).stdout.strip()
        return branch, commit
    except Exception:  # noqa: BLE001
        return "unknown", "unknown"


def collect_files() -> List[Tuple[Path, str]]:
    rels: List[str] = []
    for rel in EXPLICIT_FILES:
        p = REPO / rel
        if not p.is_file():
            raise SystemExit(f"Missing required file: {p}")
        rels.append(rel)
    for tree_rel in DIR_TREES:
        root = REPO / tree_rel
        if not root.is_dir():
            raise SystemExit(f"Missing required directory: {root}")
        for p in sorted(root.rglob("*")):
            if "__pycache__" in p.parts or p.suffix in (".pyc", ".lock"):
                continue
            if p.is_file():
                rels.append(p.relative_to(REPO).as_posix())
    for name, src_rel in TOP_LEVEL.items():
        p = REPO / src_rel
        if not p.is_file():
            raise SystemExit(f"Missing top-level template {p} (run make_lite_colab_notebook.py first?)")

    seen = set()
    items: List[Tuple[Path, str]] = []
    for rel in sorted(rels):
        if any(rel.startswith(bad) for bad in FORBIDDEN_PREFIXES):
            raise SystemExit(f"Forbidden bench/dev/pool path detected: {rel}")
        if rel not in seen:
            seen.add(rel)
            items.append((REPO / rel, rel))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="Output folder ready to upload to Google Drive MyDrive")
    ap.add_argument("--dry-run", action="store_true", help="Validate files and print plan without writing tar")
    args = ap.parse_args()

    out = Path(args.out)
    items = collect_files()
    branch, commit = _git_info()
    total_bytes = sum(p.stat().st_size for p, _ in items)

    summary = {
        "out": str(out),
        "branch": branch,
        "commit": commit,
        "file_count": len(items),
        "raw_mb": round(total_bytes / 1e6, 2),
        "contains_bench_audio": False,
        "files": [rel for _, rel in items],
    }

    if args.dry_run:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return

    out.mkdir(parents=True, exist_ok=True)
    tar_path = out / "vietnote_lite_colab.tar"
    with tarfile.open(tar_path, "w") as tf:
        for src, rel in items:
            tf.add(src, arcname=rel, recursive=False)

    for name, src_rel in TOP_LEVEL.items():
        shutil.copyfile(REPO / src_rel, out / name)

    meta = {
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "branch": branch,
        "commit": commit,
        "file_count": len(items),
        "tar_size": tar_path.stat().st_size,
        "tar_sha256": _sha256(tar_path),
        "contains_bench_audio": False,
        "model_dir": "models/vietnote78/offline/fp32",
        "catalog": "data/releases/catalog/train-v1/catalog.tsv",
    }
    (out / "bundle_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"out": str(out), **meta}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
