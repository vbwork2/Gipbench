"""Audit remaining core_real_cs_vss utterances with faster-whisper large-v3 and build vss_cs_clean_tierA."""

import argparse
import json
import os
import re
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from gipbench.core import release as R
from gipbench.core.manifest import manifest_sha256, read_jsonl, write_jsonl
from gipbench.core.paths import REPO
from gipbench.core.tagging import auto_tag
from gipbench.core.textnorm import Catalog, normalize_hyp

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
POOLS_DIR = CORPUS_DIR / "pools"
CACHE_DIR = CORPUS_DIR / "teacher_cache"
WSL_ASR_PYTHON = "/home/goose/.venvs/gipbench-asr/bin/python"
WSL_ASR_LD_PATH = (
    "/home/goose/.venvs/gipbench-asr/lib/python3.11/site-packages/nvidia/cublas/lib:"
    "/home/goose/.venvs/gipbench-asr/lib/python3.11/site-packages/nvidia/cudnn/lib:"
    "/home/goose/.venvs/gipbench-asr/lib/python3.11/site-packages/nvidia/cuda_nvrtc/lib"
)
WORKER_SCRIPT = REPO / "scripts/dataset/wsl_teacher_worker.py"


def to_wsl(p: Path | str) -> str:
    r = Path(p).resolve()
    drv = r.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{r.relative_to(r.anchor).as_posix()}"


def _norm_en_spans(text_tagged: str, catalog: Catalog) -> List[str]:
    spans = re.findall(r"<en>([^<>]+)</en>", text_tagged or "")
    out = []
    for s in spans:
        toks = normalize_hyp(s, catalog, "strict")
        if toks:
            out.append(" ".join(toks))
    return out


def _load_cache_map(cache_path: Path) -> Dict[str, Dict]:
    out = {}
    if not cache_path.is_file():
        return out
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        sha = rec.get("audio_sha256")
        if sha and "hyp" in rec:
            out[sha] = rec
    return out


def _load_all_fw_cache() -> Dict[str, Dict]:
    merged = {}
    for p in sorted(CACHE_DIR.glob("*faster_whisper*.jsonl")) + sorted(CACHE_DIR.glob("fw_*.jsonl")):
        if p.name.startswith("_") or "todo" in p.name:
            continue
        merged.update(_load_cache_map(p))
    return merged


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-whisper", action="store_true", help="Only classify using existing cache")
    ap.add_argument("--beam-size", type=int, default=2)
    args = ap.parse_args()

    vss_dir = POOLS_DIR / "core_real_cs_vss"
    rows = read_jsonl(str(vss_dir / "manifest.jsonl"))
    fw_cache = _load_all_fw_cache()
    missing = [r for r in rows if r["audio_sha256"] not in fw_cache]
    print(f"[VSS_AUDIT] total={len(rows)} cached_fw={len(rows) - len(missing)} missing_fw={len(missing)}", flush=True)

    if missing and not args.skip_whisper:
        chk = subprocess.run(
            ["wsl", "-e", WSL_ASR_PYTHON, "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 2)"],
            capture_output=True, text=True,
        )
        if chk.returncode != 0:
            subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
            time.sleep(4)
        req_file = CACHE_DIR / "_req_vss_fw_todo.jsonl"
        req_rows = [
            {
                "id": r["id"],
                "audio_sha256": r["audio_sha256"],
                "audio_wsl": to_wsl(Path(r["_audio_path"]).resolve()),
                "duration": float(r["duration"]),
            }
            for r in missing
        ]
        write_jsonl(req_rows_path := req_file, req_rows)
        out_cache = CACHE_DIR / "vss_faster_whisper_large_v3.jsonl"
        cmd = [
            "wsl", "--cd", to_wsl(REPO), "-e", "env", f"LD_LIBRARY_PATH={WSL_ASR_LD_PATH}",
            WSL_ASR_PYTHON, to_wsl(WORKER_SCRIPT),
            "--engine", "faster-whisper",
            "--manifest", to_wsl(req_rows_path),
            "--cache", to_wsl(out_cache),
            "--model", "large-v3",
            "--language", "vi",
            "--beam-size", str(args.beam_size),
        ]
        subprocess.run(cmd, check=True)
        fw_cache = _load_all_fw_cache()

    catalog = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    tier_a_dir = POOLS_DIR / "vss_cs_clean_tierA"
    tier_a_dir.mkdir(parents=True, exist_ok=True)
    mismatch_dir = POOLS_DIR / "vss_cs_span_mismatch"
    mismatch_dir.mkdir(parents=True, exist_ok=True)

    tier_a_rows, mismatch_rows = [], []
    counts = {"human_tiny163": 0, "fw_exact_spans": 0, "fw_token_contained": 0, "span_mismatch": 0, "missing_fw": 0}
    for r in rows:
        sha = r["audio_sha256"]
        fw_rec = fw_cache.get(sha)
        ref_spans = _norm_en_spans(r.get("text_tagged") or r.get("text") or "", catalog)
        fw_hyp = fw_rec["hyp"].strip() if fw_rec else ""
        fw_norm_toks = set(normalize_hyp(fw_hyp, catalog, "strict")) if fw_hyp else set()
        fw_spans = _norm_en_spans(auto_tag(fw_hyp, catalog)["text_tagged"], catalog) if fw_hyp else []

        ref_en_toks = [t for sp_s in ref_spans for t in sp_s.split()]
        exact_spans = bool(ref_spans and fw_spans and all(sp_s in fw_spans for sp_s in ref_spans))
        token_contained = bool(ref_en_toks and all(t in fw_norm_toks for t in ref_en_toks))

        nr = dict(r)
        nr["fw_large_v3_hyp"] = fw_hyp
        nr["fw_spans"] = fw_spans
        if r.get("human_reviewed_tiny163"):
            reason = "human_tiny163"
            keep = True
        elif not fw_rec:
            reason = "missing_fw"
            keep = False
        elif exact_spans:
            reason = "fw_exact_spans"
            keep = True
        elif token_contained:
            reason = "fw_token_contained"
            keep = True
        else:
            reason = "span_mismatch"
            keep = False
        counts[reason] += 1
        nr["vss_audit_tier"] = reason
        if keep:
            nr["audio"] = os.path.relpath(Path(r["_audio_path"]).resolve(), tier_a_dir).replace(os.sep, "/")
            nr["mix_source"] = "vss_cs_clean_tierA"
            tier_a_rows.append(nr)
        else:
            nr["audio"] = os.path.relpath(Path(r["_audio_path"]).resolve(), mismatch_dir).replace(os.sep, "/")
            mismatch_rows.append(nr)

    write_jsonl(tier_a_dir / "manifest.jsonl", tier_a_rows)
    write_jsonl(mismatch_dir / "manifest.jsonl", mismatch_rows)
    summary = {
        "total_rows": len(rows),
        "tierA_rows": len(tier_a_rows),
        "tierA_hours": round(sum(float(r["duration"]) for r in tier_a_rows) / 3600.0, 4),
        "mismatch_rows": len(mismatch_rows),
        "mismatch_hours": round(sum(float(r["duration"]) for r in mismatch_rows) / 3600.0, 4),
        "counts": counts,
        "tierA_manifest_sha256": manifest_sha256(tier_a_rows),
    }
    (CORPUS_DIR / "vss_whisper_span_audit.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[VSS_AUDIT_DONE]", json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
