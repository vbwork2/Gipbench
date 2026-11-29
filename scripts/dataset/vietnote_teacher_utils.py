"""Windows-side orchestration and caching utilities for WSL ASR teachers."""

import json
import subprocess
from pathlib import Path
from typing import Dict, Iterable, List

from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import write_jsonl
from gipbench.core.paths import REPO

TEACHER_CACHE_DIR = REPO / "data/work/vietnote/corpus/teacher_cache"
WSL_PYTHON = "/home/goose/.venvs/gipbench-asr/bin/python"
WORKER_SCRIPT = REPO / "scripts/dataset/wsl_teacher_worker.py"

CACHE_FILES = {
    "qwen3-asr": TEACHER_CACHE_DIR / "qwen3_asr_0.6b.jsonl",
    "faster-whisper": TEACHER_CACHE_DIR / "fw_large_v3.jsonl",
}


def to_wsl_path(win_path: Path | str) -> str:
    p = Path(win_path).resolve()
    drv = p.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{p.relative_to(p.anchor).as_posix()}"


def load_teacher_cache(engine: str) -> Dict[str, Dict]:
    path = CACHE_FILES[engine]
    out: Dict[str, Dict] = {}
    if not path.is_file():
        return out
    with path.open("r", encoding="utf-8") as f:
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
                out[sha] = rec
    return out


def ensure_teacher_hyps(
    rows: Iterable[Dict],
    engine: str,
    tag: str = "batch",
    batch_size: int = 4,
    language: str | None = None,
    timeout_sec: int = 1800,
) -> Dict[str, str]:
    """Ensure every row (with _audio_path and audio_sha256) has a cached hypothesis for engine."""
    TEACHER_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = load_teacher_cache(engine)
    todo = []
    seen = set()
    all_shas = {}
    for r in rows:
        ap = Path(r["_audio_path"]).resolve()
        sha = r.get("audio_sha256") or sha256_file(ap)
        r["audio_sha256"] = sha
        all_shas[r["id"]] = sha
        if sha not in cache and sha not in seen:
            seen.add(sha)
            todo.append({
                "id": r["id"],
                "audio_sha256": sha,
                "audio_wsl": to_wsl_path(ap),
                "duration": float(r.get("duration") or 0.0),
            })

    if todo:
        chunk_size = 350 if engine == "faster-whisper" else len(todo)
        nv_base = "/home/goose/.venvs/gipbench-asr/lib/python3.11/site-packages/nvidia"
        ld_path = f"{nv_base}/cublas/lib:{nv_base}/cudnn/lib:{nv_base}/cuda_nvrtc/lib"
        for c_idx in range(0, len(todo), chunk_size):
            chunk = todo[c_idx:c_idx + chunk_size]
            req_path = TEACHER_CACHE_DIR / f"_req_{engine}_{tag}_{c_idx}.jsonl"
            write_jsonl(req_path, chunk)
            cmd = [
                "wsl", "-e", "env", f"LD_LIBRARY_PATH={ld_path}",
                WSL_PYTHON, to_wsl_path(WORKER_SCRIPT),
                "--engine", engine,
                "--manifest", to_wsl_path(req_path),
                "--cache", to_wsl_path(CACHE_FILES[engine]),
                "--batch-size", str(batch_size),
            ]
            if language is not None:
                cmd.extend(["--language", language])
            last_rc = 0
            for attempt in range(3):
                proc = subprocess.run(cmd, text=True, timeout=timeout_sec)
                last_rc = proc.returncode
                if last_rc == 0:
                    break
                print(f"[TEACHER RETRY] {engine} chunk={c_idx} attempt={attempt+1} rc={last_rc}; resetting WSL...", flush=True)
                subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
            if last_rc != 0:
                raise RuntimeError(f"WSL teacher {engine} failed after retries with code {last_rc}")
        cache = load_teacher_cache(engine)

    return {rid: cache[sha]["hyp"] for rid, sha in all_shas.items() if sha in cache}
