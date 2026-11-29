"""Empirical RTX 3050 Laptop (4 GiB) feasibility, stability & throughput probe using Icefall finetune.py."""

import argparse
import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Dict, List

from gipbench.core.paths import REPO

WSL_FT_PYTHON = "/home/goose/.venvs/gipbench-ft/bin/python"
PROBE_ROOT = REPO / "data/work/vietnote/probes/rtx3050_feasibility"
PROBE_MANIFEST_DIR = REPO / "data/work/vietnote/probes/rtx3050_manifests"
REPORT_PATH = REPO / "data/work/vietnote/corpus/rtx3050_probe_report.json"

LOGGED_CLI = REPO / "scripts/diagnostics/vietnote_logged_cli.py"
RECIPE_DIR = REPO / "data/work/vietnote/recipe"
FINETUNE_PY = RECIPE_DIR / "finetune.py"
ICEFALL_ROOT = REPO / "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
BPE_MODEL = REPO / "models/vietnote78/bpe.model"
PRETRAINED_PT = REPO / "models/vietnote78/pytorch/pretrained.pt"


def to_wsl(p: Path | str) -> str:
    r = Path(p).resolve()
    drv = r.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{r.relative_to(r.anchor).as_posix()}"


def _parse_probe_case(name: str, cfg: Dict, exp_dir: Path, log_text: str, rc: int, wall_sec: float) -> Dict:
    oom_scan_passed = ("Sanity check -- see if any of the batches in epoch 1 would cause OOM." in log_text) and (
        len(re.findall(r"Maximum memory allocated so far is (\d+)MB", log_text)) > 0
    )
    cuda_oom = ("CUDA out of memory" in log_text) or ("OutOfMemoryError" in log_text)
    grad_small_err = "Grad scale is small" in log_text or "GradScaleIsTooSmall" in log_text
    peak_matches = [int(x) for x in re.findall(r"Maximum memory allocated so far is (\d+)MB", log_text)]

    # Parse logged batch lines: Epoch 1, batch 3, loss[frames=575, loss=122.4, simple_loss=..., pruned_loss=...], ... lr: ..., [grad_scale: ...]
    step_losses: List[float] = []
    grad_scales: List[float] = []
    batch_Times: List[float] = []
    ts_lines = re.findall(
        r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}) INFO \[finetune\.py:\d+\] Epoch \d+, batch (\d+), loss\[([^\]]+)\],.*?lr:\s*([0-9.eE+-]+)(?:,\s*grad_scale:\s*([0-9.eE+-]+))?",
        log_text,
        flags=re.MULTILINE,
    )
    from datetime import datetime
    prev_ts = None
    for ts_s, b_s, loss_s, _lr_s, gs_s in ts_lines:
        dt = datetime.strptime(ts_s, "%Y-%m-%d %H:%M:%S,%f").timestamp()
        if prev_ts is not None and int(b_s) > 0:
            batch_Times.append(dt - prev_ts)
        prev_ts = dt
        m_loss = re.search(r"loss=([^\s,\]]+)", loss_s)
        if m_loss:
            try:
                step_losses.append(float(m_loss.group(1)))
            except ValueError:
                pass
        if gs_s:
            try:
                grad_scales.append(float(gs_s))
            except ValueError:
                pass

    # Exposure JSONL for exact batch audio seconds
    exp_files = sorted(exp_dir.glob("exposure-epoch-*.jsonl"))
    batch_secs: List[float] = []
    batch_cuts: List[int] = []
    for ef in exp_files:
        for line in ef.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            batch_secs.append(sum(float(c["seconds"]) for c in rec["cuts"]))
            batch_cuts.append(len(rec["cuts"]))

    dur_filter = {}
    df_path = exp_dir / "duration-filter.json"
    if df_path.is_file():
        dur_filter = json.loads(df_path.read_text(encoding="utf-8"))

    cuda_mem = {}
    cm_path = exp_dir / "cuda-memory.json"
    if cm_path.is_file():
        cuda_mem = json.loads(cm_path.read_text(encoding="utf-8"))

    finite_all = bool(step_losses) and all(v == v and abs(v) < 1e9 for v in step_losses)
    avg_sec_per_step = (sum(batch_Times) / len(batch_Times)) if batch_Times else None
    avg_batch_sec = (sum(batch_secs) / len(batch_secs)) if batch_secs else None
    kept_hours = dur_filter.get("after", {}).get("hours", 10.0039)
    est_steps_epoch = int(round((kept_hours * 3600.0) / avg_batch_sec)) if avg_batch_sec else None
    est_min_epoch = round((est_steps_epoch * avg_sec_per_step) / 60.0, 1) if (est_steps_epoch and avg_sec_per_step) else None

    peak_alloc_mb = round(cuda_mem["max_memory_allocated_bytes"] / 1048576.0, 1) if "max_memory_allocated_bytes" in cuda_mem else None
    peak_res_mb = round(cuda_mem["max_memory_reserved_bytes"] / 1048576.0, 1) if "max_memory_reserved_bytes" in cuda_mem else None

    return {
        "name": name,
        "config": cfg,
        "returncode": rc,
        "wall_seconds": round(wall_sec, 2),
        "oom_scan_passed": oom_scan_passed,
        "cuda_oom": cuda_oom,
        "grad_scale_warning": grad_small_err,
        "steps_completed": len(batch_secs) or len(step_losses),
        "peak_allocated_mb_scan": max(peak_matches) if peak_matches else None,
        "peak_allocated_mb_train": peak_alloc_mb,
        "peak_reserved_mb_train": peak_res_mb,
        "finite_all_steps": finite_all,
        "loss_first": round(step_losses[0], 3) if step_losses else None,
        "loss_last": round(step_losses[-1], 3) if step_losses else None,
        "loss_values": [round(x, 3) for x in step_losses],
        "grad_scales": grad_scales if grad_scales else None,
        "avg_sec_per_step": round(avg_sec_per_step, 3) if avg_sec_per_step else None,
        "avg_batch_audio_sec": round(avg_batch_sec, 2) if avg_batch_sec else None,
        "avg_cuts_per_batch": round(sum(batch_cuts) / len(batch_cuts), 2) if batch_cuts else None,
        "kept_after_filter": dur_filter.get("after", {}),
        "dropped_by_filter": dur_filter.get("dropped", {}),
        "estimated_steps_per_epoch": est_steps_epoch,
        "estimated_minutes_per_epoch": est_min_epoch,
        "passed": (rc == 0 and oom_scan_passed and not cuda_oom and finite_all and len(step_losses) >= cfg["max_steps"]),
        "log_tail": log_text[-1200:] if rc != 0 else "",
    }


def run_probe_case(name: str, use_fp16: int, max_duration: int, max_utt_duration: float, max_steps: int = 15) -> Dict:
    exp_dir = PROBE_ROOT / name
    if exp_dir.exists():
        shutil.rmtree(exp_dir, ignore_errors=True)
    exp_dir.mkdir(parents=True, exist_ok=True)

    pypath = ":".join([
        to_wsl(RECIPE_DIR),
        to_wsl(ICEFALL_ROOT),
        to_wsl(REPO / "src"),
        to_wsl(REPO / "models/vietnote78/upstream/src"),
    ])

    cmd = [
        "wsl", "--cd", to_wsl(REPO), "-e", "env", f"PYTHONPATH={pypath}",
        WSL_FT_PYTHON, to_wsl(LOGGED_CLI),
        "--min-utt-duration", "1.0",
        "--max-utt-duration", str(max_utt_duration),
        "--warm-step", "0",
        "--log-interval", "1",
        "--max-steps", str(max_steps),
        to_wsl(FINETUNE_PY),
        "--world-size", "1", "--seed", "0",
        "--exp-dir", to_wsl(exp_dir),
        "--manifest-dir", to_wsl(PROBE_MANIFEST_DIR),
        "--bpe-model", to_wsl(BPE_MODEL),
        "--num-epochs", "1", "--start-epoch", "1",
        "--do-finetune", "1", "--finetune-ckpt", to_wsl(PRETRAINED_PT),
        "--num-encoder-layers", "2,2,3,4,3,2",
        "--encoder-dim", "192,256,384,512,384,256",
        "--feedforward-dim", "512,768,1024,1536,1024,768",
        "--decoder-dim", "512", "--joiner-dim", "512",
        "--causal", "1", "--chunk-size", "16,32,64,-1",
        "--left-context-frames", "64,128,256,-1",
        "--use-fp16", str(use_fp16), "--use-mux", "0",
        "--bucketing-sampler", "1", "--num-buckets", "8", "--drop-last", "0", "--num-workers", "2",
        "--max-duration", str(max_duration),
        "--on-the-fly-feats", "1", "--enable-spec-aug", "1", "--enable-musan", "0",
        "--tensorboard", "0",
        "--save-every-n", "999999", "--keep-last-k", "1",
        "--base-lr", "0.0005", "--lr-batches", "100000", "--lr-epochs", "100",
    ]
    print(f"\n[PROBE] starting {name}: fp16={use_fp16} max_duration={max_duration} max_utt={max_utt_duration}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=420)
    wall = time.time() - t0
    log_text = proc.stdout + "\n" + proc.stderr
    (exp_dir / "probe_console.log").write_text(log_text, encoding="utf-8")

    # Also read finetune.py log-train-* if created
    train_logs = sorted((exp_dir / "log").glob("log-train-*")) if (exp_dir / "log").is_dir() else []
    full_log = "\n".join([log_text] + [p.read_text(encoding="utf-8", errors="replace") for p in train_logs])

    res = _parse_probe_case(
        name,
        {"use_fp16": bool(use_fp16), "max_duration": max_duration, "max_utt_duration": max_utt_duration, "max_steps": max_steps},
        exp_dir, full_log, proc.returncode, wall,
    )

    # Immediately remove large .pt checkpoints to protect disk budget (keep logs/JSON)
    for pt in exp_dir.glob("*.pt"):
        pt.unlink(missing_ok=True)

    print(
        f"[PROBE_RES] {name}: passed={res['passed']} rc={res['returncode']} "
        f"alloc_mb={res['peak_allocated_mb_train']} res_mb={res['peak_reserved_mb_train']} "
        f"steps={res['steps_completed']} sec/step={res['avg_sec_per_step']} "
        f"batch_s={res['avg_batch_audio_sec']} est_min/epoch={res['estimated_minutes_per_epoch']}",
        flush=True,
    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-steps", type=int, default=12)
    args = ap.parse_args()

    subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
    cases = []

    # Probe A: FP32 max_duration=32 (baseline safe zone from V02 memory_serial)
    cases.append(run_probe_case("fp32_dur32_utt32", 0, 32, 32.0, args.max_steps))

    # Probe B: FP16 max_duration=32
    cases.append(run_probe_case("fp16_dur32_utt32", 1, 32, 32.0, args.max_steps))

    # Probe C: FP16 max_duration=48
    c_res = run_probe_case("fp16_dur48_utt32", 1, 48, 32.0, args.max_steps)
    cases.append(c_res)

    # Probe D: FP16 max_duration=64 if dur48 passed; if dur32/48 failed on >20s utt, test max_utt=20.0 boundary
    if c_res["passed"]:
        d_res = run_probe_case("fp16_dur64_utt32", 1, 64, 32.0, args.max_steps)
        cases.append(d_res)
    else:
        cases.append(run_probe_case("fp16_dur48_utt20", 1, 48, 20.0, args.max_steps))

    # Query GPU info inside WSL cleanly
    gpu_proc = subprocess.run(
        ["wsl", "-e", WSL_FT_PYTHON, "-c",
         "import torch; print(torch.cuda.get_device_name(0), torch.cuda.get_device_properties(0).total_memory, torch.__version__)"],
        capture_output=True, text=True,
    )
    report = {
        "environment": {
            "wsl_python": WSL_FT_PYTHON,
            "gpu_probe": gpu_proc.stdout.strip(),
            "mixture": "conventional_real_cs_local (10.0039h, 4841 cuts)",
            "gradient_accumulation_supported_in_recipe": False,
            "note": "Upstream Icefall finetune.py steps optimizer every batch; no gradient accumulation without recipe rewrite.",
        },
        "cases": cases,
    }
    REPORT_PATH.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[REPORT] saved -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
