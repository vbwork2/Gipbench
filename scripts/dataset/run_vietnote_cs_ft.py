"""Unified local RTX 3050 WSL2 runner for VietNote CS fine-tuning, WiSE-FT, Model Soup, GPU screening, and ONNX confirmation."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

import yaml

from gipbench.bench.evaluate import score_rows, scorer_code_sha256
from gipbench.core import release as R
from gipbench.core.evalstats import paired_bootstrap
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import manifest_sha256, read_jsonl, write_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.textnorm import Catalog, plain_text

sys.path.insert(0, str(REPO / "models/vietnote78/upstream/src"))
from vnasr.text import normalize_text  # noqa: E402

sys.path.insert(0, str(REPO / "scripts/diagnostics"))
from vietnote_diag_ft_eval import score_records  # noqa: E402

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
EVAL_DIR = CORPUS_DIR / "eval"
WSL_FT_PYTHON = "/home/goose/.venvs/gipbench-ft/bin/python"
WIN_PYTHON = str(REPO / ".venv/gipbench-win/Scripts/python.exe")
LOGGED_CLI = REPO / "scripts/diagnostics/vietnote_logged_cli.py"
RECIPE_DIR = REPO / "data/work/vietnote/recipe"
FINETUNE_PY = RECIPE_DIR / "finetune.py"
ICEFALL_ROOT = REPO / "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
ICEFALL_TAR = REPO / "models/vietnote78/upstream/icefall/9c966762e058bd7ba79d9da71e42fc06b64b703e.tar.gz"
BPE_MODEL = REPO / "models/vietnote78/bpe.model"
PRETRAINED_PT = REPO / "models/vietnote78/pytorch/pretrained.pt"
_SP_SUFFIX_RE = re.compile(r"_sp\d+(?:\.\d+)?$")


def to_wsl(p: Path | str) -> str:
    r = Path(p).resolve()
    drv = r.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{r.relative_to(r.anchor).as_posix()}"


def _ensure_wsl_cuda() -> None:
    for attempt in (1, 2):
        chk = subprocess.run(
            ["wsl", "-e", WSL_FT_PYTHON, "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 2)"],
            capture_output=True, text=True,
        )
        if chk.returncode == 0:
            return
        if attempt == 1:
            print("[CUDA] WSL CUDA unavailable, restarting WSL...", flush=True)
            subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
            time.sleep(4)
    raise RuntimeError("WSL CUDA unavailable after wsl --shutdown")


def _prepare_manifests(mixture_dir: Path, work_dir: Path) -> Tuple[Path, Path]:
    from lhotse import CutSet, Recording, SupervisionSegment

    manifest_dir = work_dir / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    train_gz = manifest_dir / "train.jsonl.gz"
    valid_gz = manifest_dir / "valid.jsonl.gz"

    train_jsonl = mixture_dir / "train.jsonl"
    if not train_jsonl.is_file():
        raise FileNotFoundError(f"Missing mixture train.jsonl: {train_jsonl}")
    shutil.copyfile(train_jsonl, work_dir / "train.jsonl")

    if not train_gz.is_file():
        cached_wsl_cuts = mixture_dir / "wsl_train_cuts.jsonl.gz"
        if cached_wsl_cuts.is_file():
            shutil.copyfile(cached_wsl_cuts, train_gz)
        else:
            rows = read_jsonl(str(train_jsonl))
            cuts = []
            for r in rows:
                ap = Path(r["_audio_path"]).resolve()
                if not ap.is_file():
                    raise FileNotFoundError(f"Missing audio {ap}")
                rec = Recording.from_file(ap, recording_id=r["id"])
                for src in rec.sources:
                    src.source = to_wsl(ap)
                cut = rec.to_cut()
                if cut.sampling_rate != 16000:
                    cut = cut.resample(16000)
                txt = normalize_text(plain_text(r.get("text_tagged") or r.get("text") or ""))
                cut.supervisions = [SupervisionSegment(id=r["id"], recording_id=rec.id, start=0.0, duration=cut.duration, text=txt)]
                cuts.append(cut)
            CutSet.from_cuts(cuts).to_file(cached_wsl_cuts)
            shutil.copyfile(cached_wsl_cuts, train_gz)

    if not valid_gz.is_file():
        dh_dev = read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))[:24]
        vcuts = []
        for r in dh_dev:
            ap = Path(r["_audio_path"]).resolve()
            rec = Recording.from_file(ap, recording_id=r["id"])
            for src in rec.sources:
                src.source = to_wsl(ap)
            cut = rec.to_cut()
            if cut.sampling_rate != 16000:
                cut = cut.resample(16000)
            txt = normalize_text(plain_text(r.get("text_tagged") or r.get("text") or ""))
            cut.supervisions = [SupervisionSegment(id=r["id"], recording_id=rec.id, start=0.0, duration=cut.duration, text=txt)]
            vcuts.append(cut)
        CutSet.from_cuts(vcuts).to_file(valid_gz)

    # Assert 16kHz uniformity in WSL before training starts
    sr_chk = subprocess.run(
        [
            "wsl", "-e", WSL_FT_PYTHON, "-c",
            "from lhotse import CutSet; "
            f"cs=CutSet.from_file('{to_wsl(train_gz)}'); "
            "bad=[c.id for c in cs if c.sampling_rate!=16000]; "
            "assert not bad, f'Non-16kHz cuts: {bad[:5]}'; "
            "print('16kHz verified cuts:', len(cs))",
        ],
        capture_output=True, text=True, check=True,
    )
    print("[PREP]", sr_chk.stdout.strip(), flush=True)
    return train_gz, valid_gz


def _parse_log_stats(log_text: str) -> Dict:
    steps = []
    pat = re.compile(
        r"Epoch (\d+), batch (\d+), loss\[([^\]]+)\].*?lr:\s*([0-9.eE+-]+)(?:,\s*grad_scale:\s*([0-9.eE+-]+))?"
    )
    for m in pat.finditer(log_text):
        ep, b, loss_body, lr, gs = m.groups()
        def _grab(key: str):
            km = re.search(rf"\b{key}=([0-9.eE+-]+)", loss_body)
            return float(km.group(1)) if km else None
        steps.append({
            "epoch": int(ep),
            "batch": int(b),
            "frames": _grab("frames"),
            "loss": _grab("loss"),
            "simple_loss": _grab("simple_loss"),
            "pruned_loss": _grab("pruned_loss"),
            "lr": float(lr),
            "grad_scale": float(gs) if gs else None,
        })
    finite_all = bool(steps) and all(
        s[k] is not None and abs(s[k]) < 1e9 and s[k] == s[k]
        for s in steps
        for k in ("loss", "simple_loss", "pruned_loss")
    )
    return {
        "logged_points": len(steps),
        "first_step": steps[0] if steps else None,
        "last_step": steps[-1] if steps else None,
        "finite_all_logged": finite_all,
        "grad_scale_warning": ("Grad scale is small" in log_text or "GradScaleIsTooSmall" in log_text),
    }


def cmd_train(args) -> None:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    work_dir = args.out.resolve()
    exp_dir = work_dir / "exp"
    weights_dir = work_dir / "weights"

    free_gib = shutil.disk_usage("D:/").free / (1024 ** 3)
    if free_gib < 5.0:
        raise RuntimeError(f"Insufficient free disk on D: {free_gib:.2f} GiB < 5.0 GiB")

    _ensure_wsl_cuda()
    work_dir.mkdir(parents=True, exist_ok=True)
    if exp_dir.exists():
        shutil.rmtree(exp_dir, ignore_errors=True)
    exp_dir.mkdir(parents=True, exist_ok=True)
    weights_dir.mkdir(parents=True, exist_ok=True)

    mix_dir = (REPO / cfg["corpus"]["mixture_dir"]).resolve()
    _prepare_manifests(mix_dir, work_dir)

    tr = cfg["train"]
    dur_f = tr.get("duration_filter", {})
    use_fp16 = "1" if tr.get("use_fp16", True) else "0"
    freeze_modules = str(tr.get("freeze_modules") or "")
    encoder_lr_scale = float(tr.get("encoder_lr_scale", 1.0))
    warm_step = int(tr.get("warm_step", 0))
    num_epochs = 1 if args.max_steps else int(tr.get("num_epochs", 3))
    save_every_n = 999999 if args.max_steps else int(tr.get("save_every_n", 450))
    log_interval = 1 if args.max_steps else 50

    pypath = ":".join([
        to_wsl(RECIPE_DIR),
        to_wsl(ICEFALL_ROOT),
        to_wsl(REPO / "src"),
        to_wsl(REPO / "models/vietnote78/upstream/src"),
    ])

    cmd = [
        "wsl", "--cd", to_wsl(REPO), "-e", "env", f"PYTHONPATH={pypath}",
        WSL_FT_PYTHON, to_wsl(LOGGED_CLI),
        "--require-cuda",
        "--min-utt-duration", str(dur_f.get("min_utt_duration", 1.0)),
        "--max-utt-duration", str(dur_f.get("max_utt_duration", 32.0)),
        "--warm-step", str(warm_step),
        "--log-interval", str(log_interval),
        "--encoder-lr-scale", str(encoder_lr_scale),
        "--compact-weights-dir", to_wsl(weights_dir),
        "--prune-full-ckpts",
        *(["--freeze-modules", freeze_modules] if freeze_modules else []),
        *(["--max-steps", str(args.max_steps)] if args.max_steps else []),
        to_wsl(FINETUNE_PY),
        "--world-size", "1",
        "--seed", str(tr.get("seed", 0)),
        "--exp-dir", to_wsl(exp_dir),
        "--manifest-dir", to_wsl(work_dir / "manifests"),
        "--bpe-model", to_wsl(BPE_MODEL),
        "--num-epochs", str(num_epochs),
        "--start-epoch", "1",
        "--do-finetune", "1",
        "--finetune-ckpt", to_wsl(PRETRAINED_PT),
        "--num-encoder-layers", "2,2,3,4,3,2",
        "--encoder-dim", "192,256,384,512,384,256",
        "--feedforward-dim", "512,768,1024,1536,1024,768",
        "--decoder-dim", "512", "--joiner-dim", "512",
        "--causal", "1", "--chunk-size", "16,32,64,-1",
        "--left-context-frames", "64,128,256,-1",
        "--use-fp16", use_fp16,
        "--use-mux", "0",
        "--bucketing-sampler", "1",
        "--num-buckets", str(tr.get("num_buckets", 8)),
        "--drop-last", "0",
        "--num-workers", str(tr.get("num_workers", 2)),
        "--max-duration", str(tr.get("max_duration", 48)),
        "--on-the-fly-feats", "1",
        "--enable-spec-aug", "1",
        "--enable-musan", "0",
        "--tensorboard", "0",
        "--save-every-n", str(save_every_n),
        "--keep-last-k", "1",
        "--base-lr", str(tr.get("base_lr", 0.0005)),
        "--lr-batches", str(tr.get("lr_batches", 100000)),
        "--lr-epochs", str(tr.get("lr_epochs", 100)),
    ]

    print(f"[TRAIN] {cfg['name']} -> {work_dir} (D: free={free_gib:.2f} GiB)...", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=7200)
    wall = round(time.time() - t0, 2)
    log_text = proc.stdout + "\n" + proc.stderr
    train_logs = sorted((exp_dir / "log").glob("log-train-*")) if (exp_dir / "log").is_dir() else []
    full_log = "\n".join([log_text] + [p.read_text(encoding="utf-8", errors="replace") for p in train_logs])
    (work_dir / "train.log").write_text(full_log, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"Training failed (rc={proc.returncode}):\n{full_log[-2500:]}")

    # Remove any remaining full checkpoint in exp_dir to save disk
    for pt in list(exp_dir.glob("epoch-*.pt")) + list(exp_dir.glob("checkpoint-*.pt")):
        pt.unlink(missing_ok=True)

    meta_rows = {r["id"]: r for r in read_jsonl(str(work_dir / "train.jsonl"))}
    tot_steps = 0
    tot_sec = 0.0
    by_source_sec = defaultdict(float)
    by_cat_sec = defaultdict(float)
    unique_recs = set()
    for ef in sorted(exp_dir.glob("exposure-epoch-*.jsonl")):
        for line in ef.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tot_steps += 1
            for c in rec["cuts"]:
                sec = float(c["seconds"])
                tot_sec += sec
                base_id = c.get("base_recording_id") or _SP_SUFFIX_RE.sub("", str(c["recording_id"]))
                unique_recs.add(base_id)
                mr = meta_rows.get(base_id, {})
                by_source_sec[mr.get("mix_source", mr.get("dataset", "unknown"))] += sec
                by_cat_sec[mr.get("mix_category", mr.get("utterance_type", "unknown"))] += sec

    cuda_mem = json.loads((exp_dir / "cuda-memory.json").read_text(encoding="utf-8")) if (exp_dir / "cuda-memory.json").is_file() else {}
    dur_filter = json.loads((exp_dir / "duration-filter.json").read_text(encoding="utf-8")) if (exp_dir / "duration-filter.json").is_file() else {}
    adapt_sum = json.loads((exp_dir / "adaptation-summary.json").read_text(encoding="utf-8")) if (exp_dir / "adaptation-summary.json").is_file() else {}

    ckpts_meta = {}
    for pt in sorted(weights_dir.glob("*.pt")):
        ckpts_meta[pt.stem] = {
            "path": pt.relative_to(REPO).as_posix(),
            "sha256": sha256_file(pt),
            "size_mb": round(pt.stat().st_size / 1048576.0, 2),
        }

    report = {
        "experiment": cfg["name"],
        "config": str(args.config.resolve().relative_to(REPO)).replace("\\", "/"),
        "wall_seconds": wall,
        "peak_allocated_mb": round(cuda_mem.get("max_memory_allocated_bytes", 0) / 1048576.0, 1),
        "peak_reserved_mb": round(cuda_mem.get("max_memory_reserved_bytes", 0) / 1048576.0, 1),
        "disk_d_free_gib_after": round(shutil.disk_usage("D:/").free / (1024 ** 3), 2),
        "duration_filter": dur_filter,
        "adaptation_summary": adapt_sum,
        "log_stats": _parse_log_stats(full_log),
        "actual_exposure": {
            "total_optimizer_steps": tot_steps,
            "unique_recordings_seen": len(unique_recs),
            "total_audio_hours_consumed": round(tot_sec / 3600.0, 4),
            "by_source_hours": {k: round(v / 3600.0, 4) for k, v in by_source_sec.items()},
            "by_category_hours": {k: round(v / 3600.0, 4) for k, v in by_cat_sec.items()},
        },
        "compact_checkpoints": ckpts_meta,
    }
    (work_dir / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[TRAIN_DONE] {cfg['name']} in {wall}s | peak_res={report['peak_reserved_mb']}MB | free_D={report['disk_d_free_gib_after']}GiB", flush=True)


def cmd_wise(args) -> None:
    alphas = [float(a) for a in args.alphas]
    cmd = [
        WIN_PYTHON, "-m", "gipbench.model.select.interpolate_ckpt",
        "--base", str(args.base),
        "--ft", str(args.ft),
        "--alphas", *[str(a) for a in alphas],
        "--out-dir", str(args.out),
        "--ft-key", "model",
    ]
    subprocess.run(cmd, cwd=REPO, check=True)


def cmd_soup(args) -> None:
    import torch

    items = []
    for spec in args.ckpts:
        path_s, _, w_s = spec.rpartition(":")
        if not path_s:
            path_s, w_s = spec, "1.0"
        items.append((Path(path_s), float(w_s)))
    w_sum = sum(w for _, w in items)
    if w_sum <= 0:
        raise ValueError("Soup weights must sum to > 0")
    weights = [w / w_sum for _, w in items]

    acc = {}
    dtypes = {}
    with torch.no_grad():
        for idx, ((ckpt_p, _), w) in enumerate(zip(items, weights)):
            sd = torch.load(ckpt_p, map_location="cpu", weights_only=False)
            if isinstance(sd, dict) and "model" in sd:
                sd = sd["model"]
            if idx > 0 and set(sd.keys()) != set(acc.keys()):
                raise ValueError(f"State keys mismatch in soup: {ckpt_p}")
            for k, v in sd.items():
                if v.is_floating_point():
                    term = v.to(torch.float64) * w
                    acc[k] = term if idx == 0 else acc[k] + term
                elif idx == 0:
                    acc[k] = v.clone()
                dtypes[k] = v.dtype
        for k in list(acc.keys()):
            if torch.is_tensor(acc[k]) and acc[k].is_floating_point():
                acc[k] = acc[k].to(dtypes[k])

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": acc, "soup_sources": [{"path": str(p), "weight": w} for (p, _), w in zip(items, weights)]}, args.out)
    print(f"[SOUP] wrote {args.out} ({len(items)} checkpoints)", flush=True)


def _load_screen_devs() -> Dict[str, List[Dict]]:
    strat300 = read_jsonl(str(REPO / "data/work/vietnote/ve01/dev_v2_vi_strat300.jsonl"))
    interim_cs = read_jsonl(str(R.resolve("dev/dev_interim_cs@1").manifest))
    disjoint_all = read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl"))
    cs_verified = [r for r in disjoint_all if r.get("human_verified")]
    dh_vi = read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))
    for rows in (strat300, interim_cs, cs_verified, dh_vi):
        for r in rows:
            ap = Path(r["_audio_path"]).resolve()
            if not ap.is_file():
                raise FileNotFoundError(f"Missing dev audio: {ap}")
            r.setdefault("speaker", r.get("channel") or r.get("source") or "spk")
    return {
        "dev_v2_vi_strat300": strat300,
        "dev_interim_cs": interim_cs,
        f"dev_diag_cs_verified_{len(cs_verified)}": cs_verified,
        "dev_diag_datahive_conv_vi": dh_vi,
    }


def cmd_screen(args) -> None:
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    datasets = _load_screen_devs()

    specs: List[Tuple[str, Path]] = [("epoch_0_pretrained", PRETRAINED_PT)]
    if args.run_dir:
        rd = args.run_dir.resolve()
        for pt in sorted((rd / "weights").glob("*.pt")):
            specs.append((pt.stem, pt))
        if (rd / "wise").is_dir():
            for a_dir in sorted((rd / "wise").iterdir()):
                pt = a_dir / "epoch-1.pt"
                if pt.is_file():
                    specs.append((f"wise_{a_dir.name}", pt))
    for s in args.ckpt or []:
        lbl, p_s = s.split("=", 1)
        specs.append((lbl, Path(p_s).resolve()))

    # Deduplicate labels preserving order
    seen_lbl, unique_specs = set(), []
    for lbl, p in specs:
        if lbl in seen_lbl:
            continue
        if not p.is_file():
            raise FileNotFoundError(p)
        seen_lbl.add(lbl)
        unique_specs.append((lbl, p))

    eval_manifest = out_dir / "all_dev_for_wsl.jsonl"
    all_rows_wsl = []
    seen_ap = set()
    for rows in datasets.values():
        for r in rows:
            ap = str(Path(r["_audio_path"]).resolve())
            if ap not in seen_ap:
                seen_ap.add(ap)
                all_rows_wsl.append({"audio_wsl": to_wsl(ap), "duration": float(r["duration"])})
    write_jsonl(eval_manifest, all_rows_wsl)

    hyps_dir = out_dir / "hyps"
    hyps_dir.mkdir(parents=True, exist_ok=True)
    shared_pre_hyp = REPO / "data/work/vietnote/runs/_shared_screen_cache/epoch_0_pretrained.jsonl"
    if not (hyps_dir / "epoch_0_pretrained.jsonl").is_file() and shared_pre_hyp.is_file():
        shutil.copyfile(shared_pre_hyp, hyps_dir / "epoch_0_pretrained.jsonl")
    to_decode = [(lbl, p) for lbl, p in unique_specs if not (hyps_dir / f"{lbl}.jsonl").is_file()]
    if to_decode:
        subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
        time.sleep(3)
        _ensure_wsl_cuda()
        pypath = ":".join([
            to_wsl(RECIPE_DIR),
            to_wsl(ICEFALL_ROOT),
            to_wsl(REPO / "src"),
            to_wsl(REPO / "models/vietnote78/upstream/src"),
        ])
        ckpt_args = []
        for lbl, p in to_decode:
            ckpt_args.extend(["--ckpt", f"{lbl}={to_wsl(p)}"])
        cmd = [
            "wsl", "--cd", to_wsl(REPO), "-e", "env", f"PYTHONPATH={pypath}",
            WSL_FT_PYTHON, to_wsl(REPO / "scripts/dataset/wsl_ve02a_decode.py"),
            "--manifest", to_wsl(eval_manifest),
            "--bpe-model", to_wsl(BPE_MODEL),
            "--out-dir", to_wsl(hyps_dir),
            "--batch-seconds", "32.0",
            *ckpt_args,
        ]
        subprocess.run(cmd, check=True)
        if (hyps_dir / "epoch_0_pretrained.jsonl").is_file() and not shared_pre_hyp.is_file():
            shared_pre_hyp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(hyps_dir / "epoch_0_pretrained.jsonl", shared_pre_hyp)

    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")
    results = {}
    cs_disjoint_key = [k for k in datasets if k.startswith("dev_diag_cs_verified_")][0]
    for lbl, p in unique_specs:
        hyp_by_wsl = {rec["audio_wsl"]: rec["hyp"] for rec in read_jsonl(str(hyps_dir / f"{lbl}.jsonl"))}
        results[lbl] = {"ckpt": str(p)}
        for ds_name, rows in datasets.items():
            records = [{"id": r["id"], "duration": float(r["duration"]), "hyp": hyp_by_wsl[to_wsl(r["_audio_path"])]} for r in rows]
            results[lbl][ds_name] = score_records(rows, records, cat, prof)

    base_vi = results["epoch_0_pretrained"]["dev_v2_vi_strat300"]["wer"]
    base_hall = results["epoch_0_pretrained"]["dev_v2_vi_strat300"].get("en_hallucination_per100") or 0.0
    pareto = []
    for lbl, _ in unique_specs:
        vi = results[lbl]["dev_v2_vi_strat300"]
        it = results[lbl]["dev_interim_cs"]
        dj = results[lbl][cs_disjoint_key]
        dh = results[lbl]["dev_diag_datahive_conv_vi"]
        d_vi = round(vi["wer"] - base_vi, 2)
        d_hall = round((vi.get("en_hallucination_per100") or 0.0) - base_hall, 2)
        row = {
            "label": lbl,
            "vi_wer": round(vi["wer"], 2),
            "delta_vi_pp": d_vi,
            "hall_per100": round(vi.get("en_hallucination_per100") or 0.0, 2),
            "delta_hall": d_hall,
            "dh_vi_wer": round(dh["wer"], 2),
            "interim_cs_wer": round(it["cs_wer"], 2),
            "interim_recall": round(it["term_recall"], 2),
            "interim_boundary_ins": round(it.get("boundary_ins_rate") or 0.0, 2),
            "disjoint_cs_wer": round(dj["cs_wer"], 2),
            "disjoint_recall": round(dj["term_recall"], 2),
            "retention_ok": d_vi <= 0.30,
        }
        pareto.append(row)
        print(
            f"[SCREEN] {lbl:20s} | VI={row['vi_wer']:5.2f}% ({d_vi:+5.2f}) | hall={row['hall_per100']:4.2f} | "
            f"DH={row['dh_vi_wer']:5.2f}% | IntCS={row['interim_cs_wer']:5.2f}% R={row['interim_recall']:5.2f}% | "
            f"DisjCS={row['disjoint_cs_wer']:5.2f}% R={row['disjoint_recall']:5.2f}% | ok={row['retention_ok']}",
            flush=True,
        )

    out_report = {
        "decode_protocol": "PyTorch CUDA offline greedy search (chunk_size=-1, left_context=-1), gipbench_strict_v1",
        "scorer_code_sha256": scorer_code_sha256(),
        "pareto": pareto,
        "results": results,
    }
    (out_dir / "screen_report.json").write_text(json.dumps(out_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SCREEN_DONE] -> {out_dir / 'screen_report.json'}", flush=True)


def cmd_confirm(args) -> None:
    sys.path.insert(0, str(REPO / "scripts/diagnostics"))
    from vietnote_parity import decode as sherpa_decode

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    export_dir = out_dir / "export"

    if not (export_dir / "export.json").is_file():
        if export_dir.exists():
            shutil.rmtree(export_dir, ignore_errors=True)
        subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
        time.sleep(2)
        reexport_cmd = [
            "wsl", "--cd", to_wsl(REPO), "-e", "env",
            f"PYTHONPATH={to_wsl(REPO / 'src')}",
            WSL_FT_PYTHON, to_wsl(REPO / "scripts/diagnostics/vietnote_reexport.py"),
            "--icefall", to_wsl(ICEFALL_TAR),
            "--checkpoint", to_wsl(args.ckpt.resolve()),
            "--softmax-python", ".venv/gipbench-win/Scripts/python.exe",
            "--out", to_wsl(export_dir),
        ]
        print("[CONFIRM] Exporting ONNX FP32 + INT8 (offline & streaming) via WSL...", flush=True)
        subprocess.run(reexport_cmd, cwd=REPO, check=True)

    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")

    disjoint_verified = [
        r for r in read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl")) if r.get("human_verified")
    ]
    datasets = {
        "dev_v2_vi": (read_jsonl(str(R.resolve("dev/dev_v2_vi@1").manifest)), ("offline_fp32", "offline_int8")),
        "dev_interim_cs": (read_jsonl(str(R.resolve("dev/dev_interim_cs@1").manifest)), ("offline_fp32", "offline_int8", "streaming_fp32", "streaming_int8")),
        "dev_diag_cs_verified": (disjoint_verified, ("offline_fp32", "offline_int8", "streaming_fp32", "streaming_int8")),
        "vi_quick": (read_jsonl(str(REPO / "data/work/vietnote/dev/vi_quick.jsonl")), ("offline_fp32", "offline_int8", "streaming_fp32", "streaming_int8")),
        "interim_cs_quick": (read_jsonl(str(REPO / "data/work/vietnote/dev/interim_cs_quick.jsonl")), ("offline_fp32", "offline_int8", "streaming_fp32", "streaming_int8")),
    }

    base = REPO / "models/vietnote78"
    models = {
        "pretrained": {
            "offline_fp32": base / "offline/fp32",
            "offline_int8": base / "offline/int8",
            "streaming_fp32": base / "streaming/fp32",
            "streaming_int8": base / "streaming/int8",
        },
        args.name: {
            "offline_fp32": export_dir / "offline",
            "offline_int8": export_dir / "offline",
            "streaming_fp32": export_dir / "streaming",
            "streaming_int8": export_dir / "streaming",
        },
    }

    # Reuse shared pretrained decodes when available to avoid repeating 1,691-utt decode
    shared_pre = REPO / "data/work/vietnote/runs/_pretrained_sherpa_cache"
    shared_pre.mkdir(parents=True, exist_ok=True)
    results = {}
    scored_recs = {}
    for m_name, dirs in models.items():
        results[m_name] = {}
        scored_recs[m_name] = {}
        m_dir = shared_pre if m_name == "pretrained" else (out_dir / m_name)
        m_dir.mkdir(parents=True, exist_ok=True)
        for ds_name, (rows, idents) in datasets.items():
            for r in rows:
                r.setdefault("speaker", r.get("channel") or r.get("source") or "spk")
            results[m_name][ds_name] = {}
            scored_recs[m_name][ds_name] = {}
            for ident in idents:
                mode, precision = ident.split("_")
                hyp_file = m_dir / f"{ds_name}_{ident}.jsonl"
                if hyp_file.is_file():
                    cached = read_jsonl(str(hyp_file))
                    if [r["id"] for r in cached] == [r["id"] for r in rows]:
                        records = cached
                    else:
                        records = sherpa_decode(mode, precision, dirs[ident], rows, hyp_file)
                else:
                    records = sherpa_decode(mode, precision, dirs[ident], rows, hyp_file)
                results[m_name][ds_name][ident] = score_records(rows, records, cat, prof)
                hyps = {r["id"]: r["hyp"] for r in records}
                scored_recs[m_name][ds_name][ident] = score_rows(rows, hyps, cat, prof, "text_tagged", "speaker", [])
                s = results[m_name][ds_name][ident]
                print(
                    f"[CONFIRM] {m_name} | {ds_name} | {ident}: WER={s['wer']:.2f}% "
                    f"CS_WER={s.get('cs_wer')} Recall={s.get('term_recall')} long={s.get('streaming_long')}",
                    flush=True,
                )

    paired = {}
    for ds_name, (_, idents) in datasets.items():
        paired[ds_name] = {}
        metrics = ("wer", "cer", "en_hallucination_per100") if "vi" in ds_name else (
            "wer", "cs_wer", "cs_wer_sd", "boundary_ins_rate", "term_recall", "n_wer"
        )
        for ident in idents:
            paired[ds_name][ident] = {
                m: paired_bootstrap(scored_recs["pretrained"][ds_name][ident], scored_recs[args.name][ds_name][ident], m, "unit", iters=1000, seed=0)
                for m in metrics
            }

    summary = {
        "candidate": args.name,
        "checkpoint": str(args.ckpt),
        "checkpoint_sha256": sha256_file(args.ckpt),
        "export_sha256": sha256_file(export_dir / "export.json"),
        "scorer_code_sha256": scorer_code_sha256(),
        "models": results,
        "paired_vs_pretrained": paired,
    }
    (out_dir / "confirm_report.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[CONFIRM_DONE] -> {out_dir / 'confirm_report.json'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--config", type=Path, required=True)
    p_tr.add_argument("--out", type=Path, required=True)
    p_tr.add_argument("--max-steps", type=int, default=None)

    p_w = sub.add_parser("wise")
    p_w.add_argument("--base", type=Path, default=PRETRAINED_PT)
    p_w.add_argument("--ft", type=Path, required=True)
    p_w.add_argument("--alphas", type=float, nargs="+", default=[0.25, 0.4, 0.5, 0.65, 0.75])
    p_w.add_argument("--out", type=Path, required=True)

    p_sp = sub.add_parser("soup")
    p_sp.add_argument("--ckpt", dest="ckpts", action="append", required=True, help="path[:weight]")
    p_sp.add_argument("--out", type=Path, required=True)

    p_sc = sub.add_parser("screen")
    p_sc.add_argument("--run-dir", type=Path, default=None)
    p_sc.add_argument("--ckpt", action="append", default=None, help="label=path")
    p_sc.add_argument("--out", type=Path, required=True)

    p_cf = sub.add_parser("confirm")
    p_cf.add_argument("--ckpt", type=Path, required=True)
    p_cf.add_argument("--name", required=True)
    p_cf.add_argument("--out", type=Path, required=True)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "wise":
        cmd_wise(args)
    elif args.cmd == "soup":
        cmd_soup(args)
    elif args.cmd == "screen":
        cmd_screen(args)
    elif args.cmd == "confirm":
        cmd_confirm(args)


if __name__ == "__main__":
    main()
