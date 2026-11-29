"""Execute authorized 4.851h fine-tuning & dev evaluation (vietnote_ve02a_authorized_ft) on RTX 3050."""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from gipbench.core import release as R
from gipbench.core.decontam import find_terms_in_texts, read_lines
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import read_jsonl, write_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.textnorm import Catalog, plain_text
from gipbench.dataset.release.clean_pool import verify

sys.path.insert(0, str(REPO / "models/vietnote78/upstream/src"))
from vnasr.text import normalize_text  # noqa: E402

sys.path.insert(0, str(REPO / "scripts/diagnostics"))
from vietnote_diag_ft_eval import score_records  # noqa: E402

CORPUS_DIR = REPO / "data/work/vietnote/corpus"
POOLS_DIR = CORPUS_DIR / "pools"
EVAL_DIR = CORPUS_DIR / "eval"
RESERVED_PATH = REPO / "configs/dataset/reserved_terms_v1.txt"

WORK_DIR = REPO / "data/work/vietnote/ve02a_authorized"
MANIFEST_DIR = WORK_DIR / "manifests"
EXP_DIR = WORK_DIR / "exp"
WEIGHTS_DIR = WORK_DIR / "weights"
DECODE_DIR = WORK_DIR / "eval_hyps"

WSL_FT_PYTHON = "/home/goose/.venvs/gipbench-ft/bin/python"
LOGGED_CLI = REPO / "scripts/diagnostics/vietnote_logged_cli.py"
RECIPE_DIR = REPO / "data/work/vietnote/recipe"
FINETUNE_PY = RECIPE_DIR / "finetune.py"
ICEFALL_ROOT = REPO / "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
BPE_MODEL = REPO / "models/vietnote78/bpe.model"
PRETRAINED_PT = REPO / "models/vietnote78/pytorch/pretrained.pt"

AUTHORIZED_POOLS = [
    ("strategy_accented_en_l2arctic", "accented_en", "CC-BY-NC-4.0 (Texas A&M IRB)"),
    ("core_real_cs_datahive_verified", "intra_sentence_cs", "CC-BY-4.0 (DataHive)"),
    ("core_vi_conv_datahive", "vi_conv", "CC-BY-4.0 (DataHive)"),
    ("core_vi_read_replay_4h", "vi_read", "CC-BY-4.0 / CC0-1.0 (FLEURS+CV27)"),
]


def to_wsl(p: Path | str) -> str:
    r = Path(p).resolve()
    drv = r.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{r.relative_to(r.anchor).as_posix()}"


def cmd_prep() -> None:
    from lhotse import CutSet, Recording, SupervisionSegment
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)

    rows: List[Dict] = []
    seen_sha = set()
    by_pool = {}
    by_cat_hours = defaultdict(float)

    for pool_name, cat_lbl, lic in AUTHORIZED_POOLS:
        p_dir = POOLS_DIR / pool_name
        p_rows = read_jsonl(str(p_dir / "manifest.jsonl"))
        by_pool[pool_name] = {"rows": len(p_rows), "hours": round(sum(float(r["duration"]) for r in p_rows) / 3600.0, 4), "license": lic}
        for r in p_rows:
            sha = r["audio_sha256"]
            if sha in seen_sha:
                raise AssertionError(f"Duplicate audio_sha256 {sha} in {pool_name}")
            seen_sha.add(sha)
            ap = (p_dir / r["audio"]).resolve() if not Path(r["audio"]).is_absolute() else Path(r["audio"]).resolve()
            if not ap.is_file():
                raise FileNotFoundError(f"Missing audio {ap}")
            nr = dict(r)
            nr["_audio_path"] = str(ap)
            nr["mix_source"] = pool_name
            nr["mix_category"] = cat_lbl
            rows.append(nr)
            by_cat_hours[cat_lbl] += float(r["duration"]) / 3600.0

    # Leak + reserved-terms check against all 6 locked benchmarks & dev sets
    reserved = set(read_lines(str(RESERVED_PATH)))
    res_hits = find_terms_in_texts(reserved, [r.get("text_tagged") or r.get("text") or "" for r in rows])
    if res_hits:
        raise AssertionError(f"Reserved terms detected in authorized mixture: {res_hits}")

    refs = []
    for bn in [
        "bench/general-v1.0", "bench/code-switch-v1.0", "bench/code-switch-v1.1",
        "bench/cs-ggroup-v1.0", "bench/external-v1.0", "bench/external-v1.1",
        "dev/dev_v2_vi@1", "dev/dev_interim_cs@1",
    ]:
        refs.append((bn, read_jsonl(str(R.resolve(bn).manifest))))
    refs.append(("dev_diag_cs_source_disjoint", read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl"))))
    refs.append(("dev_diag_datahive_conv_vi", read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))))
    checks = verify(rows, refs, near_threshold=0.6)
    crit = {k: v["critical"] for k, v in checks.items() if v.get("critical")}
    if crit:
        raise AssertionError(f"Critical leaks detected: {crit}")

    # Write combined Windows train.jsonl & WSL Lhotse train.jsonl.gz
    write_jsonl(WORK_DIR / "train.jsonl", [{k: v for k, v in r.items() if k != "_audio_path"} for r in rows])
    train_cuts = []
    for r in rows:
        ap = Path(r["_audio_path"]).resolve()
        rec = Recording.from_file(ap, recording_id=r["id"])
        for src in rec.sources:
            src.source = to_wsl(ap)
        cut = rec.to_cut()
        if cut.sampling_rate != 16000:
            cut = cut.resample(16000)
        txt = normalize_text(plain_text(r.get("text_tagged") or r.get("text") or ""))
        cut.supervisions = [SupervisionSegment(id=r["id"], recording_id=rec.id, start=0.0, duration=cut.duration, text=txt)]
        train_cuts.append(cut)
    CutSet.from_cuts(train_cuts).to_file(MANIFEST_DIR / "train.jsonl.gz")

    # Build valid.jsonl.gz from held-out DataHive CC-BY-4.0 dev calls
    dh_dev = read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))[:24]
    valid_cuts = []
    for r in dh_dev:
        ap = (EVAL_DIR / r["audio"]).resolve()
        rec = Recording.from_file(ap, recording_id=r["id"])
        for src in rec.sources:
            src.source = to_wsl(ap)
        cut = rec.to_cut()
        if cut.sampling_rate != 16000:
            cut = cut.resample(16000)
        txt = normalize_text(plain_text(r.get("text_tagged") or r.get("text") or ""))
        cut.supervisions = [SupervisionSegment(id=r["id"], recording_id=rec.id, start=0.0, duration=cut.duration, text=txt)]
        valid_cuts.append(cut)
    CutSet.from_cuts(valid_cuts).to_file(MANIFEST_DIR / "valid.jsonl.gz")

    total_h = sum(float(r["duration"]) for r in rows) / 3600.0
    summary = {
        "experiment": "vietnote_ve02a_authorized_ft",
        "total_rows": len(rows),
        "unique_audio_sha256": len(seen_sha),
        "total_hours": round(total_h, 4),
        "max_sec": round(max(float(r["duration"]) for r in rows), 2),
        "by_pool": by_pool,
        "by_category_hours": {k: round(v, 4) for k, v in by_cat_hours.items()},
        "by_category_shares": {k: round(v / total_h, 4) for k, v in by_cat_hours.items()},
        "reserved_hits": res_hits,
        "critical_leaks": crit,
        "valid_rows": len(valid_cuts),
    }
    (WORK_DIR / "mixture_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[PREP]", json.dumps(summary, ensure_ascii=False))


def _extract_model_only(src_pt: Path, dst_pt: Path) -> str:
    """Save compact (~311 MB) model weights + epoch metadata in WSL and return SHA256."""
    py = (
        "import torch; "
        f"c=torch.load('{to_wsl(src_pt)}', map_location='cpu', weights_only=False); "
        "out={'model': c['model'], 'cur_epoch': c.get('cur_epoch'), 'batch_idx_train': c.get('batch_idx_train')}; "
        f"torch.save(out, '{to_wsl(dst_pt)}')"
    )
    subprocess.run(["wsl", "-e", WSL_FT_PYTHON, "-c", py], check=True)
    return sha256_file(dst_pt)


def _parse_epoch_log(log_text: str, epoch: int, exp_dir: Path) -> Dict:
    steps = []
    pat = re.compile(
        r"Epoch (\d+), batch (\d+), loss\[frames=([0-9.]+), loss=([0-9.eE+-]+), simple_loss=([0-9.eE+-]+), pruned_loss=([0-9.eE+-]+)\].*?lr:\s*([0-9.eE+-]+),\s*grad_scale:\s*([0-9.eE+-]+)"
    )
    for m in pat.finditer(log_text):
        ep, b, fr, tot, simp, prun, lr, gs = m.groups()
        if int(ep) == epoch:
            steps.append({
                "batch": int(b),
                "frames": float(fr),
                "loss": float(tot),
                "simple_loss": float(simp),
                "pruned_loss": float(prun),
                "lr": float(lr),
                "grad_scale": float(gs),
            })
    grad_norms = [float(x) for x in re.findall(r"grad-norm quartiles [^\s]+ [^\s]+ ([0-9.eE+-]+)", log_text)]
    finite_all = all(
        all(abs(s[k]) < 1e9 and s[k] == s[k] for k in ("loss", "simple_loss", "pruned_loss"))
        for s in steps
    )
    return {
        "epoch": epoch,
        "logged_points": len(steps),
        "first_step": steps[0] if steps else None,
        "last_step": steps[-1] if steps else None,
        "median_grad_norm_samples": grad_norms,
        "finite_all_logged": finite_all,
        "grad_scale_warning": ("Grad scale is small" in log_text or "GradScaleIsTooSmall" in log_text),
    }


def cmd_train() -> None:
    subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
    time.sleep(4)
    cuda_chk = subprocess.run(
        ["wsl", "-e", WSL_FT_PYTHON, "-c", "import torch; raise SystemExit(0 if torch.cuda.is_available() else 2)"],
        capture_output=True, text=True,
    )
    if cuda_chk.returncode != 0:
        raise RuntimeError(f"WSL CUDA unavailable (NVML/GPU access blocked in session): {cuda_chk.stderr.strip()}")
    if EXP_DIR.exists():
        shutil.rmtree(EXP_DIR, ignore_errors=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

    pypath = ":".join([
        to_wsl(RECIPE_DIR),
        to_wsl(ICEFALL_ROOT),
        to_wsl(REPO / "src"),
        to_wsl(REPO / "models/vietnote78/upstream/src"),
    ])

    epoch_reports = []
    ckpts_meta = {}

    for ep in (1, 2, 3):
        if ep > 1:
            subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
            time.sleep(3)
        du_before = shutil.disk_usage("D:/").free / (1024 ** 3)
        if du_before < 4.5:
            raise RuntimeError(f"Insufficient free disk on D: {du_before:.2f} GiB < 4.5 GiB")

        cmd = [
            "wsl", "--cd", to_wsl(REPO), "-e", "env", f"PYTHONPATH={pypath}",
            WSL_FT_PYTHON, to_wsl(LOGGED_CLI),
            "--min-utt-duration", "1.0",
            "--max-utt-duration", "35.0",
            "--warm-step", "0",
            "--log-interval", "50",
            to_wsl(FINETUNE_PY),
            "--world-size", "1", "--seed", "0",
            "--exp-dir", to_wsl(EXP_DIR),
            "--manifest-dir", to_wsl(MANIFEST_DIR),
            "--bpe-model", to_wsl(BPE_MODEL),
            "--num-epochs", str(ep), "--start-epoch", str(ep),
            "--do-finetune", ("1" if ep == 1 else "0"),
        ]
        if ep == 1:
            cmd.extend(["--finetune-ckpt", to_wsl(PRETRAINED_PT)])
        cmd.extend([
            "--num-encoder-layers", "2,2,3,4,3,2",
            "--encoder-dim", "192,256,384,512,384,256",
            "--feedforward-dim", "512,768,1024,1536,1024,768",
            "--decoder-dim", "512", "--joiner-dim", "512",
            "--causal", "1", "--chunk-size", "16,32,64,-1",
            "--left-context-frames", "64,128,256,-1",
            "--use-fp16", "1", "--use-mux", "0",
            "--bucketing-sampler", "1", "--num-buckets", "8", "--drop-last", "0", "--num-workers", "1",
            "--max-duration", "48",
            "--on-the-fly-feats", "1", "--enable-spec-aug", "1", "--enable-musan", "0",
            "--tensorboard", "0",
            "--save-every-n", "999999", "--keep-last-k", "1",
            "--base-lr", "0.0005", "--lr-batches", "100000", "--lr-epochs", "100",
        ])

        print(f"\n[TRAIN] Starting Epoch {ep}/3 (D: free={du_before:.2f} GiB)...", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=2400)
        wall = round(time.time() - t0, 2)
        log_text = proc.stdout + "\n" + proc.stderr
        log_file = WORK_DIR / f"train_epoch_{ep}.log"
        log_file.write_text(log_text, encoding="utf-8")
        if proc.returncode != 0:
            raise RuntimeError(f"Epoch {ep} failed (rc={proc.returncode}):\n{log_text[-2000:]}")

        ep_pt = EXP_DIR / f"epoch-{ep}.pt"
        if not ep_pt.is_file():
            raise FileNotFoundError(f"Missing expected checkpoint {ep_pt}")
        compact_pt = WEIGHTS_DIR / f"epoch-{ep}.pt"
        compact_sha = _extract_model_only(ep_pt, compact_pt)
        ckpts_meta[f"epoch_{ep}"] = {
            "path": str(compact_pt.relative_to(REPO)).replace("\\", "/"),
            "sha256": compact_sha,
            "size_mb": round(compact_pt.stat().st_size / 1048576.0, 2),
        }

        # Disk-bounded retention: remove best-*.pt and previous full checkpoint
        for rm in (EXP_DIR / "best-train-loss.pt", EXP_DIR / "best-valid-loss.pt", EXP_DIR / f"epoch-{ep - 1}.pt"):
            if rm.is_file():
                rm.unlink()
        if ep == 3 and ep_pt.is_file():
            ep_pt.unlink()

        cuda_mem = json.loads((EXP_DIR / "cuda-memory.json").read_text(encoding="utf-8")) if (EXP_DIR / "cuda-memory.json").is_file() else {}
        ep_stat = _parse_epoch_log(log_text, ep, EXP_DIR)
        ep_stat["wall_seconds"] = wall
        ep_stat["peak_allocated_mb"] = round(cuda_mem.get("max_memory_allocated_bytes", 0) / 1048576.0, 1)
        ep_stat["peak_reserved_mb"] = round(cuda_mem.get("max_memory_reserved_bytes", 0) / 1048576.0, 1)
        ep_stat["disk_d_free_gib_after"] = round(shutil.disk_usage("D:/").free / (1024 ** 3), 2)
        epoch_reports.append(ep_stat)
        print(f"[TRAIN] Epoch {ep} done in {wall}s | peak={ep_stat['peak_allocated_mb']}MB | free={ep_stat['disk_d_free_gib_after']}GiB", flush=True)

    # Aggregate actual exposure across all 3 epochs
    meta_rows = {r["id"]: r for r in read_jsonl(str(WORK_DIR / "train.jsonl"))}
    exp_files = sorted(EXP_DIR.glob("exposure-epoch-*.jsonl"))
    tot_steps = 0
    tot_sec = 0.0
    by_source_sec = defaultdict(float)
    by_cat_sec = defaultdict(float)
    cs_views = 0
    for ef in exp_files:
        for line in ef.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            tot_steps += 1
            for c in rec["cuts"]:
                sec = float(c["seconds"])
                tot_sec += sec
                mr = meta_rows.get(c["recording_id"], {})
                by_source_sec[mr.get("mix_source", "unknown")] += sec
                by_cat_sec[mr.get("mix_category", "unknown")] += sec
                if mr.get("mix_category") == "intra_sentence_cs":
                    cs_views += 1

    dur_filter = json.loads((EXP_DIR / "duration-filter.json").read_text(encoding="utf-8")) if (EXP_DIR / "duration-filter.json").is_file() else {}
    report = {
        "experiment": "vietnote_ve02a_authorized_ft",
        "pretrained_sha256": sha256_file(PRETRAINED_PT),
        "checkpoints": ckpts_meta,
        "duration_filter": dur_filter,
        "actual_exposure": {
            "total_optimizer_steps": tot_steps,
            "total_audio_hours_consumed": round(tot_sec / 3600.0, 4),
            "by_source_hours": {k: round(v / 3600.0, 4) for k, v in by_source_sec.items()},
            "by_category_hours": {k: round(v / 3600.0, 4) for k, v in by_cat_sec.items()},
            "cs_utterance_views": cs_views,
        },
        "epochs": epoch_reports,
    }
    (WORK_DIR / "training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[TRAIN_DONE] saved", WORK_DIR / "training_report.json")


def _load_dev_sets() -> Dict[str, List[Dict]]:
    strat300 = read_jsonl(str(REPO / "data/work/vietnote/ve01/dev_v2_vi_strat300.jsonl"))
    interim_cs = read_jsonl(str(R.resolve("dev/dev_interim_cs@1").manifest))
    med72 = [r for r in read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl")) if r.get("human_verified")]
    dh_vi = read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl"))
    for name, rows in (("dev_v2_vi_strat300", strat300), ("dev_interim_cs", interim_cs), ("dev_diag_cs_med72", med72), ("dev_diag_datahive_conv_vi", dh_vi)):
        for r in rows:
            ap = Path(r["_audio_path"]).resolve()
            if not ap.is_file():
                raise FileNotFoundError(f"Missing dev audio in {name}: {ap}")
            r.setdefault("speaker", r.get("channel") or r.get("source") or "spk")
    return {
        "dev_v2_vi_strat300": strat300,
        "dev_interim_cs": interim_cs,
        "dev_diag_cs_med72": med72,
        "dev_diag_datahive_conv_vi": dh_vi,
    }


def cmd_eval() -> None:
    DECODE_DIR.mkdir(parents=True, exist_ok=True)
    datasets = _load_dev_sets()

    # Stage compact WSL manifest for GPU batched greedy decoding
    eval_manifest = DECODE_DIR / "all_dev_for_wsl.jsonl"
    all_rows_wsl = []
    seen = set()
    for ds_name, rows in datasets.items():
        for r in rows:
            ap = str(Path(r["_audio_path"]).resolve())
            if ap not in seen:
                seen.add(ap)
                all_rows_wsl.append({"audio_wsl": to_wsl(ap), "duration": float(r["duration"])})
    write_jsonl(eval_manifest, all_rows_wsl)

    models_spec = [
        ("epoch_0_pretrained", PRETRAINED_PT),
        ("epoch_1", WEIGHTS_DIR / "epoch-1.pt"),
        ("epoch_2", WEIGHTS_DIR / "epoch-2.pt"),
        ("epoch_3", WEIGHTS_DIR / "epoch-3.pt"),
    ]
    hyps_out_dir = DECODE_DIR / "hyps_by_ckpt"
    hyps_out_dir.mkdir(parents=True, exist_ok=True)

    # Run batched CUDA greedy decode inside WSL gipbench-ft
    dec_script = REPO / "scripts/dataset/wsl_ve02a_decode.py"
    pypath = ":".join([
        to_wsl(RECIPE_DIR),
        to_wsl(ICEFALL_ROOT),
        to_wsl(REPO / "src"),
        to_wsl(REPO / "models/vietnote78/upstream/src"),
    ])
    ckpt_args = []
    for lbl, pt in models_spec:
        if not pt.is_file():
            raise FileNotFoundError(pt)
        ckpt_args.extend(["--ckpt", f"{lbl}={to_wsl(pt)}"])

    subprocess.run(["wsl", "--shutdown"], capture_output=True, text=True)
    cmd = [
        "wsl", "--cd", to_wsl(REPO), "-e", "env", f"PYTHONPATH={pypath}",
        WSL_FT_PYTHON, to_wsl(dec_script),
        "--manifest", to_wsl(eval_manifest),
        "--bpe-model", to_wsl(BPE_MODEL),
        "--out-dir", to_wsl(hyps_out_dir),
        *ckpt_args,
    ]
    print("[EVAL] Running batched CUDA greedy decode for Epoch 0..3...", flush=True)
    subprocess.run(cmd, check=True)

    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")

    results = {}
    for lbl, _pt in models_spec:
        hyp_by_wsl = {rec["audio_wsl"]: rec["hyp"] for rec in read_jsonl(str(hyps_out_dir / f"{lbl}.jsonl"))}
        results[lbl] = {}
        for ds_name, rows in datasets.items():
            records = [{"id": r["id"], "duration": float(r["duration"]), "hyp": hyp_by_wsl[to_wsl(r["_audio_path"])]} for r in rows]
            s = score_records(rows, records, cat, prof)
            results[lbl][ds_name] = s
            print(
                f"[EVAL] {lbl} | {ds_name}: WER={s['wer']:.2f}% CER={s['cer']:.2f}% "
                f"VI_WER={s.get('vi_only_wer')} CS_WER={s.get('cs_wer')} Recall={s.get('term_recall')}",
                flush=True,
            )

    # Check selection guardrail: delta VI WER <= +0.30 pp on dev_v2_vi_strat300
    base_vi = results["epoch_0_pretrained"]["dev_v2_vi_strat300"]["wer"]
    selection = {"baseline_vi_wer": round(base_vi, 4), "max_vi_regression_pp": 0.30, "candidates": {}, "promoted_checkpoint": None}
    best_score = None
    for lbl in ("epoch_1", "epoch_2", "epoch_3"):
        vi_w = results[lbl]["dev_v2_vi_strat300"]["wer"]
        delta_vi = round(vi_w - base_vi, 4)
        ret_ok = delta_vi <= 0.30
        cs_rec_interim = results[lbl]["dev_interim_cs"]["term_recall"]
        cs_rec_med = results[lbl]["dev_diag_cs_med72"]["term_recall"]
        cs_wer_interim = results[lbl]["dev_interim_cs"]["cs_wer"]
        cs_wer_med = results[lbl]["dev_diag_cs_med72"]["cs_wer"]
        improved_cs = (
            cs_rec_interim > results["epoch_0_pretrained"]["dev_interim_cs"]["term_recall"]
            or cs_rec_med > results["epoch_0_pretrained"]["dev_diag_cs_med72"]["term_recall"]
        )
        selection["candidates"][lbl] = {
            "delta_vi_wer_pp": delta_vi,
            "retention_passed": ret_ok,
            "improved_cs": improved_cs,
            "interim_cs_wer": round(cs_wer_interim, 2),
            "interim_term_recall": round(cs_rec_interim, 2),
            "med72_cs_wer": round(cs_wer_med, 2),
            "med72_term_recall": round(cs_rec_med, 2),
        }
        if ret_ok and improved_cs:
            key = (cs_rec_interim + cs_rec_med, -vi_w)
            if best_score is None or key > best_score[0]:
                best_score = (key, lbl)
    if best_score:
        selection["promoted_checkpoint"] = best_score[1]

    out_report = {
        "experiment": "vietnote_ve02a_authorized_ft",
        "decode_protocol": "PyTorch CUDA offline greedy search (chunk_size=-1, left_context=-1), scored with gipbench_strict_v1",
        "selection": selection,
        "results": results,
    }
    (WORK_DIR / "evaluation_report.json").write_text(json.dumps(out_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("[EVAL_DONE] selection:", json.dumps(selection, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "train", "eval", "all"])
    args = ap.parse_args()
    if args.cmd in ("prep", "all"):
        cmd_prep()
    if args.cmd in ("train", "all"):
        cmd_train()
    if args.cmd in ("eval", "all"):
        cmd_eval()


if __name__ == "__main__":
    main()
