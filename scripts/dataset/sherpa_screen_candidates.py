"""Export candidates to ONNX via WSL CPU and screen with Windows Sherpa-ONNX offline_fp32 (beam 4)."""

import argparse
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from gipbench.core import release as R
from gipbench.core.manifest import read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.textnorm import Catalog

sys.path.insert(0, str(REPO / "scripts/diagnostics"))
from vietnote_diag_ft_eval import score_records  # noqa: E402
from vietnote_parity import decode as sherpa_decode  # noqa: E402

WSL_FT_PYTHON = "/home/goose/.venvs/gipbench-ft/bin/python"
ICEFALL_TAR = REPO / "models/vietnote78/upstream/icefall/9c966762e058bd7ba79d9da71e42fc06b64b703e.tar.gz"
CORPUS_DIR = REPO / "data/work/vietnote/corpus"
EVAL_DIR = CORPUS_DIR / "eval"


def to_wsl(p: Path | str) -> str:
    r = Path(os.path.abspath(p))  # abspath, không resolve: giữ đường dẫn qua junction (vd seeds_c -> ổ C:)
    drv = r.drive.rstrip(":").lower()
    return f"/mnt/{drv}/{r.relative_to(r.anchor).as_posix()}"


def _export_candidate(ckpt: Path, export_dir: Path) -> None:
    if (export_dir / "export.json").is_file():
        return
    if export_dir.exists():
        shutil.rmtree(export_dir, ignore_errors=True)
    cmd = [
        "wsl", "--cd", to_wsl(REPO), "-e", "env",
        f"PYTHONPATH={to_wsl(REPO / 'src')}",
        WSL_FT_PYTHON, to_wsl(REPO / "scripts/diagnostics/vietnote_reexport.py"),
        "--icefall", to_wsl(ICEFALL_TAR),
        "--checkpoint", to_wsl(ckpt),
        "--softmax-python", ".venv/gipbench-win/Scripts/python.exe",
        "--out", to_wsl(export_dir),
    ]
    print(f"[EXPORT] {ckpt.name} -> {export_dir}", flush=True)
    subprocess.run(cmd, cwd=REPO, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=REPO / "data/work/vietnote/runs/_sherpa_screen")
    ap.add_argument("--candidate", action="append", default=None, help="name=path; repeatable. If given, replaces the built-in list (pretrained is always first).")
    args = ap.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    shared_pre = REPO / "data/work/vietnote/runs/_pretrained_sherpa_cache"
    shared_pre.mkdir(parents=True, exist_ok=True)

    datasets = {
        "dev_v2_vi_strat300": read_jsonl(str(REPO / "data/work/vietnote/ve01/dev_v2_vi_strat300.jsonl")),
        "dev_interim_cs": read_jsonl(str(R.resolve("dev/dev_interim_cs@1").manifest)),
        "dev_diag_cs_med72": [r for r in read_jsonl(str(EVAL_DIR / "dev_diag_cs_source_disjoint.jsonl")) if r.get("human_verified")],
        "dev_diag_datahive_conv_vi": read_jsonl(str(EVAL_DIR / "dev_diag_datahive_conv_vi.jsonl")),
    }
    for rows in datasets.values():
        for r in rows:
            r.setdefault("speaker", r.get("channel") or r.get("source") or "spk")

    if args.candidate:
        candidates: List[Tuple[str, Path | None, bool]] = [("pretrained", None, False)] + [
            (n, Path(p).resolve(), True) for n, p in (c.split("=", 1) for c in args.candidate)
        ]
    else:
        candidates = [
            ("pretrained", None, False),
            ("ve02a_kaggle_ep2_avg", REPO / "data/work/vietnote/kaggle/gipbench-real-cs-ft-918e1b039fbfef6b/output/weights/epoch-2_avg.pt", True),
            ("ve02_ep1_avg", REPO / "data/work/vietnote/runs/ve02_real_cs/weights/epoch-1_avg.pt", False),
            ("ve02_ep1_avg_wise065", REPO / "data/work/vietnote/runs/ve02_real_cs/wise/alpha_0.65/epoch-1.pt", False),
        ]

    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")

    results: Dict[str, Dict] = {}
    for name, ckpt, delete_export_after in candidates:
        if name == "pretrained":
            model_dir = REPO / "models/vietnote78/offline/fp32"
            hyp_dir = shared_pre
        else:
            assert ckpt is not None and ckpt.is_file(), f"Missing ckpt {ckpt}"
            exp_dir = out_dir / "exports" / name
            _export_candidate(ckpt, exp_dir)
            model_dir = exp_dir / "offline"
            hyp_dir = out_dir / "hyps" / name
            hyp_dir.mkdir(parents=True, exist_ok=True)

        results[name] = {}
        for ds_name, rows in datasets.items():
            # Keep filename aligned with cmd_confirm cache for pretrained
            cache_ds = "dev_diag_cs_verified" if ds_name == "dev_diag_cs_med72" else ds_name
            hyp_file = hyp_dir / f"{cache_ds}_offline_fp32.jsonl"
            if hyp_file.is_file():
                cached = read_jsonl(str(hyp_file))
                if [r["id"] for r in cached] == [r["id"] for r in rows]:
                    records = cached
                else:
                    records = sherpa_decode("offline", "fp32", model_dir, rows, hyp_file)
            else:
                records = sherpa_decode("offline", "fp32", model_dir, rows, hyp_file)
            results[name][ds_name] = score_records(rows, records, cat, prof)

        if delete_export_after:
            shutil.rmtree(out_dir / "exports" / name, ignore_errors=True)

    base_vi = results["pretrained"]["dev_v2_vi_strat300"]["wer"]
    base_hall = results["pretrained"]["dev_v2_vi_strat300"].get("en_hallucination_per100") or 0.0
    table = []
    for name, _, _ in candidates:
        vi = results[name]["dev_v2_vi_strat300"]
        it = results[name]["dev_interim_cs"]
        m72 = results[name]["dev_diag_cs_med72"]
        dh = results[name]["dev_diag_datahive_conv_vi"]
        row = {
            "name": name,
            "vi_wer": round(vi["wer"], 2),
            "delta_vi_pp": round(vi["wer"] - base_vi, 2),
            "hall_per100": round(vi.get("en_hallucination_per100") or 0.0, 2),
            "delta_hall": round((vi.get("en_hallucination_per100") or 0.0) - base_hall, 2),
            "dh_vi_wer": round(dh["wer"], 2),
            "interim_wer": round(it["wer"], 2),
            "interim_cs_wer": round(it["cs_wer"], 2),
            "interim_cs_sd": round(it["cs_wer_sd"], 2),
            "interim_boundary_ins": round(it["boundary_ins_rate"], 2),
            "interim_recall": round(it["term_recall"], 2),
            "med72_wer": round(m72["wer"], 2),
            "med72_cs_wer": round(m72["cs_wer"], 2),
            "med72_recall": round(m72["term_recall"], 2),
            "retention_ok": (vi["wer"] - base_vi) <= 0.30,
        }
        table.append(row)
        print(
            f"[SHERPA] {name:22s} | VI={row['vi_wer']:5.2f}% ({row['delta_vi_pp']:+5.2f}) hall={row['hall_per100']:4.2f} | "
            f"DH={row['dh_vi_wer']:5.2f}% | IntCS={row['interim_cs_wer']:5.2f}% R={row['interim_recall']:5.2f}% BINS={row['interim_boundary_ins']:5.2f}% | "
            f"Med72={row['med72_cs_wer']:5.2f}% R={row['med72_recall']:5.2f}% | ok={row['retention_ok']}",
            flush=True,
        )

    out_report = {
        "decode_protocol": "Windows Sherpa-ONNX offline_fp32, modified_beam_search beam=4, 4 threads",
        "table": table,
        "results": results,
    }
    (out_dir / "sherpa_screen_report.json").write_text(json.dumps(out_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"[SHERPA_SCREEN_DONE] -> {out_dir / 'sherpa_screen_report.json'}", flush=True)


if __name__ == "__main__":
    main()
