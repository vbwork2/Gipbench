#!/usr/bin/env python3
"""Sàng lọc ứng viên một model cho TODO_pro (VE05w): export ONNX từng checkpoint, giải mã offline FP32 (beam 4,
4 luồng, batch 1; cùng cấu hình so cặp L5) có token info trên các dev, rồi XOÁ export trước khi sang ứng viên kế tiếp
(ổ D: chật). Chấm bằng gipbench.bench.slices, so với mốc (mặc định ve03a = A0).

  python scripts/experiments/screen_pro_candidates.py \
      --cand ve05w_w065=data/work/vietnote/runs/ve05w_fused/wise/alpha_0.65/epoch-1.pt \
      --out data/work/vietnote/pro/screen/ve05w
  --keep-export: giữ thư mục export (cho ứng viên chốt).
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from gipbench.core import release as R
from gipbench.core.paths import REPO

sys.path.insert(0, str(REPO / "scripts/dataset"))
from sherpa_screen_candidates import _export_candidate  # noqa: E402

PY = str(REPO / ".venv/gipbench-win/Scripts/python.exe")
SETS = {  # tên -> manifest dùng để giải mã (tập lớn nhất cần), tên file token giống các lượt trước
    "dev_v2_vi": "data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl",
    "dev_interim_cs": "data/releases/dev/dev_interim_cs@1/manifest.jsonl",
    "dev_diag_cs": "data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl",
}
SCORE = {  # tên lát chấm -> (manifest, tập token, --by)
    "dev_v2_vi_select": ("data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl", "dev_v2_vi", "region,band"),
    "dev_interim_cs": ("data/releases/dev/dev_interim_cs@1/manifest.jsonl", "dev_interim_cs", ""),
    "dev_cs_v0_select": ("data/work/vietnote/pro/dev/dev_cs_v0_select.jsonl", "dev_diag_cs", ""),
    "dev_med_diag72": ("data/work/vietnote/pro/dev/dev_med_diag72.jsonl", "dev_diag_cs", ""),
}
FT_MANIFEST = "data/work/vietnote/corpus/mixtures/conventional_real_cs_local/train.jsonl"


def run(cmd):
    print("$", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], cwd=REPO, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cand", action="append", required=True, help="ten=checkpoint.pt")
    ap.add_argument("--baseline", default="ve03a", help="tên thư mục token mốc trong data/work/vietnote/pro/tokens")
    ap.add_argument("--extra-baseline", action="append", default=["base", "ve02"])
    ap.add_argument("--keep-export", action="store_true")
    ap.add_argument("--ft-manifest", action="append", default=[],
                    help="manifest train dựng lexicon seen/unseen (mặc định: conventional_real_cs_local; với VE05w truyền "
                         "cả hai để A0 và A1 chung một cách chia)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-root", help="nơi export ONNX tạm (mặc định data/work/vietnote/pro/exports; dùng ổ khác khi D: chật)")
    args = ap.parse_args()
    tok_root = REPO / "data/work/vietnote/pro/tokens"
    exp_root = Path(args.export_root) if args.export_root else REPO / "data/work/vietnote/pro/exports"
    for spec in args.cand:
        name, ckpt = spec.split("=", 1)
        need = [s for s in SETS if not (tok_root / name / f"{s}.jsonl.meta.json").is_file()]
        if need:
            exp = exp_root / name
            _export_candidate(REPO / ckpt, exp)
            for s in need:
                run([PY, "scripts/experiments/decode_vietnote_tokens.py", "--model-dir", exp / "offline",
                     "--manifest", SETS[s], "--out", tok_root / name / f"{s}.jsonl"])
            if not args.keep_export:
                shutil.rmtree(exp, ignore_errors=True)
                print(f"đã xoá export {exp}", flush=True)
    cat = str(R.resolve("catalog/train-v1").catalog)
    names = [args.baseline] + [b for b in args.extra_baseline if b != args.baseline] + [c.split("=", 1)[0] for c in args.cand]
    for lat, (man, tok, by) in SCORE.items():
        cmd = [PY, "-m", "gipbench.bench.slices", "--manifest", man, "--catalog", cat, "--baseline", args.baseline,
               "--out", Path(args.out) / lat]
        for fm in (args.ft_manifest or [FT_MANIFEST]):
            cmd += ["--ft-manifest", fm]
        for n in names:
            cmd += ["--system", f"{n}={tok_root / n / (tok + '.jsonl')}"]
        if by:
            cmd += ["--by", by]
        run(cmd)
    print(json.dumps({"out": args.out, "systems": names}, ensure_ascii=False))


if __name__ == "__main__":
    main()
