#!/usr/bin/env python3
"""Áp phiếu nghe duyệt (xuất từ src/gipbench/dataset/label/review_bench.html) lên dev CS v0 (TODO_pro mục 3.1).

decision = ok: giữ nhãn; fix: thay bằng text_tagged_fixed (hoặc corrected_text_tagged); drop: bỏ câu; trống: chưa nghe
(giữ nguyên nhưng human_verified = False, và báo số câu chưa nghe). Ghi <tên>_verified.jsonl cạnh manifest v0 kèm
.lock.json, chỉ chứa câu đã nghe (ok / fix), để chấm "đã nghe" tách khỏi "khói".

  python scripts/dataset/apply_dev_review.py \
      --review data/work/vietnote/corpus/eval/dev_diag_cs_human_verify_reviewed.csv
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from gipbench.core.paths import REPO

DEV = REPO / "data/work/vietnote/pro/dev"
NAMES = ["dev_cs_v0_select", "dev_cs_v0_report"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", required=True)
    ap.add_argument("--reviewer", default="user")
    args = ap.parse_args()
    rev = {}
    with open(args.review, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rev[r["id"]] = r
    for name in NAMES:
        src = DEV / f"{name}.jsonl"
        rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]
        out, stat = [], Counter()
        for r in rows:
            d = rev.get(r["id"], {})
            dec = (d.get("decision") or "").strip().lower()
            stat[dec or "pending"] += 1
            if dec == "drop" or dec not in ("ok", "fix"):
                continue
            r = dict(r)
            fixed = (d.get("text_tagged_fixed") or d.get("corrected_text_tagged") or "").strip()
            if dec == "fix" and fixed:
                r["text_tagged_orig_v0"] = r.get("text_tagged")
                r["text_tagged"] = fixed
            r.update(human_verified=True, label_source=f"human:listen_{args.reviewer}", review_decision=dec)
            out.append(r)
        dst = DEV / f"{name}_verified.jsonl"
        dst.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8")
        lock = {"name": dst.stem, "source": str(src.relative_to(REPO)).replace("\\", "/"),
                "review": str(Path(args.review)).replace("\\", "/"), "decisions": dict(stat), "n_utt": len(out),
                "manifest_sha256": hashlib.sha256(dst.read_bytes()).hexdigest()}
        (DEV / f"{dst.stem}.lock.json").write_text(json.dumps(lock, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{dst.name}: {len(out)} câu đã nghe; quyết định {dict(stat)}")


if __name__ == "__main__":
    main()
