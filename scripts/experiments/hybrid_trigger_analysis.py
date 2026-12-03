#!/usr/bin/env python3
"""Quy tắc "câu nghi" để chỉ gọi Whisper khi cần (TODO_pro mục 3.8, chi phí triển khai hybrid).

Câu nghi khi bản chép của khung (VietNote) có token en_like, hoặc logprob token nhỏ nhất < tau. Với mỗi tau, báo tỉ lệ
câu bị gắn cờ (≈ tỉ lệ phải chạy Whisper) và tỉ lệ câu có ghép (theo hybrid v2 chạy Whisper trên MỌI câu) nằm trong
nhóm bị gắn cờ, tức độ phủ của quy tắc. Chỉ dùng dev.

  python scripts/experiments/hybrid_trigger_analysis.py \
      --set dev_interim_cs=data/releases/dev/dev_interim_cs@1/manifest.jsonl,data/work/vietnote/pro/tokens/ve03a/dev_interim_cs.jsonl,data/work/vietnote/pro/whisper/dev_interim_cs_words.jsonl
"""
import argparse
import json

from gipbench.core.manifest import read_jsonl
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.infer.hybrid import fuse_conf_splice, load_hybrid_cfg

TAUS = [None, -0.5, -1.0, -2.0, -3.0, -5.0]


def flagged(v, tau):
    toks = (v.get("hyp") or "").split()
    if any(en_like(t) for t in toks):
        return True
    lps = v.get("ys_log_probs") or []
    return tau is not None and bool(lps) and min(lps) < tau


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, help="tên=manifest,vn_tokens,wh_words")
    ap.add_argument("--out")
    args = ap.parse_args()
    cfg = load_hybrid_cfg()
    res = {}
    for spec in args.set:
        name, rest = spec.split("=", 1)
        man, vnp, whp = rest.split(",")
        rows = read_jsonl(man)
        vn = {r["id"]: r for r in read_jsonl(vnp)}
        wh = {r["id"]: r for r in read_jsonl(whp)}
        spliced = set()
        for r in rows:
            if r["id"] in wh:
                _, log = fuse_conf_splice(vn[r["id"]], wh[r["id"]], cfg)
                if log["splices"]:
                    spliced.add(r["id"])
        out = {"n": len(rows), "spliced_full": len(spliced), "rules": {}}
        for tau in TAUS:
            fl = {r["id"] for r in rows if flagged(vn[r["id"]], tau)}
            out["rules"][str(tau)] = {"flag_rate": round(len(fl) / len(rows), 4),
                                      "splice_recall": round(len(fl & spliced) / len(spliced), 4) if spliced else None}
        res[name] = out
        print(name, json.dumps(out, ensure_ascii=False))
    if args.out:
        (REPO / args.out).parent.mkdir(parents=True, exist_ok=True)
        (REPO / args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
