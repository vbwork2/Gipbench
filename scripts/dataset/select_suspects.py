#!/usr/bin/env python3
"""Chọn câu cần gọi Whisper khi làm nhãn giả hợp nhất (TODO_pro mục 4.1): câu mà bản chép của MỘT trong các teacher
(VietNote gốc, Gipformer) có token en_like, hoặc (tuỳ chọn) logprob token nhỏ nhất của --lp-tokens < --lp-tau (bắt từ
Anh mà cả hai teacher cùng Việt hoá). Ghi manifest con, đường dẫn audio tính lại theo thư mục ra.

  python scripts/dataset/select_suspects.py --manifest data/work/vietnote/pro/pilots/vietspeech/candidates.jsonl \
      --tokens data/work/vietnote/pro/tokens/base/vietspeech_new.jsonl \
      --tokens data/work/vietnote/pro/tokens/gip15/vietspeech_new.jsonl \
      --out data/work/vietnote/pro/suspects/vietspeech_new.jsonl
"""
import argparse
import json
from pathlib import Path

from gipbench.core.manifest import read_jsonl, rebase_row
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import basic_tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--tokens", action="append", required=True)
    ap.add_argument("--lp-tokens", help="token info dùng cho luật logprob (vd VietNote gốc)")
    ap.add_argument("--lp-tau", type=float)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = read_jsonl(args.manifest)
    hyps = [{r["id"]: r.get("hyp", "") for r in read_jsonl(p)} for p in args.tokens]
    lps = {r["id"]: r.get("ys_log_probs") or [] for r in read_jsonl(args.lp_tokens)} if args.lp_tokens else {}

    def low_lp(rid):
        return args.lp_tau is not None and bool(lps.get(rid)) and min(lps[rid]) < args.lp_tau

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    keep = [
        rebase_row(r, out.parent)
        for r in rows
        if any(en_like(t) for h in hyps for t in basic_tokens(h.get(r["id"], ""))) or low_lp(r["id"])
    ]
    out.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in keep), encoding="utf-8")
    hours = sum(float(x.get("duration") or 0) for x in keep) / 3600
    print(json.dumps({"input": len(rows), "suspects": len(keep), "suspect_hours": round(hours, 3), "out": str(out)},
                     ensure_ascii=False))


if __name__ == "__main__":
    main()
