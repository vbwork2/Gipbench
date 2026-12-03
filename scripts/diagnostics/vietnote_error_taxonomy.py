"""Phân loại lỗi tiếng Việt phổ thông trên dev (TODO_pro mục 3.5, H5): lỗi cách viết (số, biến thể vùng, nhãn thiếu
dấu) hay lỗi âm học (thanh, nguyên âm, âm đầu), chèn/xoá ở đầu-cuối câu, xoá theo dải thời lượng, và phần chênh giữa
hai hệ đến từ lớp nào. Chỉ chạy trên nửa *_select (luật L1).

  .venv/gipbench-win/Scripts/python.exe scripts/diagnostics/vietnote_error_taxonomy.py \
      --manifest data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl \
      --system vietnote=data/work/vietnote/pro/tokens/base/dev_v2_vi.jsonl \
      --system gip15=data/work/vietnote/pro/gip15/dev_v2_vi/hyps.jsonl --out data/work/vietnote/analysis/taxonomy_select
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from gipbench.core import release as R
from gipbench.core.align import align
from gipbench.core.manifest import duration_band as band, read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.textnorm import Catalog, normalize_hyp, normalize_ref
from gipbench.core.viet_syllable import classify_sub

NUMBER_WORDS = {"không", "một", "mốt", "hai", "ba", "bốn", "tư", "năm", "lăm", "nhăm", "sáu", "bảy", "tám", "chín",
                "mười", "mươi", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "linh", "lẻ", "chục", "rưỡi"}


def classify_utt(rt, ht):
    """Đếm lỗi theo lớp cho một câu."""
    c = Counter()
    n = len(rt)
    for op, i, j in align(rt, ht):
        if op == "C":
            continue
        pos = i if i is not None else None
        edge = pos is not None and (pos < 2 or pos >= n - 2)
        if op == "S":
            k = classify_sub(rt[i], ht[j])
            if rt[i] in NUMBER_WORDS or ht[j] in NUMBER_WORDS:
                k = "number_word"
            c["S"] += 1
            c["S:" + k] += 1
        elif op == "D":
            c["D"] += 1
            c["D:edge" if edge else "D:mid"] += 1
        else:
            c["I"] += 1
        if edge and op != "I":
            c["edge_err"] += 1
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--system", action="append", required=True, help="ten=hyps.jsonl (2 hệ: hệ đầu là hệ chính)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = read_jsonl(args.manifest)
    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")
    systems = [s.split("=", 1) for s in args.system]
    hyps = {n: {r["id"]: r.get("hyp", "") for r in read_jsonl(p)} for n, p in systems}
    tot = {n: Counter() for n, _ in systems}
    by_band = {n: defaultdict(Counter) for n, _ in systems}
    pair = {n: Counter() for n, _ in systems}
    ntok = 0
    wins = Counter()
    for r in rows:
        rt = [t.tok for t in normalize_ref(prof.pre(r["text_tagged"]), cat, prof.catalog_mode)[0]]
        ntok += len(rt)
        errs = {}
        for n, _ in systems:
            ht = normalize_hyp(prof.pre(hyps[n].get(r["id"], "")), cat, prof.catalog_mode)
            c = classify_utt(rt, ht)
            tot[n].update(c)
            by_band[n][band(r.get("duration"))].update(c)
            errs[n] = c["S"] + c["D"] + c["I"]
            for op, i, j in align(rt, ht):
                if op == "S":
                    pair[n][f"{rt[i]}->{ht[j]}"] += 1
        a, b = systems[0][0], systems[1][0] if len(systems) > 1 else None
        if b:
            wins["a_better" if errs[a] < errs[b] else ("b_better" if errs[b] < errs[a] else "tie")] += 1
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    keys = sorted({k for c in tot.values() for k in c})
    summ = {"manifest": args.manifest, "n_tok": ntok, "n_utt": len(rows), "systems": dict(systems),
            "per1k": {n: {k: round(1000 * tot[n][k] / ntok, 2) for k in keys} for n, _ in systems},
            "counts": {n: dict(tot[n]) for n, _ in systems},
            "by_band": {n: {b: dict(c) for b, c in by_band[n].items()} for n, _ in systems},
            "utt_wins": dict(wins)}
    if len(systems) > 1:
        a, b = systems[0][0], systems[1][0]
        summ["gap_per1k"] = {k: round(1000 * (tot[a][k] - tot[b][k]) / ntok, 2) for k in keys}
        only_a = Counter({k: v - pair[b].get(k, 0) for k, v in pair[a].items() if v > pair[b].get(k, 0)})
        summ["top_pairs_more_in_first"] = only_a.most_common(30)
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [f"# Phân loại lỗi trên {Path(args.manifest).name} ({len(rows)} câu, {ntok} token)", "",
             "| Lớp (trên 1 000 token) | " + " | ".join(n for n, _ in systems) + (" | Chênh (hệ 1 − hệ 2) |" if len(systems) > 1 else " |"),
             "| --- | " + " | ".join("---:" for _ in systems) + (" | ---: |" if len(systems) > 1 else " |")]
    for k in keys:
        cells = [f"{summ['per1k'][n][k]:.2f}" for n, _ in systems]
        if len(systems) > 1:
            cells.append(f"{summ['gap_per1k'][k]:+.2f}")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    if len(systems) > 1:
        lines += ["", f"Câu: hệ 1 tốt hơn {wins['a_better']}, hệ 2 tốt hơn {wins['b_better']}, hoà {wins['tie']}.", "",
                  "Cặp thay thế hệ 1 sai nhiều hơn hệ 2: " + ", ".join(f"{k} ({v})" for k, v in summ["top_pairs_more_in_first"][:20])]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"ghi {out / 'report.md'}")


if __name__ == "__main__":
    main()
