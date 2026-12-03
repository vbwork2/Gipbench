#!/usr/bin/env python3
"""Lát đánh giá mở rộng, KHÔNG sửa scorer khoá (bench.evaluate.SCORER_FILES): chỉ gọi lại score_rows và các hàm chuẩn
hoá của scorer, rồi thêm các bộ đếm mới (TODO_pro mục 3.3).

Thêm so với evaluate:
  - Term recall tách **đã gặp / chưa gặp** theo lexicon FT. Một thuật ngữ là "đã gặp" khi nguyên cụm đã chuẩn hoá
    trùng một span <en> của dữ liệu fine-tune. Đếm như term_recall của scorer: mỗi thuật ngữ trong một câu được
    min(số lần trong ref, số lần trong hyp).
  - WER, CS-WER (S+D), tỉ lệ S/D/I theo lát (region, province, domain, dataset, channel, band = dải thời lượng).
  - Δ so với baseline, CI95 bootstrap ghép cặp theo cụm (cùng mẫu cụm cho hai hệ).

  python -m gipbench.bench.slices --manifest data/releases/dev/dev_interim_cs@1/manifest.jsonl \
      --system base=…/hyps.jsonl --system upper=…/hyps.jsonl --baseline base \
      --ft-manifest data/work/vietnote/corpus/mixtures/conventional_real_cs_local/train.jsonl \
      --by domain,band --out data/work/vietnote/pro/slices/dev_interim_cs
  --benchmark <tên>: lấy manifest / catalog / profile của benchmark; --catalog none: không dùng catalog.
"""
import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np

from gipbench.bench import registry as BR
from gipbench.bench.evaluate import score_rows
from gipbench.core.evalstats import RATIOS
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import duration_band as band, read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.scoring import count_occ
from gipbench.core.textnorm import Catalog, normalize_hyp, normalize_ref

XRATIOS = dict(RATIOS)
XRATIOS.update({
    "term_recall_seen": ("hit_seen", "ref_seen"),
    "term_recall_unseen": ("hit_unseen", "ref_unseen"),
    "sub_rate": ("S", "n"),
    "del_rate": ("D", "n"),
    "ins_rate": ("I", "n"),
})
XCOUNT_KEYS = sorted({k for pair in XRATIOS.values() for k in pair})
MAIN_METRICS = ["wer", "cer", "cs_wer", "cs_wer_sd", "term_recall", "term_recall_seen", "term_recall_unseen",
                "boundary_ins_rate", "vi_only_wer", "en_hallucination_per100", "sub_rate", "del_rate", "ins_rate"]
SLICE_METRICS = ["wer", "cs_wer", "cs_wer_sd", "term_recall", "term_recall_seen", "term_recall_unseen"]


def build_lexicon(paths: Sequence[str], cat: Catalog, prof, label_field: str = "text_tagged") -> Set[str]:
    """Tập cụm span <en> (đã chuẩn hoá như ref của scorer) trong các manifest train."""
    lex: Set[str] = set()
    for p in paths:
        for r in read_jsonl(p):
            ref = r.get(label_field) or r.get("text_tagged") or ""
            if "<en" not in ref:
                continue
            for span in normalize_ref(prof.pre(ref), cat, "strict")[1]:
                lex.add(" ".join(span))
    return lex


def term_hits(ref_raw: str, hyp: str, cat: Catalog, prof, lexicon: Optional[Set[str]]) -> Dict[str, int]:
    """ref/hit theo lexicon, cùng quy tắc với term_recall của scorer (core.scoring.score_utt, mode strict)."""
    _, spans = normalize_ref(prof.pre(ref_raw), cat, "strict")
    ht = normalize_hyp(prof.pre(hyp), cat, "strict")
    out = {"ref_seen": 0, "hit_seen": 0, "ref_unseen": 0, "hit_unseen": 0}
    for t, c in Counter(spans).items():
        m = min(c, count_occ(ht, t))
        k = "seen" if lexicon is not None and " ".join(t) in lexicon else "unseen"
        out["ref_" + k] += c
        out["hit_" + k] += m
    return out


def ratio(s: Dict[str, float], metric: str) -> Optional[float]:
    num, den = XRATIOS[metric]
    return 100.0 * s.get(num, 0) / s[den] if s.get(den) else None


def sums(recs: Iterable[Dict]) -> Dict[str, float]:
    s: Dict[str, float] = Counter()
    for r in recs:
        for k in XCOUNT_KEYS:
            s[k] += r.get(k) or 0
    return dict(s)


def summarize(recs: Sequence[Dict], metrics: Sequence[str]) -> Dict:
    s = sums(recs)
    d = {"utt": len(recs), "hours": round(sum(float(r.get("duration") or 0) for r in recs) / 3600, 4)}
    d.update({m: ratio(s, m) for m in metrics})  # không làm tròn ở đây (tránh làm tròn hai lần khi hiển thị)
    d.update({k: int(s.get(k, 0)) for k in ("n", "n_en", "S", "D", "I", "ref_terms", "matched_terms",
                                              "ref_seen", "hit_seen", "ref_unseen", "hit_unseen")})
    return d


def paired_delta(recs_a: Sequence[Dict], recs_b: Sequence[Dict], metrics: Sequence[str], unit_key: str,
                 iters: int, seed: int) -> Dict[str, Dict]:
    """Δ = B − A trên câu chung id, CI95 bootstrap ghép cặp theo cụm (numpy, cùng chỉ số cụm cho hai hệ)."""
    a = {r["id"]: r for r in recs_a}
    b = {r["id"]: r for r in recs_b}
    ids = sorted(set(a) & set(b))
    units = sorted({str(a[i].get(unit_key) or i) for i in ids})
    uix = {u: k for k, u in enumerate(units)}
    keys = sorted({k for m in metrics for k in XRATIOS[m]})
    ma = np.zeros((len(units), len(keys)))
    mb = np.zeros((len(units), len(keys)))
    for i in ids:
        u = uix[str(a[i].get(unit_key) or i)]
        for j, k in enumerate(keys):
            ma[u, j] += a[i].get(k) or 0
            mb[u, j] += b[i].get(k) or 0
    kix = {k: j for j, k in enumerate(keys)}
    rng = np.random.RandomState(seed)
    draws = rng.randint(0, len(units), size=(iters, len(units))) if len(units) >= 2 else None
    out = {}
    for m in metrics:
        num, den = XRATIOS[m]
        ta, tb = ma.sum(0), mb.sum(0)
        pa = 100.0 * ta[kix[num]] / ta[kix[den]] if ta[kix[den]] else None
        pb = 100.0 * tb[kix[num]] / tb[kix[den]] if tb[kix[den]] else None
        res = {"a": pa, "b": pb, "delta": None if pa is None or pb is None else pb - pa, "ci95": None,
               "units": len(units), "n_common": len(ids)}
        if draws is not None and res["delta"] is not None:
            sa = ma[draws].sum(1)  # (iters, keys)
            sb = mb[draws].sum(1)
            ok = (sa[:, kix[den]] > 0) & (sb[:, kix[den]] > 0)
            d = (100.0 * sb[ok, kix[num]] / sb[ok, kix[den]]) - (100.0 * sa[ok, kix[num]] / sa[ok, kix[den]])
            if len(d):
                d = np.sort(d)
                res["ci95"] = [round(float(d[int(0.025 * len(d))]), 3), round(float(d[int(0.975 * len(d)) - 1]), 3)]
        out[m] = res
    return out


def slice_value(row: Dict, key: str) -> str:
    if key == "band":
        return band(row.get("duration"))
    v = row.get(key)
    return str(v) if v not in (None, "") else "unk"


def score_system(rows: List[Dict], hyps: Dict[str, str], cat: Catalog, prof, lexicon: Optional[Set[str]],
                 label_field: str, unit_key: str) -> List[Dict]:
    recs = score_rows(rows, hyps, cat, prof, label_field, "speaker", [])
    for r, rec in zip(rows, recs):
        th = term_hits(r.get(label_field) or r.get("text_tagged") or r.get("text") or "", hyps.get(r["id"], ""),
                       cat, prof, lexicon)
        if th["ref_seen"] + th["ref_unseen"] != rec.get("ref_terms", 0):  # phải khớp term_recall của scorer
            raise AssertionError(f"{r['id']}: ref_terms {rec.get('ref_terms')} != {th}")
        rec.update(th)
        rec["unit_x"] = str(r.get(unit_key) or r.get("speaker") or r["id"])
    return recs


def load_hyps(path: str) -> Dict[str, str]:
    return {h["id"]: h.get("hyp", "") for h in read_jsonl(path)}


def _resolve_inputs(args) -> Tuple[str, Optional[str], object]:
    bm = BR.load_benchmark(args.benchmark) if args.benchmark else {}
    manifest = args.manifest or BR.expand(bm.get("manifest"))
    if not manifest:
        raise SystemExit("cần --manifest hoặc --benchmark có manifest")
    if args.catalog == "none":
        catalog = None
    elif args.catalog:
        catalog = args.catalog
    elif bm:
        catalog = BR.expand(bm.get("catalog"))
    else:
        raise SystemExit("cần --catalog (đường dẫn hoặc 'none') khi không có --benchmark")
    prof = get_profile(args.profile or bm.get("profile") or "gipbench_strict_v1")
    return manifest, catalog, prof


def _load_lexicon(args, cat: Catalog, prof) -> Tuple[Optional[Set[str]], List[str]]:
    lexicon: Optional[Set[str]] = None
    lex_src: List[str] = []
    if args.ft_lexicon:
        lexicon = {line.strip() for line in Path(args.ft_lexicon).read_text(encoding="utf-8").splitlines() if line.strip()}
        lex_src.append(args.ft_lexicon)
    if args.ft_manifest:
        lexicon = (lexicon or set()) | build_lexicon(args.ft_manifest, cat, prof, "text_tagged")
        lex_src += args.ft_manifest
    return lexicon, lex_src


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest")
    ap.add_argument("--benchmark", help="tên benchmark (lấy manifest/catalog/profile nếu không ghi đè)")
    ap.add_argument("--catalog", help="đường dẫn catalog, hoặc 'none'")
    ap.add_argument("--profile")
    ap.add_argument("--label-field", default="text_tagged")
    ap.add_argument("--system", action="append", required=True, help="ten=hyps.jsonl (lặp lại được)")
    ap.add_argument("--baseline", help="tên hệ làm mốc cho Δ (mặc định: hệ đầu tiên)")
    ap.add_argument("--ft-manifest", action="append", default=[], help="manifest train để dựng lexicon FT")
    ap.add_argument("--ft-lexicon", help="file lexicon có sẵn (1 cụm/dòng)")
    ap.add_argument("--by", default="", help="các lát, cách nhau bằng dấu phẩy (region,domain,dataset,band,…)")
    ap.add_argument("--unit-key", default="speaker_cluster", help="trường manifest làm cụm bootstrap")
    ap.add_argument("--allow-missing", action="store_true", help="hyp thiếu tính là rỗng thay vì dừng")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    manifest, catalog, prof = _resolve_inputs(args)
    cat = Catalog.load(catalog)
    rows = read_jsonl(manifest)
    lexicon, lex_src = _load_lexicon(args, cat, prof)

    systems = []
    for s in args.system:
        k, v = s.split("=", 1)
        systems.append((k, v))
    base = args.baseline or systems[0][0]
    if base not in dict(systems):
        raise SystemExit(f"--baseline {base} không có trong --system")

    recs_by: Dict[str, List[Dict]] = {}
    info: Dict[str, Dict] = {}
    for name, path in systems:
        hyps = load_hyps(path)
        missing = [r["id"] for r in rows if r["id"] not in hyps]
        if missing and not args.allow_missing:
            raise SystemExit(f"{name}: thiếu {len(missing)} / {len(rows)} id trong {path}")
        recs_by[name] = score_system(rows, hyps, cat, prof, lexicon, args.label_field, args.unit_key)
        info[name] = {"hyps": path, "hyps_sha256": sha256_file(path), "missing": len(missing)}

    keys = [k for k in args.by.split(",") if k]
    out = {"manifest": manifest, "manifest_sha256": sha256_file(manifest), "catalog": catalog,
           "profile": prof.name, "label_field": args.label_field, "unit_key": args.unit_key,
           "iters": args.iters, "seed": args.seed, "baseline": base,
           "lexicon": None if lexicon is None else {"n_terms": len(lexicon), "sources": lex_src},
           "systems": {}, "deltas": {}, "slices": {}}
    for name, _ in systems:
        out["systems"][name] = dict(info[name], overall=summarize(recs_by[name], MAIN_METRICS))
        if name != base:
            out["deltas"][name] = paired_delta(recs_by[base], recs_by[name], MAIN_METRICS, "unit_x",
                                               args.iters, args.seed)
    row_by_id = {r["id"]: r for r in rows}
    for key in keys:
        vals = sorted({slice_value(r, key) for r in rows})
        out["slices"][key] = {}
        for v in vals:
            entry = {}
            for name, _ in systems:
                sub = [x for x in recs_by[name] if slice_value(row_by_id[x["id"]], key) == v]
                entry[name] = summarize(sub, SLICE_METRICS)
                if name != base:
                    sb = [x for x in recs_by[base] if slice_value(row_by_id[x["id"]], key) == v]
                    entry[name]["delta_vs_base"] = paired_delta(sb, sub, ["wer", "cs_wer_sd"], "unit_x",
                                                                args.iters, args.seed)
            out["slices"][key][v] = entry

    od = Path(args.out)
    od.mkdir(parents=True, exist_ok=True)
    (od / "slices.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    (od / "slices.md").write_text(render_md(out), encoding="utf-8")
    print(f"ghi {od / 'slices.json'} và slices.md")
    return out


def fmt(v, nd=2):
    return "—" if v is None else f"{v:.{nd}f}"


def fmt_ci(d, sep: str = ", "):
    if not d or d.get("delta") is None:
        return "—"
    ci = d.get("ci95")
    return f"{d['delta']:+.2f}" + (f" [{ci[0]:+.2f}{sep}{ci[1]:+.2f}]" if ci else "")


def render_md(out: Dict) -> str:
    sysn = list(out["systems"])
    lines = [f"# Lát đánh giá: {Path(out['manifest']).parent.name}", "",
             f"Manifest `{out['manifest']}` (sha256 {out['manifest_sha256'][:12]}), profile `{out['profile']}`, "
             f"catalog `{out['catalog']}`, cụm bootstrap `{out['unit_key']}`, {out['iters']} vòng, seed {out['seed']}.",
             "Lexicon FT: " + (f"{out['lexicon']['n_terms']} cụm từ {', '.join(out['lexicon']['sources'])}"
                               if out["lexicon"] else "không có (mọi thuật ngữ tính là chưa gặp)"), ""]
    cols = ["wer", "cs_wer", "cs_wer_sd", "term_recall", "term_recall_seen", "term_recall_unseen",
            "boundary_ins_rate", "vi_only_wer", "en_hallucination_per100"]
    lines += ["| Hệ | Câu | " + " | ".join(cols) + " | lượt đã gặp (đúng/tổng) | lượt chưa gặp (đúng/tổng) |",
              "| --- | ---: | " + " | ".join("---:" for _ in cols) + " | ---: | ---: |"]
    for n in sysn:
        o = out["systems"][n]["overall"]
        lines.append(f"| {n} | {o['utt']} | " + " | ".join(fmt(o[c]) for c in cols)
                     + f" | {o['hit_seen']}/{o['ref_seen']} | {o['hit_unseen']}/{o['ref_unseen']} |")
    if out["deltas"]:
        dm = ["wer", "cs_wer", "cs_wer_sd", "term_recall", "term_recall_seen", "term_recall_unseen",
              "en_hallucination_per100"]
        lines += ["", f"## Δ so với `{out['baseline']}` (điểm %, CI95 ghép cặp theo cụm)", "",
                  "| Hệ | " + " | ".join(dm) + " |", "| --- | " + " | ".join("---" for _ in dm) + " |"]
        for n, d in out["deltas"].items():
            lines.append(f"| {n} | " + " | ".join(fmt_ci(d[m]) for m in dm) + " |")
    for key, vals in out["slices"].items():
        lines += ["", f"## Theo `{key}` (WER; Δ WER so với `{out['baseline']}`)", "",
                  "| Lát | Câu | " + " | ".join(sysn) + " |", "| --- | ---: | " + " | ".join("---" for _ in sysn) + " |"]
        for v, entry in vals.items():
            cells = []
            for n in sysn:
                e = entry[n]
                c = fmt(e["wer"])
                if "delta_vs_base" in e:
                    c += f" ({fmt_ci(e['delta_vs_base']['wer'])})"
                cells.append(c)
            lines.append(f"| {v} | {entry[sysn[0]]['utt']} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    main()
