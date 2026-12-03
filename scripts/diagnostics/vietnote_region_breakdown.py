"""Phân rã lỗi theo vùng giọng trên dev_v2_vi@1 (ViMD valid) từ các hyps đã lưu. Chỉ đọc, không giải mã lại.

Ra: WER theo vùng / tỉnh / dải thời lượng / giới, S-D-I theo vùng, CI95 (bootstrap cụm người nói) cho khoảng cách
Trung-Bắc và Nam-Bắc, phân loại lỗi thay thế (gipbench.core.viet_syllable: chỉ sai thanh, chỉ sai âm đầu, âm cuối
n/ng t/c, nguyên âm, nhãn thiếu dấu, biến thể vùng, khác) và ma trận nhầm thanh theo vùng.

Chạy từ gốc repo (PowerShell):
  $env:PYTHONUTF8 = '1'
  .venv/gipbench-win/Scripts/python.exe scripts/diagnostics/vietnote_region_breakdown.py
  .venv/gipbench-win/Scripts/python.exe scripts/diagnostics/vietnote_region_breakdown.py \
      --system tenmoi=data/work/.../dev_v2_vi_offline_fp32.jsonl --out data/work/vietnote/analysis/region_x
"""

import argparse
import json
import random
from collections import Counter, defaultdict

from gipbench.bench.evaluate import score_rows
from gipbench.core import release as R
from gipbench.core.align import align
from gipbench.core.manifest import duration_band as band, read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import Catalog, normalize_hyp, normalize_ref
from gipbench.core.viet_syllable import classify_sub, is_ascii_alpha, tone_pair

DEFAULT_SYSTEMS = {
    "pretrained": "data/work/vietnote/runs/_pretrained_sherpa_cache/dev_v2_vi_offline_fp32.jsonl",
    "ve02_w065": "data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/ve02_ep1_avg_wise065/dev_v2_vi_offline_fp32.jsonl",
    "ve03a_w065": "data/work/vietnote/runs/ve03a_wise065/confirm/ve03a_wise065/dev_v2_vi_offline_fp32.jsonl",
}
MANIFEST = "data/releases/dev/dev_v2_vi@1/manifest.jsonl"
REGIONS = ("North", "Central", "South")
# Từ địa phương ít gặp trong văn viết chuẩn (bỏ các từ nhập nhằng với từ ghép chuẩn như mô/tê/răng/ni/chi/mạ/o).
DIALECT = {
    "central": {"rứa", "ri", "nớ", "nờ", "chừ", "mần", "chộ", "nỏ", "choa", "tau", "mi", "eng", "ngái", "nác", "trốc",
                "đọi", "nhởi", "bựa", "tề", "hỉ", "mụ", "rầy", "ả"},
    "south": {"ổng", "bả", "ảnh", "hổng", "hông", "nhứt", "thiệt", "dìa", "dzậy", "dzô", "bển", "hổm", "mầy",
              "heng", "nghen", "nhen", "hen", "nhơn"},
}


def _wer(recs, ids):
    e = sum(recs[i]["err"] for i in ids)
    n = sum(recs[i]["n"] for i in ids)
    return round(100.0 * e / max(n, 1), 3), n


def _bootstrap_gaps(rows, meta, recs_by_sys, table, systems, iters: int, seed: int):
    spk = defaultdict(list)
    for r in rows:
        spk[r.get("speaker_cluster") or r["id"]].append(r["id"])
    clusters = sorted(spk)
    gaps = {}
    for name in systems:
        rng = random.Random(seed)
        draws = {"Central-North": [], "South-North": []}
        for _ in range(iters):
            agg = defaultdict(lambda: [0, 0])
            for c in (rng.choice(clusters) for _ in clusters):
                for i in spk[c]:
                    rr = recs_by_sys[name][i]
                    a = agg[meta[i]["region"]]
                    a[0] += rr["err"]
                    a[1] += rr["n"]
            w = {k: 100.0 * v[0] / v[1] for k, v in agg.items() if v[1]}
            if set(REGIONS) <= set(w):
                draws["Central-North"].append(w["Central"] - w["North"])
                draws["South-North"].append(w["South"] - w["North"])
        for k, v in draws.items():
            v.sort()
            point = table[f"region|{k.split('-')[0]}"][name] - table["region|North"][name]
            gaps[f"{name}|{k}"] = {"point": round(point, 3), "ci95": [round(v[int(0.025 * len(v))], 3),
                                                                      round(v[int(0.975 * len(v)) - 1], 3)]}
    return gaps


def _analyze_errors(rows, hyps, recs, groups, cat, prof):
    cats = {reg: Counter() for reg in REGIONS}
    pairs = {reg: Counter() for reg in REGIONS}
    tones = {reg: Counter() for reg in REGIONS}
    dialect_hits = {reg: Counter() for reg in REGIONS}
    dialect_ref = {reg: Counter() for reg in REGIONS}
    unaccented_utts = {reg: [] for reg in REGIONS}
    for r in rows:
        reg = r["region"]
        rt = [t.tok for t in normalize_ref(prof.pre(r["text_tagged"]), cat, prof.catalog_mode)[0]]
        ht = normalize_hyp(prof.pre(hyps[r["id"]]), cat, prof.catalog_mode)
        vi_like = [t for t in rt if t.isalpha() and not en_like(t)]
        if vi_like:
            ratio = sum(is_ascii_alpha(t) for t in vi_like) / len(vi_like)
            if ratio >= 0.6:  # văn bản Việt bình thường ~20-35% âm tiết không dấu; ≥ 60% gần như chắc là gõ thiếu dấu
                unaccented_utts[reg].append((r["id"], round(ratio, 2), recs[r["id"]]["err"]))
        for tok in rt:
            for d, lex in DIALECT.items():
                if tok in lex:
                    dialect_ref[reg][d] += 1
        for op, i, j in align(rt, ht):
            if op == "S":
                c = classify_sub(rt[i], ht[j])
                cats[reg][c] += 1
                pairs[reg][f"{rt[i]}->{ht[j]}"] += 1
                if c == "tone_only":
                    tp = tone_pair(rt[i], ht[j])
                    if tp:
                        tones[reg][f"{tp[0]}->{tp[1]}"] += 1
                for d, lex in DIALECT.items():
                    if rt[i] in lex:
                        dialect_hits[reg][f"{d}_sub"] += 1
            elif op == "D":
                for d, lex in DIALECT.items():
                    if rt[i] in lex:
                        dialect_hits[reg][f"{d}_del"] += 1

    # WER sau khi tha hai lớp không phải lỗi âm học (nhãn thiếu dấu, biến thể vùng). Chỉ là ước lượng điểm.
    adjusted = {}
    for reg in REGIONS:
        ids = groups[f"region|{reg}"]
        e = sum(recs[i]["err"] for i in ids)
        n = sum(recs[i]["n"] for i in ids)
        forgiven = cats[reg]["label_no_diacritic"] + cats[reg]["lexical_variant"]
        adjusted[reg] = {"wer": round(100 * e / n, 3), "wer_adjusted": round(100 * (e - forgiven) / n, 3),
                         "forgiven_subs": forgiven, "unaccented_utts": len(unaccented_utts[reg]),
                         "unaccented_utt_errors": sum(x[2] for x in unaccented_utts[reg])}
    adjusted["gap_central_north_adjusted"] = round(adjusted["Central"]["wer_adjusted"]
                                                   - adjusted["North"]["wer_adjusted"], 3)
    adjusted["gap_south_north_adjusted"] = round(adjusted["South"]["wer_adjusted"]
                                                 - adjusted["North"]["wer_adjusted"], 3)
    return {
        "n_tok_by_region": {reg: _wer(recs, groups[f"region|{reg}"])[1] for reg in REGIONS},
        "adjusted_by_region": adjusted,
        "unaccented_utts": {k: v[:50] for k, v in unaccented_utts.items()},
        "substitution_classes": {k: dict(v) for k, v in cats.items()},
        "tone_confusions": {k: dict(v.most_common()) for k, v in tones.items()},
        "top_substitutions": {k: v.most_common(30) for k, v in pairs.items()},
        "dialect_tokens_in_ref": {k: dict(v) for k, v in dialect_ref.items()},
        "dialect_tokens_wrong": {k: dict(v) for k, v in dialect_hits.items()},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=MANIFEST)
    ap.add_argument("--system", action="append", default=[], help="ten=duong_dan_hyps.jsonl (lặp lại được)")
    ap.add_argument("--no-default-systems", action="store_true", help="chỉ dùng các --system truyền vào")
    ap.add_argument("--analysis-system", default="pretrained", help="hệ dùng cho phân loại lỗi thay thế")
    ap.add_argument("--out", default="data/work/vietnote/analysis/region_dev_v2_vi")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    systems = {} if args.no_default_systems else dict(DEFAULT_SYSTEMS)
    for s in args.system:
        k, v = s.split("=", 1)
        systems[k] = v
    if args.analysis_system not in systems:
        raise SystemExit(f"--analysis-system {args.analysis_system} không có trong {list(systems)}")
    rows = read_jsonl(str(REPO / args.manifest))
    meta = {r["id"]: r for r in rows}
    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")

    hyps_by_sys, recs_by_sys = {}, {}
    for name, p in systems.items():
        hyps = {r["id"]: r["hyp"] for r in read_jsonl(str(REPO / p))}
        missing = [r["id"] for r in rows if r["id"] not in hyps]
        if missing:
            raise SystemExit(f"{name}: thiếu {len(missing)} id trong {p}")
        hyps_by_sys[name] = hyps
        recs_by_sys[name] = {r["id"]: r for r in score_rows(rows, hyps, cat, prof, "text_tagged", "speaker", [])}
    first = next(iter(systems))

    groups = defaultdict(list)
    for r in rows:
        groups["all|all"].append(r["id"])
        groups[f"region|{r['region']}"].append(r["id"])
        groups[f"band|{band(float(r['duration']))}"].append(r["id"])
        groups[f"region_band|{r['region']}|{band(float(r['duration']))}"].append(r["id"])
        groups[f"gender|{r.get('gender')}"].append(r["id"])
        groups[f"province|{r['region']}|{r['province']}"].append(r["id"])
    table = {
        g: {"utt": len(ids), **{n: _wer(recs_by_sys[n], ids)[0] for n in systems}, "n_tok": _wer(recs_by_sys[first], ids)[1]}
        for g, ids in sorted(groups.items())
    }
    sdi = {
        reg: {n: {k: sum(recs_by_sys[n][i].get(k, 0) for i in groups[f"region|{reg}"]) for k in ("S", "D", "I")}
              for n in systems}
        for reg in REGIONS
    }
    gaps = _bootstrap_gaps(rows, meta, recs_by_sys, table, systems, args.iters, args.seed)
    analysis = _analyze_errors(rows, hyps_by_sys[args.analysis_system], recs_by_sys[args.analysis_system],
                               groups, cat, prof)

    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "manifest": args.manifest, "systems": systems, "profile": "gipbench_strict_v1", "seed": args.seed,
        "iters": args.iters, "table": table, "sdi_by_region": sdi, "region_gap": gaps,
        "analysis_system": args.analysis_system, **analysis,
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = ["# Lỗi theo vùng giọng trên dev_v2_vi@1", "", f"Hệ: {', '.join(systems)} · profile gipbench_strict_v1", ""]
    lines += ["| Lát | Câu | Token | " + " | ".join(systems) + " |",
              "| --- | ---: | ---: | " + " | ".join("---:" for _ in systems) + " |"]
    for g, v in table.items():
        if g.startswith(("all|", "region|", "band|", "region_band|", "gender|")):
            lines.append(f"| {g} | {v['utt']} | {v['n_tok']} | " + " | ".join(f"{v[s]:.2f}" for s in systems) + " |")
    lines += ["", "## Khoảng cách vùng (điểm %, CI95 bootstrap cụm người nói)", ""]
    for k, v in gaps.items():
        lines.append(f"- `{k}`: {v['point']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]")
    keys = sorted({c for v in cats.values() for c in v})
    lines += ["", f"## Phân loại lỗi thay thế ({name}; số lỗi và số trên 1 000 token)", "",
              "| Vùng | " + " | ".join(keys) + " |", "| --- | " + " | ".join("---:" for _ in keys) + " |"]
    for reg, c in cats.items():
        lines.append(f"| {reg} | " + " | ".join(f"{c[k]} ({1000 * c[k] / ntok[reg]:.1f})" for k in keys) + " |")
    lines += ["", f"## Nhầm thanh trong lỗi chỉ sai thanh ({name}, 8 cặp nhiều nhất mỗi vùng)", ""]
    for reg in REGIONS:
        top = ", ".join(f"{k} {v}" for k, v in tones[reg].most_common(8))
        lines.append(f"- {reg}: {top}")
    lines.append(f"- Thanh: {', '.join(TONES)}")
    lines += ["", f"## WER sau khi tha nhãn thiếu dấu và biến thể vùng ({name}, ước lượng điểm)", ""]
    for reg in REGIONS:
        a = adjusted[reg]
        lines.append(f"- {reg}: {a['wer']:.2f} -> {a['wer_adjusted']:.2f} (tha {a['forgiven_subs']} lỗi thay thế; "
                     f"{a['unaccented_utts']} câu nhãn ≥ 60% âm tiết không dấu, {a['unaccented_utt_errors']} lỗi)")
    lines.append(f"- Khoảng cách Trung-Bắc sau khi tha: {adjusted['gap_central_north_adjusted']:+.2f}; "
                 f"Nam-Bắc: {adjusted['gap_south_north_adjusted']:+.2f}")
    lines += ["", "## Từ địa phương (từ điển hẹp, cận dưới)", ""]
    for reg in cats:
        lines.append(f"- {reg}: trong ref {dict(dialect_ref[reg])}, bị sai {dict(dialect_hits[reg])}")
    prov = [(v[name], g.split("|")[1], g.split("|")[2], v["utt"]) for g, v in table.items()
            if g.startswith("province|") and v["utt"] >= 15]
    prov.sort(reverse=True)
    lines += ["", f"## Tỉnh khó nhất ({name}, ≥ 15 câu)", ""]
    lines += [f"- {p[2]} ({p[1]}, {p[3]} câu): {p[0]:.2f}%" for p in prov[:12]]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"ghi {out / 'report.md'}")


if __name__ == "__main__":
    main()
