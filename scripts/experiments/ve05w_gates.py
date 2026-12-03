#!/usr/bin/env python3
"""Áp cổng giai đoạn VE05w (configs/research/pro/ve05w.yaml, stage_gate_vs_A0) lên kết quả screen_pro_candidates.py.
Chỉ đọc các nửa *_select (và dev_interim_cs chẩn đoán); không đọc *_report.

  python scripts/experiments/ve05w_gates.py --screen data/work/vietnote/pro/screen/ve05w_a1 \
      --screen data/work/vietnote/pro/screen/ve05w_a1b --out data/work/vietnote/pro/screen/ve05w_gates.md
"""
import argparse
import json
from pathlib import Path

from gipbench.bench.slices import fmt, fmt_ci

BASE = "ve03a"


def load(d: Path, lat: str):
    p = d / lat / "slices.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def dl(x, key):
    d = (x or {}).get(key) or {}
    return d.get("delta"), (d.get("ci95") or [None, None])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--screen", action="append", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    rows = []
    for sd in map(Path, args.screen):
        vi, cs = load(sd, "dev_v2_vi_select"), load(sd, "dev_interim_cs")
        if vi is None:
            continue
        for cand in vi["deltas"]:
            if cand in ("base", "ve02"):
                continue
            d = vi["deltas"][cand]
            w, wci = dl(d, "wer")
            hal_a0 = vi["systems"][BASE]["overall"].get("en_hallucination_per100")
            hal = vi["systems"][cand]["overall"].get("en_hallucination_per100")
            reg = {k: v[cand]["delta_vs_base"]["wer"]["delta"] for k, v in vi["slices"].get("region", {}).items()}
            sd_cs, sd_ci = dl((cs or {}).get("deltas", {}).get(cand), "cs_wer_sd")
            rc, rc_ci = dl((cs or {}).get("deltas", {}).get(cand), "term_recall")
            g = {
                "dev_v2_vi_wer": w is not None and w <= -0.20 and wci[1] is not None and wci[1] < 0,
                "central": reg.get("Central", 9) <= 0 and all(v <= 0.30 for v in reg.values()),
                "hallucination": hal is not None and hal_a0 is not None and hal <= hal_a0 + 0.5,
                "cs_guard": sd_cs is not None and sd_cs <= 2.0 and rc is not None and rc >= -2.0,
            }
            rows.append({"cand": cand, "screen": sd.name, "wer": vi["systems"][cand]["overall"]["wer"], "d_wer": w,
                         "d_wer_ci": wci, "regions": reg, "hal": hal, "hal_a0": hal_a0, "cs_sd": sd_cs, "cs_sd_ci": sd_ci,
                         "cs_recall": rc, "gates": g, "pass": all(g.values())})
    lines = ["# VE05w: cổng giai đoạn so với A0 (ve03a_wise065), chỉ trên nửa select", "",
             "Cổng: ΔWER dev_v2_vi_select ≤ −0,20 với cận trên CI95 < 0; Δ Trung ≤ 0 và không vùng nào > +0,30; "
             "token Latin phát sinh ≤ A0 + 0,5; dev_interim_cs ΔS+D ≤ +2,0 và Δrecall ≥ −2,0.", "",
             "| Ứng viên | WER | ΔWER [CI95] | Δ Bắc / Trung / Nam | Latin /100 (A0) | interim ΔS+D [CI95] | interim Δrecall | Cổng |",
             "| --- | ---: | --- | --- | --- | --- | ---: | --- |"]
    for r in sorted(rows, key=lambda x: x["wer"]):
        reg = " / ".join(f"{r['regions'].get(k, float('nan')):+.2f}" for k in ("North", "Central", "South"))
        fail = [k for k, v in r["gates"].items() if not v]
        d_wer = fmt_ci({"delta": r["d_wer"], "ci95": r["d_wer_ci"]})
        d_cs = fmt_ci({"delta": r["cs_sd"], "ci95": r["cs_sd_ci"]})
        cs_rec = "—" if r["cs_recall"] is None else f"{r['cs_recall']:+.2f}"
        lines.append(f"| {r['cand']} | {fmt(r['wer'])} | {d_wer} | "
                     f"{reg} | {fmt(r['hal'])} ({fmt(r['hal_a0'])}) | "
                     f"{d_cs} | {cs_rec} | "
                     f"{'ĐẠT' if r['pass'] else 'trượt: ' + ', '.join(fail)} |")
    passing = [r for r in rows if r["pass"]]
    best = min(passing, key=lambda x: x["wer"]) if passing else None
    lines += ["", f"Chọn: **{best['cand']}**" if best else "Không ứng viên nào đạt: giữ ve03a_wise065 (A0) làm model bàn giao."]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps({"rows": rows, "selected": best and best["cand"]},
                                                              ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
