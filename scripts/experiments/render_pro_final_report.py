#!/usr/bin/env python3
"""Sinh báo cáo chấm cuối TODO_pro (mục 8.3 / lịch 06–07/12) từ JSON, không gõ số tay.

Đọc data/work/vietnote/pro/final/scores/<set>/vs_<mốc>/slices.json (do `run_pro_final_eval.py score` ghi), meta giải
mã (RTF) của tokens/<hệ>/<set>.jsonl.meta.json, meta Whisper và đầu ra hybrid / router để đếm câu ghép, câu đi
Gipformer. Ra Markdown và JSON tóm tắt.

  python scripts/experiments/render_pro_final_report.py --out reports/pro/final_2026-12-07.md
  --final <thư mục>: thư mục gốc khác (để thử trên bản giả).
  --seed-screen <thư mục>: kết quả sàng lọc 3 seed công thức A0 trên dev (L4); mặc định pro/screen/ve03a_seeds_colab.
"""
import argparse
import json
import statistics
from pathlib import Path

from gipbench.bench.slices import fmt as f2, fmt_ci
from gipbench.core.paths import REPO

FINAL = REPO / "data/work/vietnote/pro/final"
SET_ORDER = ["e0_fresh", "g0", "c1", "c0", "hf"]
SET_LABEL = {
    "e0_fresh": "E0 sạch: ViMD test, Bud500, Speech-MASSIVE dev + test, PhoAudiobook (chấm MỘT lần)",
    "g0": "G0 general-v1.0 (đã nhìn)",
    "c1": "C1 G-Group CS (đã nhìn)",
    "c0": "C0 code-switch-v1.1, OM (đã nhìn)",
    "hf": "HF: FLEURS, GigaSpeech2, VietMed 8 kHz (đã nhìn)",
}
SYS_ORDER = ["base", "ve03a", "ve03a_int8", "ve03a+hyb", "ve03a+router_gip15", "gip15", "base+hyb", "ve03a+hyb_all"]
SYS_LABEL = {
    "base": "VietNote Base FP32",
    "ve03a": "A0 `ve03a_wise065` FP32",
    "ve03a_int8": "A0 INT8 (CPU / on-device)",
    "ve03a+hyb": "A0 + Whisper (hybrid v2, câu nghi)",
    "ve03a+router_gip15": "Router R2: A0 + Gipformer + Whisper",
    "gip15": "Gipformer 1.5 INT8 (tham chiếu)",
    "base+hyb": "Base + Whisper (đối chứng: tách phần lợi của FT khi có Whisper)",
    "ve03a+hyb_all": "A0 + Whisper ghép mọi câu (báo kèm)",
}
METRICS = [("wer", "WER"), ("cs_wer_sd", "CS-WER S+D"), ("term_recall_unseen", "Recall chưa gặp"),
           ("en_hallucination_per100", "Token Latin / 100 câu")]


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def fci(d):
    return fmt_ci(d, sep="; ")


def ci_below_zero(d):
    return bool(d and d.get("ci95") and d["ci95"][1] < 0)


def rtf_of(final: Path, system: str, s: str):
    m = load(final / "tokens" / system / f"{s}.jsonl.meta.json")
    return None if not m else m.get("rtf")


def whisper_cost(final: Path, s: str, system: str = "ve03a"):
    """Giây GPU Whisper cho các câu nghi của bộ s (meta decode_whisper_dev), cộng phần _all nếu bộ chạy mọi câu."""
    out = {}
    for tag, p in (("suspects", final / "whisper" / system / f"{s}.jsonl.meta.json"),
                   ("all", final / "whisper" / "_all" / f"{s}.jsonl.meta.json")):
        m = load(p)
        if m:
            out[tag] = {"utts": m.get("total_utts"), "decode_s": m.get("decode_s"), "audio_s": m.get("total_audio_s")}
    return out


def count_jsonl(p: Path, key, pred):
    if not p.is_file():
        return None
    n = 0
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.strip():
            n += bool(pred(json.loads(line).get(key)))
    return n


def set_section(final: Path, s: str, summary: dict):
    vb = load(final / "scores" / s / "vs_base" / "slices.json")
    if vb is None:
        return [f"## {SET_LABEL[s]}", "", "_Chưa chấm._", ""]
    vh = load(final / "scores" / s / "vs_ve03a_hyb" / "slices.json")
    systems = [n for n in SYS_ORDER if n in vb["systems"]] + [n for n in vb["systems"] if n not in SYS_ORDER]
    overall = {n: vb["systems"][n]["overall"] for n in systems}
    mets = [(k, lab) for k, lab in METRICS if any(overall[n].get(k) is not None for n in systems)]
    first = overall[systems[0]]
    lines = [f"## {SET_LABEL[s]}", "",
             f"{first['utt']} câu, {first['hours']:.2f} giờ. Cụm bootstrap `{vb['unit_key']}` ({vb['iters']} vòng, seed "
             f"{vb['seed']}). Manifest sha256 `{vb['manifest_sha256'][:12]}`.", ""]
    head = "| Hệ | " + " | ".join(lab for _, lab in mets) + " | " + " | ".join(f"Δ {lab} so với Base" for _, lab in mets) + " |"
    lines += [head, "| --- | " + " | ".join("---:" for _ in mets) + " | " + " | ".join("---" for _ in mets) + " |"]
    sm = {"utt": first["utt"], "hours": first["hours"], "systems": {}}
    for n in systems:
        d = vb["deltas"].get(n, {})
        lines.append(f"| {SYS_LABEL.get(n, n)} | " + " | ".join(f2(overall[n].get(k)) for k, _ in mets) + " | "
                     + " | ".join("—" if n == vb["baseline"] else fci(d.get(k)) for k, _ in mets) + " |")
        sm["systems"][n] = {"overall": {k: overall[n].get(k) for k, _ in mets},
                            "delta_vs_base": {k: d.get(k) for k, _ in mets} if d else None}
    if vh:
        lines += ["", "So với A0 + Whisper (mốc của router):", ""]
        for n in ("ve03a+router_gip15", "gip15", "ve03a+hyb_all", "ve03a"):
            d = vh["deltas"].get(n)
            if d:
                lines.append(f"- {SYS_LABEL.get(n, n)}: " + "; ".join(f"Δ{lab} {fci(d.get(k))}" for k, lab in mets))
                sm["systems"].setdefault(n, {})["delta_vs_hyb"] = {k: d.get(k) for k, _ in mets}
    # đếm hoạt động của hybrid / router
    hy = count_jsonl(final / "tokens" / "ve03a+hyb" / f"{s}.jsonl", "splices", lambda x: (x or 0) > 0)
    rg = count_jsonl(final / "tokens" / "ve03a+router_gip15" / f"{s}.jsonl", "src", lambda x: x == "gip")
    wc = whisper_cost(final, s)
    act = []
    if hy is not None:
        act.append(f"hybrid ghép ở {hy} câu")
    if rg is not None:
        act.append(f"router đưa {rg} / {first['utt']} câu sang Gipformer")
    if "suspects" in wc:
        act.append(f"Whisper chạy trên {wc['suspects']['utts']} câu nghi")
    if "all" in wc:
        act.append(f"C1 / C0 có Whisper cho mọi câu ({wc['all']['utts']} câu), chỉ câu nghi được ghép")
    if act:
        lines += ["", "Hoạt động: " + "; ".join(act) + "."]
    sm["activity"] = {"hyb_spliced_utts": hy, "router_to_gip": rg, "whisper": wc}
    for key, vals in vb["slices"].items():
        lines += ["", f"Theo `{key}` (WER; Δ so với Base, CI95):", "",
                  "| Lát | Câu | " + " | ".join(SYS_LABEL.get(n, n) for n in systems) + " |",
                  "| --- | ---: | " + " | ".join("---" for _ in systems) + " |"]
        for v, entry in vals.items():
            cells = []
            for n in systems:
                e = entry.get(n) or {}
                c = f2(e.get("wer"))
                if "delta_vs_base" in e:
                    c += f" ({fci(e['delta_vs_base'].get('wer'))})"
                cells.append(c)
            lines.append(f"| {v} | {entry[systems[0]]['utt']} | " + " | ".join(cells) + " |")
        sm.setdefault("slices", {})[key] = {v: {n: (entry.get(n) or {}).get("wer") for n in systems}
                                            for v, entry in vals.items()}
    summary["sets"][s] = sm
    return lines + [""]


def gates(final: Path, summary: dict):
    """Cổng Phụ lục A đo được trên các bộ chấm cuối (C2 chưa có, nên CS chỉ đối chiếu trên C1 / C0 đã nhìn)."""
    rows = []
    e0 = load(final / "scores" / "e0_fresh" / "vs_base" / "slices.json")
    if e0:
        d = e0["deltas"].get("ve03a", {}).get("wer")
        rows.append(("Phổ thông, một model: E0 sạch ΔWER ≤ −0,5 và CI < 0", fci(d),
                     "đạt" if d and d["delta"] <= -0.5 and ci_below_zero(d) else "không đạt"))
        reg = (e0.get("slices") or {}).get("region", {})
        c = (reg.get("Central") or {}).get("ve03a", {}).get("delta_vs_base", {}).get("wer")
        if c:
            rows.append(("Giọng vùng, một model: giọng Trung (ViMD test) ΔWER ≤ −1,0 và CI < 0", fci(c),
                         "đạt" if c["delta"] <= -1.0 and ci_below_zero(c) else "không đạt"))
        lat = [(n, e0["systems"][n]["overall"].get("en_hallucination_per100")) for n in ("base", "ve03a", "ve03a+hyb")
               if n in e0["systems"]]
        lb = dict(lat).get("base")
        for n, v in lat:
            if n != "base" and v is not None and lb is not None:
                rows.append((f"Token Latin phát sinh trên E0 sạch ≤ Base + 0,5 ({SYS_LABEL[n]})", f"{v:.2f} so với {lb:.2f}",
                             "đạt" if v <= lb + 0.5 else "không đạt"))
    for s in ("c1", "c0"):
        sc = load(final / "scores" / s / "vs_base" / "slices.json")
        if not sc:
            continue
        for n in ("ve03a", "ve03a+hyb"):
            d = sc["deltas"].get(n, {})
            sd, ru = d.get("cs_wer_sd"), d.get("term_recall_unseen")
            if sd:
                rows.append((f"CS ({s.upper()}, đã nhìn, thay cho C2): S+D ≤ −3 và CI < 0, {SYS_LABEL[n]}", fci(sd),
                             "đạt" if sd["delta"] <= -3 and ci_below_zero(sd) else "không đạt"))
            if ru and ru.get("delta") is not None:
                ok = ru["delta"] >= 5 and ru.get("ci95") and ru["ci95"][0] > 0
                rows.append((f"CS ({s.upper()}): recall chưa gặp ≥ +5 và CI > 0, {SYS_LABEL[n]}", fci(ru),
                             "đạt" if ok else "không đạt"))
    summary["gates"] = [{"gate": g, "value": v, "result": r} for g, v, r in rows]
    if not rows:
        return []
    return ["## Cổng Phụ lục A đo được", "", "| Cổng | Số đo | Kết quả |", "| --- | --- | --- |"] + \
        [f"| {g} | {v} | {r} |" for g, v, r in rows] + [""]


SEED_SYSTEMS = [("ve03a", "A0 (seed cấu hình, máy)"), ("ve03a_s1c_w065", "s1 (Colab)"), ("ve03a_s2c_w065", "s2 (Colab)")]
SEED_ROWS = [("dev_v2_vi_select", "wer"), ("dev_v2_vi_select", "en_hallucination_per100"),
             ("dev_cs_v0_select", "cs_wer_sd"), ("dev_cs_v0_select", "term_recall_unseen"),
             ("dev_interim_cs", "cs_wer_sd"), ("dev_interim_cs", "term_recall_unseen"), ("dev_med_diag72", "cs_wer_sd")]


def seed_section(screen: Path, summary: dict):
    """Độ ổn định của công thức A0 qua 3 seed (luật L4), trên dev; đặt cạnh số A0 để không phóng đại lợi ích."""
    labels = dict(METRICS)
    rows, out = [], {}
    for lat, m in SEED_ROWS:
        sl = load(screen / lat / "slices.json")
        if not sl:
            continue
        sysd = sl.get("systems") or {}
        vals = [((sysd.get(n) or {}).get("overall") or {}).get(m) for n, _ in SEED_SYSTEMS]
        if any(v is None for v in vals):
            continue
        base = ((sysd.get("base") or {}).get("overall") or {}).get(m)
        mean, sd = statistics.mean(vals), statistics.stdev(vals)
        out[f"{lat}:{m}"] = {"base": base, "seeds": dict(zip([n for n, _ in SEED_SYSTEMS], vals)), "mean": mean, "sd": sd}
        rows.append(f"| {lat} | {labels.get(m, m)} | {f2(base)} | " + " | ".join(f2(v) for v in vals)
                    + f" | {mean:.2f} ± {sd:.2f} |")
    if not rows:
        return []
    summary["seeds"] = out
    return ["## Độ ổn định theo seed của công thức A0 (dev, L4)", "",
            "Cùng cấu hình `vietnote_ve03a_freeze_low_enc`, `epoch-1_avg` + WiSE α 0,65, giải mã offline FP32. "
            "s1, s2 train trên Colab (GPU khác, torch / k2 khác), nên độ lệch gồm cả khác biệt môi trường. "
            "Bàn giao là A0; đọc số của A0 ở các bảng dưới cùng với trung bình 3 seed ở đây.", "",
            "| Dev | Metric | Base | " + " | ".join(l for _, l in SEED_SYSTEMS) + " | mean ± sd |",
            "| --- | --- | ---: | " + " | ".join("---:" for _ in SEED_SYSTEMS) + " | ---: |"] + rows + [""]


def rtf_section(final: Path, summary: dict):
    lines = ["## Tốc độ", "", "RTF giải mã VietNote / Gipformer trên CPU (4 luồng, máy dùng chung, có lúc chạy song song "
             "với Whisper nên là cận trên). Whisper large-v3 INT8 trên GPU RTX 3050 4 GB, chỉ cho câu nghi.", "",
             "| Bộ | " + " | ".join(SYS_LABEL[n] for n in ("base", "ve03a", "ve03a_int8", "gip15")) + " | Whisper (giây GPU / giờ audio của bộ) |",
             "| --- | " + " | ".join("---:" for _ in range(4)) + " | ---: |"]
    summary["rtf"] = {}
    for s in SET_ORDER:
        r = {n: rtf_of(final, n, s) for n in ("base", "ve03a", "ve03a_int8", "gip15")}
        sl = (summary["sets"].get(s) or {})
        wc = (sl.get("activity") or {}).get("whisper") or {}
        w = wc.get("suspects") or wc.get("all")
        per_h = None
        if w and sl.get("hours") and w.get("decode_s") is not None:
            per_h = w["decode_s"] / sl["hours"]
        if all(v is None for v in r.values()) and per_h is None:
            continue
        summary["rtf"][s] = {"cpu": r, "whisper_gpu_s_per_audio_hour": per_h}
        lines.append(f"| {s} | " + " | ".join("—" if v is None else f"{v:.3f}" for v in r.values()) + " | "
                     + ("—" if per_h is None else f"{per_h:.0f}") + " |")
    return lines + [""]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--final", default=str(FINAL))
    ap.add_argument("--title", default="Báo cáo chấm cuối VietNote (TODO_pro)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed-screen", default=str(REPO / "data/work/vietnote/pro/screen/ve03a_seeds_colab"))
    args = ap.parse_args()
    final = Path(args.final)
    summary = {"final_dir": str(final), "sets": {}}
    body = []
    for s in SET_ORDER:
        body += set_section(final, s, summary)
    head = [f"# {args.title}", "",
            "Sinh tự động bởi `scripts/experiments/render_pro_final_report.py` từ JSON trong "
            f"`{final.relative_to(REPO) if final.is_relative_to(REPO) else final}`. Mọi Δ là điểm %, CI95 bootstrap ghép cặp "
            "theo cụm. Chỉ E0 sạch là số chưa từng nhìn; các bộ khác đã dùng để đối chiếu trước đây.", ""]
    out = head + gates(final, summary) + seed_section(Path(args.seed_screen), summary) + body + rtf_section(final, summary)
    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(out) + "\n", encoding="utf-8")
    p.with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ghi {p} và {p.with_suffix('.json')}")


if __name__ == "__main__":
    main()
