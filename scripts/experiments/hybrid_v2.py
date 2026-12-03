#!/usr/bin/env python3
"""Hybrid v2 (conf_splice) — chạy ghép, quét lưới và chấm trên dev (TODO_pro mục 3.8, đăng ký ở
configs/research/pro/hybrid_conf_splice.yaml).

  # quét: mỗi --set là tên=manifest,vn_tokens.jsonl,wh_words.jsonl[,bandwidth.jsonl]
  python scripts/experiments/hybrid_v2.py sweep --grid vi_guard \
      --set dev_v2_vi_select=data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl,data/work/vietnote/pro/tokens/ve02/dev_v2_vi.jsonl,data/work/vietnote/pro/whisper/dev_v2_vi_words.jsonl \
      --ft-manifest data/work/vietnote/corpus/mixtures/conventional_real_cs_local/train.jsonl --out data/work/vietnote/pro/hybrid_v2/vi_guard_ve02
  # ghép một cấu hình: --cfg-json '{"tau_vvi": -0.05}' (chồng lên mục default của yaml)
  python scripts/experiments/hybrid_v2.py fuse --set ... --out ...

Mỗi lượt chấm có: hệ khung (chỉ VietNote), align_splice (method 1A cũ, cùng đầu vào) và các cấu hình conf_splice.
--trigger suspects (mặc định từ 01/12, đúng bản triển khai): cả align_splice lẫn conf_splice chỉ ghép câu mà
gipbench.infer.hybrid.whisper_trigger bật; --trigger all: ghép mọi câu có Whisper (cách các lượt quét trước 01/12 chạy).
Chấm bằng gipbench.bench.slices (catalog train-v1, profile gipbench_strict_v1, cụm speaker_cluster).
"""
import argparse
import itertools
import json
from pathlib import Path

import yaml

from gipbench.bench.slices import MAIN_METRICS, build_lexicon, fmt as f2, fmt_ci as fd, paired_delta, score_system, summarize
from gipbench.core import release as R
from gipbench.core.manifest import read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import Catalog
from gipbench.infer.hybrid import DEFAULT_CFG_YAML as CFG_YAML, fuse_align_splice, fuse_conf_splice, load_hybrid_cfg, whisper_trigger


def load_cfg():
    y = yaml.safe_load(CFG_YAML.read_text(encoding="utf-8"))
    return y, load_hybrid_cfg(CFG_YAML)


def parse_set(spec: str):
    name, rest = spec.split("=", 1)
    parts = rest.split(",")
    return {"name": name, "manifest": parts[0], "vn": parts[1], "wh": parts[2], "bw": parts[3] if len(parts) > 3 else None}


def load_map(path):
    return {r["id"]: r for r in read_jsonl(str(path))} if path else {}


def grid_configs(y, base, which):
    if which == "default":
        return [("default", dict(base))]
    g = (y.get(which) or {}).get("grid") or {}
    keys = sorted(g)
    out = []
    for vals in itertools.product(*[g[k] for k in keys]):
        cfg = dict(base, **dict(zip(keys, vals)))
        out.append(("conf[" + ",".join(f"{k}={v}" for k, v in zip(keys, vals)) + "]", cfg))
    return out


def suspect(v: dict, tau: float = -1.0) -> bool:
    """Câu nghi có từ Anh hoặc VietNote không chắc: chỉ những câu này cần gọi Whisper khi triển khai."""
    toks = (v.get("hyp") or "").split()
    lps = v.get("ys_log_probs") or []
    return any(en_like(t) for t in toks) or (bool(lps) and min(lps) < tau)


def _eval_set(s, args, configs, cat, prof, lex, out_dir: Path):
    rows = read_jsonl(s["manifest"])
    vn, wh, bw = load_map(s["vn"]), load_map(s["wh"]), load_map(s["bw"])
    missing_vn = [r["id"] for r in rows if r["id"] not in vn]
    if missing_vn:
        raise SystemExit(f"{s['name']}: thiếu {len(missing_vn)} id trong {s['vn']}")
    missing_wh = sum(r["id"] not in wh for r in rows)
    trig = {r["id"]: whisper_trigger(vn[r["id"]]["hyp"]) for r in rows}
    use = {i: args.trigger == "all" or t for i, t in trig.items()}
    systems = {"backbone": {r["id"]: vn[r["id"]]["hyp"] for r in rows}}
    logs = {}
    systems["align_splice"] = {
        r["id"]: (fuse_align_splice(vn[r["id"]]["hyp"], (wh.get(r["id"]) or {}).get("hyp") or "")[0]
                  if use[r["id"]] else vn[r["id"]]["hyp"])
        for r in rows
    }
    for name, cfg in configs:
        hyps, lg = {}, {"triggered": 0, "spliced_utts": 0, "splices": 0, "vetoes": {}, "fallback": 0}
        for r in rows:
            w = wh.get(r["id"])
            if not w or not use[r["id"]]:
                hyps[r["id"]] = vn[r["id"]]["hyp"]
                continue
            b = (bw.get(r["id"]) or {}).get("bandwidth_khz")
            t, l = fuse_conf_splice(vn[r["id"]], w, cfg, b)
            hyps[r["id"]] = t
            lg["triggered"] += int(l["triggered"])
            lg["spliced_utts"] += int(l["splices"] > 0)
            lg["splices"] += l["splices"]
            lg["fallback"] += int(l.get("mode") == "text_only_fallback")
            for k, v in l["vetoes"].items():
                lg["vetoes"][k] = lg["vetoes"].get(k, 0) + v
        systems[name] = hyps
        logs[name] = lg
        if args.write_hyps:
            p = out_dir / s["name"] / f"{name.replace('[', '_').replace(']', '').replace(',', '_')}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text("".join(json.dumps({"id": r["id"], "hyp": hyps[r["id"]]}, ensure_ascii=False) + "\n"
                                 for r in rows), encoding="utf-8")
    recs = {n: score_system(rows, h, cat, prof, lex, "text_tagged", "speaker_cluster") for n, h in systems.items()}
    entry = {"manifest": s["manifest"], "vn": s["vn"], "wh": s["wh"], "missing_whisper": missing_wh,
             "suspect_rate": sum(suspect(vn[r["id"]]) for r in rows) / len(rows),
             "trigger_rate": sum(trig.values()) / len(rows), "systems": {}}
    for n in systems:
        entry["systems"][n] = {"overall": summarize(recs[n], MAIN_METRICS), "log": logs.get(n)}
        if n != "backbone":
            entry["systems"][n]["delta_vs_backbone"] = paired_delta(
                recs["backbone"], recs[n], ["wer", "cs_wer_sd", "term_recall", "term_recall_unseen",
                                            "en_hallucination_per100"], "unit_x", args.iters, args.seed)
    return entry


def run(args, configs):
    cat = Catalog.load(str(R.resolve("catalog/train-v1").catalog))
    prof = get_profile("gipbench_strict_v1")
    lex = build_lexicon(args.ft_manifest, cat, prof) if args.ft_manifest else None
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"cfg_yaml": str(CFG_YAML.relative_to(REPO)), "sets": {}, "lexicon_terms": None if lex is None else len(lex),
              "trigger": args.trigger}
    for spec in args.set:
        s = parse_set(spec)
        report["sets"][s["name"]] = _eval_set(s, args, configs, cat, prof, lex, out_dir)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(render(report), encoding="utf-8")
    print(f"ghi {out_dir / 'report.md'}")


def render(rep):
    lines = ["# Hybrid v2 — kết quả quét", "", f"Cấu hình: `{rep['cfg_yaml']}`. Lexicon FT: {rep['lexicon_terms']} cụm. "
             f"Luật ghép: `--trigger {rep.get('trigger', 'all')}`.", ""]
    for sname, e in rep["sets"].items():
        lines += [f"## {sname}", "", f"Manifest `{e['manifest']}`; thiếu Whisper {e['missing_whisper']} câu; "
                  + (f"câu nghi theo whisper_trigger {100 * e['trigger_rate']:.1f}%; " if "trigger_rate" in e else "")
                  + f"en_like hoặc logprob < −1: {100 * e['suspect_rate']:.1f}%.", "",
                  "| Hệ | WER | CS-WER S+D | Term recall | Chưa gặp | Token Latin phát sinh /100 | ΔWER | ΔS+D | ΔRecall chưa gặp | "
                  "Kích hoạt / ghép | Chặn |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- | --- |"]
        for n, x in e["systems"].items():
            o, d, lg = x["overall"], x.get("delta_vs_backbone") or {}, x.get("log") or {}
            trig = f"{lg.get('triggered', '—')} / {lg.get('spliced_utts', '—')}" if lg else "—"
            veto = ", ".join(f"{k} {v}" for k, v in sorted((lg.get("vetoes") or {}).items())) if lg else ""
            lines.append(f"| {n} | {f2(o['wer'])} | {f2(o['cs_wer_sd'])} | {f2(o['term_recall'])} | "
                         f"{f2(o['term_recall_unseen'])} | {f2(o['en_hallucination_per100'])} | {fd(d.get('wer'))} | "
                         f"{fd(d.get('cs_wer_sd'))} | {fd(d.get('term_recall_unseen'))} | {trig} | {veto} |")
        lines.append("")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["sweep", "fuse"])
    ap.add_argument("--set", action="append", required=True)
    ap.add_argument("--grid", default="default", help="default | vi_guard | en_side_sensitivity")
    ap.add_argument("--cfg-json", help="ghi đè cấu hình (với fuse)")
    ap.add_argument("--ft-manifest", action="append", default=[])
    ap.add_argument("--write-hyps", action="store_true")
    ap.add_argument("--iters", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--trigger", choices=["suspects", "all"], default="suspects",
                    help="suspects: chỉ ghép câu nghi (bản triển khai); all: ghép mọi câu có Whisper (cách quét trước 01/12)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    y, base = load_cfg()
    if args.cmd == "fuse":
        cfg = dict(base, **(json.loads(args.cfg_json) if args.cfg_json else {}))
        args.write_hyps = True
        run(args, [("conf_custom", cfg)])
    else:
        run(args, grid_configs(y, base, args.grid))


if __name__ == "__main__":
    main()
