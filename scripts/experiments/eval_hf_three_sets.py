#!/usr/bin/env python3
"""Research-grade evaluation on the 3 HF model-card datasets (fleurs_vi, vietmed, gigaspeech2_vi).

Computes:
  - Standard GipBench metrics (WER/SyER, CER, vi_only_wer, en_hallucination_per100) with cluster CI95
  - Reference `en_like` word accuracy & error rate (with cluster CI95 and paired bootstrap)
  - Per-accent WER and `en_like` accuracy breakdown on `vietmed`
  - Reference comparisons against `gip15_mbs4_open` and `viegem_greedy` from `external_v1_1`
  - Top qualitative wins and regressions per dataset
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from gipbench.bench.evaluate import score_rows, scorer_code_sha256, summarize
from gipbench.core.align import align
from gipbench.core.evalstats import paired_bootstrap
from gipbench.core.fileio import sha256_file
from gipbench.core.manifest import manifest_sha256, read_jsonl
from gipbench.core.normprofiles import get_profile
from gipbench.core.paths import REPO
from gipbench.core.scoring import en_like
from gipbench.core.textnorm import Catalog, normalize_hyp, normalize_ref

DATASETS = {
    "fleurs_vi": "sentence_id",
    "vietmed": "speaker",
    "gigaspeech2_vi": "speaker",
}


def load_hyp_map(path: Path) -> Dict[str, str]:
    return {r["id"]: (r.get("hyp") or "") for r in read_jsonl(str(path))}


def compute_en_like_utt_stats(
    rows: List[Dict], hyps: Dict[str, str], prof, boot_unit_key: str
) -> List[Dict]:
    cat = Catalog()
    mode = prof.catalog_mode
    out: List[Dict] = []
    for r in rows:
        ref_raw = r.get("text_tagged") or r.get("text") or ""
        ref = prof.pre(ref_raw)
        hyp = prof.pre(hyps.get(r["id"], ""))
        rt = [t.tok for t in normalize_ref(ref, cat, mode)[0]]
        ht = normalize_hyp(hyp, cat, mode)
        ops = align(rt, ht)

        is_en = [en_like(tok) for tok in rt]
        next_ref = [None] * len(ops)
        nxt = None
        for k in range(len(ops) - 1, -1, -1):
            next_ref[k] = nxt
            if ops[k][1] is not None:
                nxt = ops[k][1]

        en_n = sum(1 for flag in is_en if flag)
        en_correct = 0
        en_sd_err = 0
        en_ins = 0
        last_ref = None
        for k, (t, ri, _) in enumerate(ops):
            if t == "C":
                if is_en[ri]:
                    en_correct += 1
                last_ref = ri
            elif t in ("S", "D"):
                if is_en[ri]:
                    en_sd_err += 1
                last_ref = ri
            else:
                left_en = last_ref is not None and is_en[last_ref]
                right_en = next_ref[k] is not None and is_en[next_ref[k]]
                if left_en or right_en:
                    en_ins += 1

        unit = str(r.get(boot_unit_key) or r["id"])
        out.append(
            {
                "id": r["id"],
                "unit": unit,
                "accent": str(r.get("accent") or "unk"),
                "en_like_n": en_n,
                "en_like_correct": en_correct,
                "en_like_sd_err": en_sd_err,
                "en_like_tot_err": en_sd_err + en_ins,
            }
        )
    return out


def _en_like_ratio(sums: Dict[str, float], metric: str) -> Optional[float]:
    den = sums.get("en_like_n", 0)
    if not den:
        return None
    if metric == "en_like_acc":
        return 100.0 * sums.get("en_like_correct", 0) / den
    if metric == "en_like_wer":
        return 100.0 * sums.get("en_like_tot_err", 0) / den
    if metric == "en_like_sd_err_rate":
        return 100.0 * sums.get("en_like_sd_err", 0) / den
    raise ValueError(metric)


def _pct(vals: List[float]) -> Optional[List[float]]:
    if not vals:
        return None
    s = sorted(vals)
    return [s[int(0.025 * len(s))], s[int(0.975 * len(s)) - 1]]


def summarize_en_like(recs: Sequence[Dict], iters: int = 1000, seed: int = 0) -> Dict:
    keys = ("en_like_n", "en_like_correct", "en_like_sd_err", "en_like_tot_err")
    tot = {k: sum(r[k] for r in recs) for k in keys}
    out: Dict = {
        "en_like_n": int(tot["en_like_n"]),
        "en_like_utts": sum(1 for r in recs if r["en_like_n"] > 0),
        "en_like_acc": _en_like_ratio(tot, "en_like_acc"),
        "en_like_wer": _en_like_ratio(tot, "en_like_wer"),
        "en_like_sd_err_rate": _en_like_ratio(tot, "en_like_sd_err_rate"),
    }
    by_u = defaultdict(list)
    for r in recs:
        by_u[r["unit"]].append(r)
    us = {u: {k: sum(x[k] for x in rs) for k in keys} for u, rs in by_u.items()}
    units = sorted(us)
    if len(units) >= 2 and tot["en_like_n"] > 0:
        rnd = random.Random(seed)
        acc_samples, wer_samples = [], []
        for _ in range(iters):
            s = Counter()
            for _u in units:
                for k, v in us[rnd.choice(units)].items():
                    s[k] += v
            a = _en_like_ratio(s, "en_like_acc")
            w = _en_like_ratio(s, "en_like_wer")
            if a is not None:
                acc_samples.append(a)
            if w is not None:
                wer_samples.append(w)
        out["en_like_acc_ci95"] = _pct(acc_samples)
        out["en_like_wer_ci95"] = _pct(wer_samples)
    else:
        out["en_like_acc_ci95"] = None
        out["en_like_wer_ci95"] = None
    return out


def paired_en_like(recs_a: Sequence[Dict], recs_b: Sequence[Dict], metric: str, iters: int = 1000, seed: int = 0) -> Dict:
    keys = ("en_like_n", "en_like_correct", "en_like_sd_err", "en_like_tot_err")
    a_map = {r["id"]: r for r in recs_a}
    b_map = {r["id"]: r for r in recs_b}
    ids = sorted(set(a_map) & set(b_map))
    ua = defaultdict(Counter)
    ub = defaultdict(Counter)
    tot_a, tot_b = Counter(), Counter()
    for i in ids:
        ra, rb = a_map[i], b_map[i]
        u = ra["unit"]
        for k in keys:
            ua[u][k] += ra[k]
            ub[u][k] += rb[k]
            tot_a[k] += ra[k]
            tot_b[k] += rb[k]
    pa = _en_like_ratio(tot_a, metric)
    pb = _en_like_ratio(tot_b, metric)
    out = {
        "metric": metric,
        "n_common": len(ids),
        "a": pa,
        "b": pb,
        "delta": None if pa is None or pb is None else pb - pa,
        "ci95": None,
    }
    units = sorted(ua)
    if len(units) >= 2 and out["delta"] is not None:
        rnd = random.Random(seed)
        ds = []
        for _ in range(iters):
            sa, sb = Counter(), Counter()
            for _u in units:
                pick = rnd.choice(units)
                for k in keys:
                    sa[k] += ua[pick][k]
                    sb[k] += ub[pick][k]
            va, vb = _en_like_ratio(sa, metric), _en_like_ratio(sb, metric)
            if va is not None and vb is not None:
                ds.append(vb - va)
        out["ci95"] = _pct(ds)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=REPO / "data/work/vietnote/benchmarks/hf_compare")
    ap.add_argument("--out", type=Path, default=REPO / "data/work/vietnote/benchmarks/hf_compare/hf_compare_report.json")
    args = ap.parse_args()

    cat = Catalog()
    prof = get_profile("gipbench_strict_v1")

    ext_gip_path = REPO / "results/general_asr/external_v1_1/gip15_mbs4_open/hyps.jsonl"
    ext_vg_path = REPO / "results/general_asr/external_v1_1/viegem_greedy/hyps.jsonl"
    ext_gip = load_hyp_map(ext_gip_path) if ext_gip_path.is_file() else {}
    ext_vg = load_hyp_map(ext_vg_path) if ext_vg_path.is_file() else {}

    report: Dict = {
        "scorer_code_sha256": scorer_code_sha256(),
        "profile": "gipbench_strict_v1",
        "iters": 1000,
        "seed": 0,
        "datasets": {},
    }

    for ds, boot_unit in DATASETS.items():
        m_path = args.root / "manifests" / f"{ds}.jsonl"
        rows = read_jsonl(str(m_path))
        ds_dir = args.root / ds

        sys_paths = {
            "vietnote_pretrained": ds_dir / "vietnote_pretrained/hyps.jsonl",
            "ve02_ep1_avg_wise065": ds_dir / "ve02_ep1_avg_wise065/hyps.jsonl",
            "whisper_large_v3": ds_dir / "whisper_large_v3/hyps.jsonl",
            "hybrid_align_splice": ds_dir / "fused/hybrid_align_splice.jsonl",
        }
        hyps_maps: Dict[str, Dict[str, str]] = {}
        hyps_sha: Dict[str, str] = {}
        for sname, sp in sys_paths.items():
            if not sp.is_file():
                raise FileNotFoundError(f"Missing hyps for {ds}/{sname}: {sp}")
            hmap = load_hyp_map(sp)
            missing = [r["id"] for r in rows if r["id"] not in hmap]
            if missing:
                raise RuntimeError(f"{ds}/{sname} missing {len(missing)} IDs (first={missing[0]})")
            hyps_maps[sname] = hmap
            hyps_sha[sname] = sha256_file(sp)

        if ext_gip and all(r["id"] in ext_gip for r in rows):
            hyps_maps["gip15_mbs4_open"] = {r["id"]: ext_gip[r["id"]] for r in rows}
        if ext_vg and all(r["id"] in ext_vg for r in rows):
            hyps_maps["viegem_greedy"] = {r["id"]: ext_vg[r["id"]] for r in rows}

        std_recs: Dict[str, List[Dict]] = {}
        en_recs: Dict[str, List[Dict]] = {}
        summaries: Dict[str, Dict] = {}

        for sname, hmap in hyps_maps.items():
            srecs = score_rows(rows, hmap, cat, prof, "text_tagged", boot_unit, ["accent"])
            erecs = compute_en_like_utt_stats(rows, hmap, prof, boot_unit)
            std_recs[sname] = srecs
            en_recs[sname] = erecs

            ov = summarize(srecs, iters=1000, seed=0, with_ci=True)
            ov.update(summarize_en_like(erecs, iters=1000, seed=0))
            summaries[sname] = {"overall": ov}

            if ds == "vietmed":
                by_acc_std = defaultdict(list)
                by_acc_en = defaultdict(list)
                for sr, er in zip(srecs, erecs):
                    by_acc_std[sr["accent"]].append(sr)
                    by_acc_en[er["accent"]].append(er)
                acc_map = {}
                for acc in sorted(by_acc_std):
                    asum = summarize(by_acc_std[acc], iters=1000, seed=0, with_ci=True)
                    asum.update(summarize_en_like(by_acc_en[acc], iters=1000, seed=0))
                    acc_map[acc] = asum
                summaries[sname]["by_accent"] = acc_map

        pairs = [
            ("ve02_vs_pretrained", "vietnote_pretrained", "ve02_ep1_avg_wise065"),
            ("hybrid_vs_pretrained", "vietnote_pretrained", "hybrid_align_splice"),
            ("hybrid_vs_ve02", "ve02_ep1_avg_wise065", "hybrid_align_splice"),
            ("hybrid_vs_whisper", "whisper_large_v3", "hybrid_align_splice"),
            ("whisper_vs_pretrained", "vietnote_pretrained", "whisper_large_v3"),
        ]
        paired_out: Dict[str, Dict] = {}
        for pname, sa, sb in pairs:
            p_res = {}
            for m in ("wer", "cer", "vi_only_wer", "en_hallucination_per100"):
                p_res[m] = paired_bootstrap(std_recs[sa], std_recs[sb], m, "unit", iters=1000, seed=0)
            for m in ("en_like_acc", "en_like_wer"):
                p_res[m] = paired_en_like(en_recs[sa], en_recs[sb], m, iters=1000, seed=0)
            paired_out[pname] = p_res

        # Qualitative wins/regressions of hybrid_align_splice vs vietnote_pretrained
        pre_s = {x["id"]: x for x in std_recs["vietnote_pretrained"]}
        pre_e = {x["id"]: x for x in en_recs["vietnote_pretrained"]}
        hyb_s = {x["id"]: x for x in std_recs["hybrid_align_splice"]}
        hyb_e = {x["id"]: x for x in en_recs["hybrid_align_splice"]}
        row_by_id = {r["id"]: r for r in rows}

        diffs = []
        for rid in row_by_id:
            d_en = hyb_e[rid]["en_like_tot_err"] - pre_e[rid]["en_like_tot_err"]
            d_err = hyb_s[rid]["err"] - pre_s[rid]["err"]
            if d_en != 0 or d_err != 0:
                diffs.append(
                    {
                        "id": rid,
                        "delta_en_like_err": d_en,
                        "delta_err": d_err,
                        "ref": row_by_id[rid].get("text_tagged") or row_by_id[rid].get("text") or "",
                        "hyp_pretrained": hyps_maps["vietnote_pretrained"][rid],
                        "hyp_ve02": hyps_maps["ve02_ep1_avg_wise065"][rid],
                        "hyp_whisper": hyps_maps["whisper_large_v3"][rid],
                        "hyp_hybrid": hyps_maps["hybrid_align_splice"][rid],
                    }
                )
        wins = sorted(
            [d for d in diffs if d["delta_en_like_err"] < 0 or (d["delta_en_like_err"] == 0 and d["delta_err"] < 0)],
            key=lambda x: (x["delta_en_like_err"], x["delta_err"]),
        )[:15]
        regs = sorted(
            [d for d in diffs if d["delta_en_like_err"] > 0 or d["delta_err"] > 0],
            key=lambda x: (-x["delta_en_like_err"], -x["delta_err"]),
        )[:15]

        ops_path = ds_dir / "fused/fusion_ops_stats.json"
        ops_stats = json.loads(ops_path.read_text(encoding="utf-8")) if ops_path.is_file() else {}

        report["datasets"][ds] = {
            "n_utts": len(rows),
            "boot_unit": boot_unit,
            "manifest_sha256": manifest_sha256(rows),
            "hyps_sha256": hyps_sha,
            "ops_stats": ops_stats,
            "systems": summaries,
            "paired": paired_out,
            "qualitative": {"changed_utts": len(diffs), "top_wins": wins, "top_regressions": regs},
        }

        print(f"\n=== {ds} (n={len(rows)}, boot={boot_unit}) ===", flush=True)
        for sname, sdata in summaries.items():
            ov = sdata["overall"]
            print(
                f"  {sname:22s} | WER={ov['wer']:.2f}% | CER={ov['cer']:.2f}% | "
                f"VI_WER={ov['vi_only_wer']:.2f}% | Hall={ov['en_hallucination_per100']:.2f} | "
                f"EN_acc={ov['en_like_acc']:.2f}% ({ov['en_like_n']} tok)",
                flush=True,
            )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\n[HF_COMPARE_EVAL_DONE] -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
