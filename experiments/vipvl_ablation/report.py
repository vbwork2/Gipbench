"""Automated reporting, speaker-clustered significance, MLWS trajectory, & sub-dialect error audit."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vipvl_ablation.stats import compare_pair_clustered

METRIC_KEYS = [
    ("Overall_WER", "Overall_WER", 2),
    ("VI_Macro", "VI_Accent_Macro_WER", 2),
    ("VI_North", "VI_Accent_North_WER", 2),
    ("VI_Central", "VI_Accent_Central_WER", 2),
    ("VI_South", "VI_Accent_South_WER", 2),
    ("VI_MONO", "VI_MONO_WER", 2),
    ("CS_EN_WER", "CS_EN_WER", 2),
    ("English_Term_Recall", "English_Term_Recall", 2),
    ("VI_Phonetic_Failure_Rate", "VI_Phonetic_Failure_Rate", 2),
    ("Deletion_Rate", "Deletion_Rate", 2),
    ("Mean_Blank_Logit_Drift", "Mean_Blank_Logit_Drift", 4),
]

CSV_COLUMNS = [
    "Model",
    "Run_ID",
    "Mode",
    "Seeds",
    "Overall_WER",
    "VI_Macro",
    "VI_North",
    "VI_Central",
    "VI_South",
    "VI_MONO",
    "CS_EN_WER",
    "English_Term_Recall",
    "VI_Phonetic_Failure_Rate",
    "Deletion_Rate",
    "Mean_Blank_Logit_Drift",
    "Param_Delta",
    "Offline_RTF",
    "Streaming_RTF_chunk16",
    "dOverall_vs_E0",
    "p_Overall_vs_E0",
    "dVI_Macro_vs_E0",
    "p_VI_Macro_vs_E0",
    "dCS_EN_vs_E0",
    "p_CS_EN_vs_E0",
    "Decision_Verdict",
]


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _mean_std_str(vals: Sequence[float], dec: int = 2, signed: bool = False) -> str:
    arr = np.asarray(vals, dtype=np.float64)
    m = float(arr.mean())
    fmt = f"{{:{'+' if signed else ''}.{dec}f}}"
    if len(arr) <= 1:
        return fmt.format(m)
    s = float(arr.std(ddof=1))
    return f"{fmt.format(m)} ± {s:.{dec}f}"


def evaluate_guardrail(
    cand_vi_mono_mean: float,
    base_vi_mono_mean: Optional[float],
    causal: bool,
    has_streaming: bool,
    streaming_vi_mono_mean: Optional[float] = None,
    base_streaming_vi_mono_mean: Optional[float] = None,
    max_vi_mono_regression: float = 0.30,
    streaming_parity_ok: bool = True,
) -> Tuple[str, List[str]]:
    """Return ('PASS' or 'FAILED GUARDRAIL', reasons)."""
    reasons: List[str] = []
    if base_vi_mono_mean is not None:
        delta_vi = cand_vi_mono_mean - base_vi_mono_mean
        if delta_vi > max_vi_mono_regression:
            reasons.append(f"VI_MONO degraded by +{delta_vi:.3f}% (> +{max_vi_mono_regression:.2f}%)")
    if causal:
        if not has_streaming:
            reasons.append("Missing chunk_size=16 streaming evaluation on causal backbone")
        elif not streaming_parity_ok:
            reasons.append("chunk_size=16 streaming causality parity failed")
        elif (
            streaming_vi_mono_mean is not None
            and base_streaming_vi_mono_mean is not None
            and (streaming_vi_mono_mean - base_streaming_vi_mono_mean) > max_vi_mono_regression
        ):
            s_delta = streaming_vi_mono_mean - base_streaming_vi_mono_mean
            reasons.append(f"Streaming VI_MONO degraded by +{s_delta:.3f}% (> +{max_vi_mono_regression:.2f}%)")
    return ("FAILED GUARDRAIL" if reasons else "PASS"), reasons


def _pool_utts_across_seeds(seed_utt_lists: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Average per-utterance error counts across seeds so 10k speaker bootstrap covers all seeds cleanly."""
    if len(seed_utt_lists) == 1:
        return seed_utt_lists[0]
    by_uid: Dict[str, List[Dict[str, Any]]] = {}
    order: List[str] = []
    for lst in seed_utt_lists:
        for u in lst:
            uid = u["utt_id"]
            if uid not in by_uid:
                order.append(uid)
                by_uid[uid] = []
            by_uid[uid].append(u)
    pooled: List[Dict[str, Any]] = []
    for uid in order:
        items = by_uid[uid]
        ref = items[0]
        pooled.append(
            {
                **ref,
                "S": float(np.mean([x["S"] for x in items])),
                "D": float(np.mean([x["D"] for x in items])),
                "I": float(np.mean([x["I"] for x in items])),
                "N": float(np.mean([x["N"] for x in items])),
                "cs_S": float(np.mean([x["cs_S"] for x in items])),
                "cs_D": float(np.mean([x["cs_D"] for x in items])),
                "cs_I": float(np.mean([x["cs_I"] for x in items])),
                "cs_N": float(np.mean([x["cs_N"] for x in items])),
            }
        )
    return pooled


def compute_cluster_wer_breakdown(
    utt_stats: Sequence[Dict[str, Any]],
    cluster_assignments: Dict[str, Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    """Compute WER per ViP-VL sub-dialect cluster on held-out test utterances."""
    agg: Dict[str, List[float]] = {}
    for u in utt_stats:
        uid = u["utt_id"]
        info = cluster_assignments.get(uid)
        if not info:
            continue
        cname = str(info["cluster_name"])
        if cname not in agg:
            agg[cname] = [0.0, 0.0, 0.0]  # err, ref, n_utts
        agg[cname][0] += float(u["S"]) + float(u["D"]) + float(u["I"])
        agg[cname][1] += float(u["N"])
        agg[cname][2] += 1.0
    out: Dict[str, Dict[str, Any]] = {}
    for cname in sorted(agg.keys()):
        err, ref, n_u = agg[cname]
        out[cname] = {
            "wer": round(100.0 * err / max(1.0, ref), 2),
            "ref_words": int(round(ref)),
            "num_utts": int(round(n_u)),
        }
    return out


def _fmt_boot(b: Optional[Dict[str, Any]]) -> Tuple[str, str]:
    if not b:
        return "—", "—"
    d_str = f"{b['delta_mean']:+.2f} [{b['ci_low']:+.2f}, {b['ci_high']:+.2f}]"
    p = float(b["p_value"])
    p_str = "<0.0001" if p < 1e-4 else f"{p:.4f}"
    return d_str, p_str


def build_ablation_report(
    output_root: Path = REPO_ROOT / "outputs/vipvl_ablation",
    cluster_assignments_path: Optional[Path] = None,
    n_boot: int = 10000,
    boot_seed: int = 2026,
    max_vi_mono_regression: float = 0.30,
) -> Dict[str, Any]:
    runs_dir = output_root / "runs"
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"No runs directory found at {runs_dir}")

    c_assign_path = cluster_assignments_path or (
        output_root / "clusters/cluster_assignments_test.json"
    )
    cluster_assignments = (
        json.loads(c_assign_path.read_text(encoding="utf-8")) if c_assign_path.is_file() else {}
    )

    preferred_order = [
        "E0_baseline",
        "E1_mlws",
        "E2_dialect_sample",
        "E3_rf_mask",
        "E3b_naive_400ms",
        "E4_full_bundle",
        "E4_minus_m1",
        "E4_minus_m2",
        "E4_minus_m3",
    ]

    csv_rows: List[Dict[str, Any]] = []
    boot_records: List[Dict[str, Any]] = []
    mlws_trajectories: List[Dict[str, Any]] = []
    cluster_audit_tables: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {}

    for model_dir in sorted(runs_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        model_tag = model_dir.name
        run_dirs = [d for d in model_dir.iterdir() if d.is_dir()]
        run_dirs.sort(
            key=lambda d: (
                preferred_order.index(d.name) if d.name in preferred_order else 999,
                d.name,
            )
        )

        # Load per-run, per-seed eval payloads.
        run_data: Dict[str, Dict[str, Any]] = {}
        for rdir in run_dirs:
            run_id = rdir.name
            seed_dirs = sorted([s for s in rdir.iterdir() if s.is_dir() and s.name.startswith("seed_")])
            evals: List[Dict[str, Any]] = []
            off_utts_seeds: List[List[Dict[str, Any]]] = []
            str_utts_seeds: List[List[Dict[str, Any]]] = []
            logs: List[List[Dict[str, Any]]] = []
            seeds: List[str] = []
            for sdir in seed_dirs:
                ep = sdir / "eval_metrics.json"
                if not ep.is_file():
                    continue
                payload = json.loads(ep.read_text(encoding="utf-8"))
                evals.append(payload)
                seeds.append(sdir.name.replace("seed_", ""))
                off_p = sdir / "test_utts_offline.jsonl"
                if off_p.is_file():
                    off_utts_seeds.append(_load_jsonl(off_p))
                str_p = sdir / "test_utts_streaming.jsonl"
                if str_p.is_file():
                    str_utts_seeds.append(_load_jsonl(str_p))
                log_p = sdir / "train_log.json"
                if log_p.is_file():
                    logs.append(json.loads(log_p.read_text(encoding="utf-8")))
            if evals:
                run_data[run_id] = {
                    "seeds": seeds,
                    "evals": evals,
                    "off_utts_seeds": off_utts_seeds,
                    "str_utts_seeds": str_utts_seeds,
                    "logs": logs,
                }

        if not run_data:
            continue

        e0 = run_data.get("E0_baseline")
        e0_off_vi = (
            float(np.mean([e["offline"]["VI_MONO_WER"] for e in e0["evals"]])) if e0 else None
        )
        e0_str_evals = [e["streaming_chunk16"] for e in e0["evals"] if e.get("streaming_chunk16")] if e0 else []
        e0_str_vi = (
            float(np.mean([s["VI_MONO_WER"] for s in e0_str_evals])) if e0_str_evals else None
        )
        e0_off_pooled = _pool_utts_across_seeds(e0["off_utts_seeds"]) if (e0 and e0["off_utts_seeds"]) else None
        e0_str_pooled = _pool_utts_across_seeds(e0["str_utts_seeds"]) if (e0 and e0["str_utts_seeds"]) else None

        cluster_audit_tables[model_tag] = {}

        for run_id, rdata in run_data.items():
            evals = rdata["evals"]
            seeds_str = ",".join(rdata["seeds"])
            causal = any(e.get("streaming_chunk16") is not None for e in evals)
            has_streaming = all(e.get("streaming_chunk16") is not None for e in evals) if causal else False

            off_metrics_list = [e["offline"] for e in evals]
            str_metrics_list = [e["streaming_chunk16"] for e in evals if e.get("streaming_chunk16") is not None]

            cand_off_vi = float(np.mean([m["VI_MONO_WER"] for m in off_metrics_list]))
            cand_str_vi = float(np.mean([m["VI_MONO_WER"] for m in str_metrics_list])) if str_metrics_list else None
            verdict, reasons = evaluate_guardrail(
                cand_vi_mono_mean=cand_off_vi,
                base_vi_mono_mean=(None if run_id == "E0_baseline" else e0_off_vi),
                causal=(model_tag == "vietnote78"),
                has_streaming=has_streaming,
                streaming_vi_mono_mean=cand_str_vi,
                base_streaming_vi_mono_mean=(None if run_id == "E0_baseline" else e0_str_vi),
                max_vi_mono_regression=max_vi_mono_regression,
            )

            param_deltas = [int(e.get("param_delta", 0)) for e in evals]
            param_pcts = [float(e.get("param_delta_pct", 0.0)) for e in evals]
            p_delta_str = f"+{int(round(np.mean(param_deltas))):,} ({np.mean(param_pcts):+.3f}%)"

            off_rtf_str = _mean_std_str([m["RTF"] for m in off_metrics_list], dec=4)
            str_rtf_str = (
                _mean_std_str([m["RTF"] for m in str_metrics_list], dec=4) if str_metrics_list else "—"
            )

            for mode_name, m_list, cand_seeds, base_pooled in [
                ("offline", off_metrics_list, rdata["off_utts_seeds"], e0_off_pooled),
                ("streaming_chunk16", str_metrics_list, rdata["str_utts_seeds"], e0_str_pooled),
            ]:
                if not m_list:
                    continue
                boot_res = None
                if run_id != "E0_baseline" and base_pooled and cand_seeds:
                    cand_pooled = _pool_utts_across_seeds(cand_seeds)
                    boot_res = compare_pair_clustered(
                        base_pooled, cand_pooled, n_boot=n_boot, seed=boot_seed
                    )
                    boot_records.append(
                        {
                            "model_tag": model_tag,
                            "run_id": run_id,
                            "mode": mode_name,
                            "stats": boot_res,
                        }
                    )

                row: Dict[str, Any] = {
                    "Model": model_tag,
                    "Run_ID": run_id,
                    "Mode": mode_name,
                    "Seeds": seeds_str,
                }
                for col_name, src_key, dec in METRIC_KEYS:
                    row[col_name] = _mean_std_str(
                        [float(m[src_key]) for m in m_list],
                        dec=dec,
                        signed=(col_name == "Mean_Blank_Logit_Drift"),
                    )
                row["Param_Delta"] = p_delta_str
                row["Offline_RTF"] = off_rtf_str
                row["Streaming_RTF_chunk16"] = str_rtf_str

                d_ov, p_ov = _fmt_boot(boot_res["overall"] if boot_res else None)
                d_vi, p_vi = _fmt_boot(boot_res["vi_macro"] if boot_res else None)
                d_cs, p_cs = _fmt_boot(boot_res["cs_en"] if boot_res else None)
                row["dOverall_vs_E0"] = d_ov
                row["p_Overall_vs_E0"] = p_ov
                row["dVI_Macro_vs_E0"] = d_vi
                row["p_VI_Macro_vs_E0"] = p_vi
                row["dCS_EN_vs_E0"] = d_cs
                row["p_CS_EN_vs_E0"] = p_cs
                row["Decision_Verdict"] = verdict if not reasons else f"{verdict} ({'; '.join(reasons)})"
                csv_rows.append(row)

            # MLWS layer weight trajectories
            if rdata["logs"]:
                for s_idx, hist in enumerate(rdata["logs"]):
                    traj = []
                    for ep_entry in hist:
                        diag = ep_entry.get("mlws_diagnostics")
                        if diag is not None:
                            traj.append(
                                {
                                    "epoch": ep_entry["epoch"],
                                    "mlws_gate": diag.get("mlws_gate"),
                                    "weights": diag.get("mlws_stack_weights", diag.get("weights", [])),
                                    "effective_layers": diag["effective_layers"],
                                }
                            )
                    if traj:
                        mlws_trajectories.append(
                            {
                                "model_tag": model_tag,
                                "run_id": run_id,
                                "seed": rdata["seeds"][s_idx] if s_idx < len(rdata["seeds"]) else "?",
                                "trajectory": traj,
                            }
                        )

            # Sub-dialect cluster breakdown (offline pooled across seeds)
            if cluster_assignments and rdata["off_utts_seeds"]:
                pooled_off = _pool_utts_across_seeds(rdata["off_utts_seeds"])
                cluster_audit_tables[model_tag][run_id] = compute_cluster_wer_breakdown(
                    pooled_off, cluster_assignments
                )

    output_root.mkdir(parents=True, exist_ok=True)
    csv_path = output_root / "ablation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)

    md_lines: List[str] = [
        "# ViP-VL Zero-Overhead Ablation Study Report",
        "",
        "## 1. Main Ablation Table (Mean ± Std Across Seeds)",
        "",
        "| Model | Run_ID | Mode | Seeds | Overall_WER | VI_Macro | VI_N / VI_C / VI_S | VI_MONO | CS_EN_WER | EN_Recall | VI_Phon_Fail | Del_Rate | Drift | Param_Delta | RTF_Off | RTF_Stream16 | Verdict |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ]
    for r in csv_rows:
        ncs = f"{r['VI_North']} / {r['VI_Central']} / {r['VI_South']}"
        md_lines.append(
            f"| {r['Model']} | {r['Run_ID']} | {r['Mode']} | {r['Seeds']} | {r['Overall_WER']} | {r['VI_Macro']} | "
            f"{ncs} | {r['VI_MONO']} | {r['CS_EN_WER']} | {r['English_Term_Recall']} | "
            f"{r['VI_Phonetic_Failure_Rate']} | {r['Deletion_Rate']} | {r['Mean_Blank_Logit_Drift']} | "
            f"{r['Param_Delta']} | {r['Offline_RTF']} | {r['Streaming_RTF_chunk16']} | {r['Decision_Verdict']} |"
        )

    md_lines.extend(
        [
            "",
            f"## 2. Speaker-Clustered Paired Bootstrap vs `E0_baseline` ({n_boot:,} Resamples)",
            "",
            "| Model | Run_ID | Mode | ΔOverall (95% CI) | p_Overall | ΔVI_Macro (95% CI) | p_VI_Macro | ΔCS_EN (95% CI) | p_CS_EN |",
            "|---|---|---|---|---:|---|---:|---|---:|",
        ]
    )
    for b in boot_records:
        st = b["stats"]
        d_ov, p_ov = _fmt_boot(st["overall"])
        d_vi, p_vi = _fmt_boot(st["vi_macro"])
        d_cs, p_cs = _fmt_boot(st["cs_en"])
        md_lines.append(
            f"| {b['model_tag']} | {b['run_id']} | {b['mode']} | {d_ov} | {p_ov} | {d_vi} | {p_vi} | {d_cs} | {p_cs} |"
        )

    md_lines.extend(["", "## 3. Learned `MLWS` Gate & Stack Weight Trajectories ($g = \\tanh(\\beta),\\ w = \\text{softmax}(\\alpha)$)", ""])
    if mlws_trajectories:
        for tr in mlws_trajectories:
            md_lines.append(f"### `{tr['model_tag']} / {tr['run_id']} (seed={tr['seed']})`")
            md_lines.append("")
            has_gate = any(step.get("mlws_gate") is not None for step in tr["trajectory"])
            if has_gate:
                md_lines.append("| Epoch | Gate tanh(β) | Stack-2 (384d) | Stack-3 (512d) | Stack-4 (384d) | Effective Stacks |")
                md_lines.append("|---:|---:|---:|---:|---:|---:|")
                for step in tr["trajectory"]:
                    g_val = step.get("mlws_gate")
                    g_cell = f"{float(g_val):+.4f}" if g_val is not None else "—"
                    ws = step["weights"]
                    w_cells = " | ".join(f"{w:.4f}" for w in ws)
                    md_lines.append(f"| {step['epoch']} | {g_cell} | {w_cells} | {step['effective_layers']:.2f} |")
            else:
                md_lines.append("| Epoch | Stack-2 (384d) | Stack-3 (512d) | Stack-4 (384d) | Final `enc_out` (512d) | Effective Layers |")
                md_lines.append("|---:|---:|---:|---:|---:|---:|")
                for step in tr["trajectory"]:
                    ws = step["weights"]
                    w_cells = " | ".join(f"{w:.4f}" for w in ws)
                    md_lines.append(f"| {step['epoch']} | {w_cells} | {step['effective_layers']:.2f} |")
            md_lines.append("")
    else:
        md_lines.append("_No MLWS runs found._\n")

    md_lines.extend(["## 4. Sub-Regional Error Heatmap (Held-Out WER per ViP-VL Sub-Dialect Cluster)", ""])
    if cluster_audit_tables:
        for mtag, runs_map in cluster_audit_tables.items():
            if not runs_map:
                continue
            all_clusters = sorted({c for cmap in runs_map.values() for c in cmap.keys()})
            if not all_clusters:
                continue
            run_ids_present = list(runs_map.keys())
            md_lines.append(f"### `{mtag}`")
            md_lines.append("")
            delta_col = ["Δ(E4 - E0)"] if ("E0_baseline" in runs_map and "E4_full_bundle" in runs_map) else []
            header = "| Sub-Dialect Cluster | Ref Words | " + " | ".join(run_ids_present + delta_col) + " |"
            sep = "|---|---:|" + "|".join(["---:"] * (len(run_ids_present) + len(delta_col))) + "|"
            md_lines.extend([header, sep])
            for cl in all_clusters:
                ref_w = next((runs_map[rid][cl]["ref_words"] for rid in run_ids_present if cl in runs_map[rid]), 0)
                vals = [
                    f"{runs_map[rid][cl]['wer']:.2f}%" if cl in runs_map[rid] else "—"
                    for rid in run_ids_present
                ]
                if delta_col:
                    if cl in runs_map["E0_baseline"] and cl in runs_map["E4_full_bundle"]:
                        d_cl = runs_map["E4_full_bundle"][cl]["wer"] - runs_map["E0_baseline"][cl]["wer"]
                        vals.append(f"{d_cl:+.2f}%")
                    else:
                        vals.append("—")
                md_lines.append(f"| {cl} | {ref_w} | " + " | ".join(vals) + " |")
            md_lines.append("")
    else:
        md_lines.append("_No ViP-VL cluster assignments found; run `extract_vipvl_embeddings.py` & `build_dialect_clusters.py`._\n")

    md_path = output_root / "ablation_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return {
        "csv_path": str(csv_path),
        "md_path": str(md_path),
        "num_rows": len(csv_rows),
        "rows": csv_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/vipvl_ablation")
    parser.add_argument("--cluster-assignments", type=Path, default=None)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--boot-seed", type=int, default=2026)
    parser.add_argument("--max-vi-mono-regression", type=float, default=0.30)
    args = parser.parse_args()

    res = build_ablation_report(
        output_root=args.output_root,
        cluster_assignments_path=args.cluster_assignments,
        n_boot=args.n_boot,
        boot_seed=args.boot_seed,
        max_vi_mono_regression=args.max_vi_mono_regression,
    )
    print(f"Wrote {res['csv_path']} and {res['md_path']} ({res['num_rows']} rows).")


if __name__ == "__main__":
    main()
