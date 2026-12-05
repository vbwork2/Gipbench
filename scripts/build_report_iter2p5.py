"""Generate results/comparison_report_iter2p5.md from Iter 2 audit, Iter 2.5 CSVs & streaming check."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from probing.data_utils import load_experiment_config


def _read_csv(path: Path) -> List[Dict[str, str]]:
    return list(csv.DictReader(path.open(encoding="utf-8")))


def _find_prefix(rows: List[Dict[str, str]], prefix: str) -> Optional[Dict[str, str]]:
    for r in rows:
        if r["Track_Config"].startswith(prefix):
            return r
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    res_dir = REPO_ROOT / cfg["evaluation"]["results_dir"]
    exp_dir = REPO_ROOT / cfg["training"]["output_dir"]

    audit = json.loads((exp_dir / "iter2_audit_parity.json").read_text(encoding="utf-8"))
    vn_i2 = _read_csv(res_dir / "vietnote78_metrics_iter2.csv")
    gp_i2 = _read_csv(res_dir / "gipformer15_metrics_iter2.csv")
    vn_i25 = _read_csv(res_dir / "vietnote78_metrics_iter2p5.csv")
    gp_i25 = _read_csv(res_dir / "gipformer15_metrics_iter2p5.csv")
    vn_stream = _read_csv(res_dir / "vietnote78_streaming_iter2p5.csv")

    sweep_path = exp_dir / "vietnote78/delta_vi_sweep_summary.json"
    sweep = json.loads(sweep_path.read_text(encoding="utf-8")) if sweep_path.is_file() else {}
    vn_log_path = exp_dir / "vietnote78/train_log_iter2p5.json"
    gp_log_path = exp_dir / "gipformer15/train_log_iter2p5.json"

    def _best_train_norms(log_path: Path) -> Dict[str, Any]:
        if not log_path.is_file():
            return {}
        hist = json.loads(log_path.read_text(encoding="utf-8"))
        gated = [e for e in hist if e.get("stage") == "stage1" and e.get("passed_vi_gate")]
        best = min(gated, key=lambda e: e["selection_score"]) if gated else hist[-1]
        return {
            "epoch": best.get("epoch"),
            "lambda_delta_vi": best.get("lambda_delta_vi"),
            "mean_delta_norm_vi": best.get("train", {}).get("mean_delta_norm_vi", 0.0),
            "mean_delta_norm_cs": best.get("train", {}).get("mean_delta_norm_cs", 0.0),
            "ratio": best.get("train", {}).get("delta_norm_ratio_vi_over_cs", 0.0),
        }

    vn_norms = _best_train_norms(vn_log_path)
    gp_norms = _best_train_norms(gp_log_path)

    lines: List[str] = [
        "# DeepJoinerMLP & Neuron Probing (Iteration 2.5): Matched-Lock Audit, VI_MONO Residual Delta-L2 & Causal Streaming Report",
        "",
        "## 1. Iteration 2 Audit (Regional VI_N/C/S, `vietnote78` Row 2, and Matched-Lock `Random-K`)",
        "",
        "| Model | Track Config (Iter 2) | Overall WER | Sub / Del / Ins | CS_EN WER | LCR_ext | VI_N / VI_C / VI_S | VI_Macro | p_Overall | p_CS | p_CS_vs_RandK |",
        "|---|---|---:|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for tag in ("vietnote78", "gipformer15"):
        for r in audit["tables"][tag]["rows"]:
            sdi = f"{r['Sub_Rate']} / {r['Del_Rate']} / {r['Ins_Rate']}"
            vincs = f"{r['VI_North']} / {r['VI_Central']} / {r['VI_South']}"
            lines.append(
                f"| {tag} | {r['Track_Config']} | {r['Overall_WER']} | {sdi} | {r['CS_EN_WER']} | "
                f"{r['LCR_extended']} | {vincs} | {r['VI_Macro']} | "
                f"{r['p_Overall_vs_Base']} | {r['p_CS_vs_Base']} | {r['p_CS_vs_RandomK']} |"
            )

    lines.extend(["", "### Regional VI Drift Diagnosis (Iteration 2: Track B Row 5 minus Track A Row 1)", ""])
    for tag in ("vietnote78", "gipformer15"):
        rd = audit["tables"][tag]["regional_delta_B_minus_A"]
        lines.append(
            f"- **`{tag}`:** `VI_North={rd['VI_North_delta']:+.2f}%`, `VI_Central={rd['VI_Central_delta']:+.2f}%`, "
            f"`VI_South={rd['VI_South_delta']:+.2f}%` -> `VI_Macro={rd['VI_Macro_delta']:+.2f}%`."
        )

    lines.extend(["", "### Matched-Lock `Random-K` Parity Audit (`lock_blank_logit=True`)", ""])
    for tag in ("gipformer15", "vietnote78"):
        ml = audit["matched_lock_randomk"][tag]
        st = ml["row6_lock_vs_matched_lock_randomk"]
        cs = st["cs_en"]
        mc = st["mcnemar_cs"]
        lines.append(
            f"- **`{tag}` (`K={ml['k']}`, `{ml['base_mode']}`):** "
            f"Iter 2 Row 7 originally ran with `lock_blank_logit=False`. "
            f"Under matched `lock_blank_logit=True`, 5-seed Random-K gives `Overall_WER={ml['matched_lock_randomk_mean']['Overall_WER']:.2f} ± {ml['matched_lock_randomk_std']['Overall_WER']:.2f}%`, "
            f"`CS_EN_WER={ml['matched_lock_randomk_mean']['CS_EN_WER']:.2f} ± {ml['matched_lock_randomk_std']['CS_EN_WER']:.2f}%`. "
            f"Comparing Row 6 (`lock=True`) vs matched-lock Random-K (`lock=True`): "
            f"`CS_EN delta = {cs['delta_mean']:+.2f}%` `[{cs['ci_low']:+.2f}, {cs['ci_high']:+.2f}]` "
            f"(paired bootstrap `p={cs['p_value']:.4f}`, McNemar `+{mc['n_01_fixed']}/-{mc['n_10_broken']}`, `p={mc['p_value']:.4f}`)."
        )

    # Section 2: Iter 2 -> Iter 2.5 Delta & Residual Delta-L2
    lines.extend(
        [
            "",
            "## 2. Iteration 2 -> Iteration 2.5 Delta & `VI_MONO` Residual Delta-L2 Penalty",
            "",
            "- **Penalty Scaling Diagnosis:** An initial trial using `(delta ** 2).mean(dim=-1)` divided by `D=512`, reducing `0.2 * ||delta||^2 / 512` to `~0.0003` (`<0.05%` of `total_loss`), leaving `mean_delta_norm_vi=0.970` unpenalized and triggering early stopping at Epoch 2 (Held-out `Overall=15.99%`, `CS_EN=37.38%`, `VI_Macro=10.22%`). Switching `loss_delta_vi` to the exact vector squared-L2 norm `(delta[vi_mask] ** 2).sum(dim=-1)` places `lambda_delta_vi in [0.05, 0.2, 0.5]` on the same `O(0.1–0.5)` scale as `kl_loss`.",
            "",
        ]
    )
    if sweep:
        lines.extend(
            [
                "### `vietnote78` Probing-Set `--lambda-delta-vi` Sweep (`mlp_dim=2048, lambda_kl=1.0, max_vi_reg=+0.15%`)",
                "",
                "| lambda_delta_vi | Best Epoch (Gate) | `mean_delta_norm_vi` | `mean_delta_norm_cs` | Ratio `VI/CS` | Probe Overall | Probe CS_EN | Probe VI_Macro | Winner |",
                "|---:|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        win_dvi = (sweep.get("winner") or {}).get("lambda_delta_vi")
        for run in sweep.get("runs", []):
            g = run.get("best_gated") or run.get("best_any")
            tr = g.get("train", {})
            pr = g["probing"]
            is_w = win_dvi == run["lambda_delta_vi"]
            lines.append(
                f"| {run['lambda_delta_vi']} | {g['epoch']} ({'PASS' if run.get('best_gated') else 'FAIL'}) | "
                f"{tr.get('mean_delta_norm_vi', 0.0):.4f} | {tr.get('mean_delta_norm_cs', 0.0):.4f} | "
                f"{tr.get('delta_norm_ratio_vi_over_cs', 0.0):.4f} | "
                f"{pr['Overall_WER']:.2f}% | {pr['CS_EN_WER']:.2f}% | {pr['VI_Accent_Macro_WER']:.2f}% | "
                f"{'YES' if is_w else 'no'} |"
            )

    lines.extend(
        [
            "",
            "### Held-out Test Recovery: Iteration 2 -> Iteration 2.5 (`320` Utterances)",
            "",
            "| Backbone | Version | Track B Config | Overall WER | CS_EN WER | LCR_ext | VI_N / VI_C / VI_S | VI_Macro (`Delta vs Track A`) | `delta_vi / delta_cs` | p_Overall | p_CS | p_CS_vs_RandK |",
            "|---|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|",
        ]
    )
    for tag, r2_rows, r25_rows, norms in [
        ("vietnote78", vn_i2, vn_i25, vn_norms),
        ("gipformer15", gp_i2, gp_i25, gp_norms),
    ]:
        r_a = _find_prefix(r25_rows, "Row 1:")
        vi_a = float(r_a["VI_Macro"])
        b2 = _find_prefix(r2_rows, "Row 5:")
        b25 = _find_prefix(r25_rows, "Row 5:")
        j25 = _find_prefix(r25_rows, "Row 6:")
        # Find BEST row 6 in r25
        for c_r in r25_rows:
            if c_r["Track_Config"].startswith("Row 6:") and "[BEST]" in c_r["Track_Config"]:
                j25 = c_r
                break

        lines.append(
            f"| {tag} | Track A | {r_a['Track_Config']} | {r_a['Overall_WER']} | {r_a['CS_EN_WER']} | {r_a['LCR_extended']} | "
            f"{r_a['VI_North']}/{r_a['VI_Central']}/{r_a['VI_South']} | {r_a['VI_Macro']} (+0.00%) | — | — | — | — |"
        )
        lines.append(
            f"| {tag} | Iter 2 | {b2['Track_Config']} | {b2['Overall_WER']} | {b2['CS_EN_WER']} | {b2['LCR_extended']} | "
            f"{b2['VI_North']}/{b2['VI_Central']}/{b2['VI_South']} | {b2['VI_Macro']} ({float(b2['VI_Macro']) - vi_a:+.2f}%) | N/A | "
            f"{b2['p_Overall_vs_Base']} | {b2['p_CS_vs_Base']} | {b2['p_CS_vs_RandomK']} |"
        )
        ratio_str = f"{norms.get('mean_delta_norm_vi', 0.0):.3f} / {norms.get('mean_delta_norm_cs', 0.0):.3f} ({norms.get('ratio', 0.0):.2f})"
        lines.append(
            f"| {tag} | Iter 2.5 | {b25['Track_Config']} | {b25['Overall_WER']} | {b25['CS_EN_WER']} | {b25['LCR_extended']} | "
            f"{b25['VI_North']}/{b25['VI_Central']}/{b25['VI_South']} | {b25['VI_Macro']} ({float(b25['VI_Macro']) - vi_a:+.2f}%) | {ratio_str} | "
            f"{b25['p_Overall_vs_Base']} | {b25['p_CS_vs_Base']} | {b25['p_CS_vs_RandomK']} |"
        )
        lines.append(
            f"| {tag} | Iter 2.5 Best Hook | {j25['Track_Config']} | {j25['Overall_WER']} | {j25['CS_EN_WER']} | {j25['LCR_extended']} | "
            f"{j25['VI_North']}/{j25['VI_Central']}/{j25['VI_South']} | {j25['VI_Macro']} ({float(j25['VI_Macro']) - vi_a:+.2f}%) | — | "
            f"{j25['p_Overall_vs_Base']} | {j25['p_CS_vs_Base']} | {j25['p_CS_vs_RandomK']} |"
        )

    for tag, rows_t in [("vietnote78", vn_i25), ("gipformer15", gp_i25)]:
        cols = list(rows_t[0].keys())
        lines.extend(
            [
                "",
                f"### Full Iteration 2.5 Held-out Matrix (`{tag}`)",
                "",
                "| " + " | ".join(cols) + " |",
                "|" + "|".join(["---"] * len(cols)) + "|",
            ]
        )
        for r in rows_t:
            lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")

    # Section 3: Offline vs Streaming Parity on vietnote78
    off_a = _find_prefix(vn_i25, "Row 1:")
    off_b = _find_prefix(vn_i25, "Row 5:")
    lines.extend(
        [
            "",
            "## 3. `vietnote78` Offline (`chunk=-1`) vs True Causal Streaming (`chunk=16, left=128`) Parity",
            "",
            "| Decode Mode | Track Config | Chunk (`frames / ms`) | Left Context | Overall WER | CS_EN WER | LCR_ext | VI_N / VI_C / VI_S | VI_Macro | Del Rate | RTF | P95 Chunk (ms) | Status |",
            "|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|",
            f"| Offline | Track A Baseline | -1 (full) | -1 | {off_a['Overall_WER']} | {off_a['CS_EN_WER']} | {off_a['LCR_extended']} | {off_a['VI_North']}/{off_a['VI_Central']}/{off_a['VI_South']} | {off_a['VI_Macro']} | {off_a['Del_Rate']} | {off_a['RTF']} | {off_a['P95_Chunk_ms']} | {off_a['Stability_Flag']} |",
            f"| Offline | Track B Iter 2.5 (No Hook) | -1 (full) | -1 | {off_b['Overall_WER']} | {off_b['CS_EN_WER']} | {off_b['LCR_extended']} | {off_b['VI_North']}/{off_b['VI_Central']}/{off_b['VI_South']} | {off_b['VI_Macro']} | {off_b['Del_Rate']} | {off_b['RTF']} | {off_b['P95_Chunk_ms']} | {off_b['Stability_Flag']} |",
        ]
    )
    for sr in vn_stream:
        lines.append(
            f"| Streaming | {sr['Track_Config']} | {sr['Chunk_Size_Frames']} ({sr['Chunk_Ms']} ms) | {sr['Left_Context_Frames']} | "
            f"{sr['Overall_WER']} | {sr['CS_EN_WER']} | {sr['LCR_extended']} | "
            f"{sr['VI_North']}/{sr['VI_Central']}/{sr['VI_South']} | {sr['VI_Macro']} | {sr['Del_Rate']} | "
            f"{sr['RTF']} | {sr['P95_Chunk_ms']} | {sr['Stability_Flag']} |"
        )

    out_path = res_dir / "comparison_report_iter2p5.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
