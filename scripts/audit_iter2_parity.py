"""WS-A: Iteration 2 Audit & Matched-Lock Random-K Parity Verification (no retraining)."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import get_fbank_extractor, load_backbone_model
from probing.data_utils import load_experiment_config, load_split
from probing.intervene import build_spec_from_config
from probing.stats_test import compare_pair, load_utterance_stats
from scripts.eval_matrix import _select_latency_subset, evaluate_test_row

KEY_PREFIXES = ("Row 1:", "Row 2:", "Row 3:", "Row 5:", "Row 6:", "Row 7:", "Row 9:")


def _extract_audit_rows(csv_path: Path) -> Dict[str, Any]:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    extracted = [
        r
        for r in rows
        if any(r["Track_Config"].startswith(pref) for pref in KEY_PREFIXES)
    ]
    r1 = next(r for r in rows if r["Track_Config"].startswith("Row 1:"))
    r5 = next(r for r in rows if r["Track_Config"].startswith("Row 5:"))
    regional_delta = {
        "VI_North_delta": round(float(r5["VI_North"]) - float(r1["VI_North"]), 3),
        "VI_Central_delta": round(float(r5["VI_Central"]) - float(r1["VI_Central"]), 3),
        "VI_South_delta": round(float(r5["VI_South"]) - float(r1["VI_South"]), 3),
        "VI_Macro_delta": round(float(r5["VI_Macro"]) - float(r1["VI_Macro"]), 3),
    }
    return {"rows": extracted, "regional_delta_B_minus_A": regional_delta}


def run_matched_lock_randomk(
    model_tag: str,
    cfg: Dict[str, Any],
    device: str = "cuda",
) -> Dict[str, Any]:
    p_cfg = cfg["probing"]
    e_cfg = cfg["evaluation"]
    s_cfg = cfg.get("stats", {})
    seeds = [int(s) for s in p_cfg.get("random_k_seeds", [42, 43, 44, 45, 46])]
    n_boot = int(s_cfg.get("bootstrap_iters", 10000))
    boot_seed = int(s_cfg.get("bootstrap_seed", 2026))
    chunk_frames = int(e_cfg["chunk_frames"])

    probe_root = REPO_ROOT / p_cfg["output_dir"] / model_tag
    exp_root = REPO_ROOT / cfg["training"]["output_dir"] / model_tag
    utt_dir = exp_root / "eval_utts"
    ckpt = exp_root / "checkpoints/deep_joiner_best.pt"
    cal = json.loads((probe_root / "calibrated_configs.json").read_text(encoding="utf-8"))["configs"]
    best_topk = cal["track_b_best_topk"]
    k_val = int(best_topk.get("k") or 64)
    base_mode = str(best_topk.get("mode") or "mean_ablation")
    mod_name = str(best_topk["module_name"])

    scores_b = torch.load(str(probe_root / "track_b/neuron_scores.pt"), map_location="cpu", weights_only=False)
    test_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "test.jsonl")
    latency_rows = _select_latency_subset(test_rows, per_stratum=8)

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    model_b, sp, audit_cfg = load_backbone_model(
        model_tag=model_tag, track="track_b", checkpoint=ckpt, device=dev
    )
    fbank = get_fbank_extractor(dev)
    blank_id = int(audit_cfg["blank_id"])
    cache_b: Dict[str, Any] = {}
    wav_cache: Dict[str, Any] = {}

    runs = []
    for sd in seeds:
        entry = {
            "module_name": mod_name,
            "mode": "random_ablation",
            "base_mode": base_mode,
            "k": k_val,
            "alpha": float(best_topk.get("alpha", 1.0)),
            "gate_threshold": best_topk.get("gate_threshold"),
            "random_seed": sd,
        }
        spec = build_spec_from_config(entry, scores_b, lock_blank_logit=True, blank_id=blank_id, seed=sd)
        sd_path = utt_dir / f"track_b_randomk_lock_seed{sd}.jsonl"
        met = evaluate_test_row(
            model_b,
            fbank,
            test_rows,
            latency_rows,
            sp,
            audit_cfg,
            dev,
            spec,
            cache_b,
            wav_cache,
            chunk_frames=chunk_frames,
            utt_out_path=sd_path,
        )
        runs.append((met["CS_EN_WER"], sd, met, sd_path))

    runs.sort(key=lambda x: x[0])
    med_path = utt_dir / "track_b_randomk_lock_median.jsonl"
    med_path.write_text(runs[len(runs) // 2][3].read_text(encoding="utf-8"), encoding="utf-8")

    mets = [x[2] for x in runs]
    mean_map = {k: round(float(np.mean([m[k] for m in mets])), 4) for k in mets[0]}
    std_map = {k: round(float(np.std([m[k] for m in mets], ddof=1)), 4) for k in mets[0]}

    # Compare Row 6 locked against matched-lock Random-K median
    row6_lock_path = utt_dir / "track_b_best_joiner_lock.jsonl"
    med_utts = load_utterance_stats(med_path)
    row6_lock_utts = load_utterance_stats(row6_lock_path)
    stats_matched = compare_pair(med_utts, row6_lock_utts, n_boot=n_boot, seed=boot_seed)

    # Also compare Row 6 unlocked (from saved stats) to show prior mismatch
    stats_iter2_path = exp_root / "stats_results.json"
    stats_iter2 = json.loads(stats_iter2_path.read_text(encoding="utf-8")) if stats_iter2_path.is_file() else {}
    unmatched = stats_iter2.get("Track B + Best DeepJoiner Hook vs Track B + Random-K", {})

    del model_b, cache_b
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "model_tag": model_tag,
        "row7_iter2_lock_flag": False,
        "row6_best_lock_config": best_topk,
        "k": k_val,
        "base_mode": base_mode,
        "module_name": mod_name,
        "matched_lock_randomk_mean": mean_map,
        "matched_lock_randomk_std": std_map,
        "row6_lock_vs_matched_lock_randomk": stats_matched,
        "prior_unmatched_row6_unlock_vs_randomk_unlock": unmatched,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    res_dir = REPO_ROOT / cfg["evaluation"]["results_dir"]
    audit: Dict[str, Any] = {
        "tables": {
            "vietnote78": _extract_audit_rows(res_dir / "vietnote78_metrics_iter2.csv"),
            "gipformer15": _extract_audit_rows(res_dir / "gipformer15_metrics_iter2.csv"),
        },
        "matched_lock_randomk": {},
    }
    for tag in ("gipformer15", "vietnote78"):
        print(f"=== Running Matched-Lock (lock=True) 5-seed Random-K Audit on {tag} Iter 2 ===")
        ml = run_matched_lock_randomk(tag, cfg, device=args.device)
        audit["matched_lock_randomk"][tag] = ml
        st = ml["row6_lock_vs_matched_lock_randomk"]
        print(
            f"[{tag}] Random-K (lock=True) CS_EN={ml['matched_lock_randomk_mean']['CS_EN_WER']:.2f} +/- "
            f"{ml['matched_lock_randomk_std']['CS_EN_WER']:.2f}% | "
            f"Row6(lock=True) vs RandomK(lock=True): CS_delta={st['cs_en']['delta_mean']:+.2f}% "
            f"(boot p={st['cs_en']['p_value']:.4f}, McNemar +{st['mcnemar_cs']['n_01_fixed']}/"
            f"-{st['mcnemar_cs']['n_10_broken']} p={st['mcnemar_cs']['p_value']:.4f})"
        )

    out_path = REPO_ROOT / cfg["training"]["output_dir"] / "iter2_audit_parity.json"
    out_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved WS-A audit -> {out_path}")


if __name__ == "__main__":
    main()
