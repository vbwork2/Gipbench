"""End-to-end orchestrator for the ViP-VL zero-overhead ablation matrix."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vipvl_ablation.audit import run_audit
from experiments.vipvl_ablation.eval import evaluate_checkpoint
from experiments.vipvl_ablation.mlws import DEFAULT_TAP_STACKS
from experiments.vipvl_ablation.report import build_ablation_report
from experiments.vipvl_ablation.train import (
    evaluate_probing_set,
    precompute_encoder_cache,
    prepare_tokenized_items,
    set_batch_count,
    train_ablation_run,
)
from models.backbone_loader import get_fbank_extractor, load_backbone_model
from probing.data_utils import ensure_disjoint_splits, load_experiment_config, load_split

CELL_DEFS: Dict[str, Dict[str, Any]] = {
    "E0_baseline": {"use_mlws": False, "use_dialect_sampling": False, "use_rf_mask": False, "rf_mask_naive_400ms": False},
    "E1_mlws": {"use_mlws": True, "use_dialect_sampling": False, "use_rf_mask": False, "rf_mask_naive_400ms": False},
    "E2_dialect_sample": {"use_mlws": False, "use_dialect_sampling": True, "use_rf_mask": False, "rf_mask_naive_400ms": False},
    "E3_rf_mask": {"use_mlws": False, "use_dialect_sampling": False, "use_rf_mask": True, "rf_mask_naive_400ms": False},
    "E3b_naive_400ms": {"use_mlws": False, "use_dialect_sampling": False, "use_rf_mask": True, "rf_mask_naive_400ms": True},
    "E4_full_bundle": {"use_mlws": True, "use_dialect_sampling": True, "use_rf_mask": True, "rf_mask_naive_400ms": False},
    "E4_minus_m1": {"use_mlws": False, "use_dialect_sampling": True, "use_rf_mask": True, "rf_mask_naive_400ms": False},
    "E4_minus_m2": {"use_mlws": True, "use_dialect_sampling": False, "use_rf_mask": True, "rf_mask_naive_400ms": False},
    "E4_minus_m3": {"use_mlws": True, "use_dialect_sampling": True, "use_rf_mask": False, "rf_mask_naive_400ms": False},
}


def _run_cell_seeds(
    model_tag: str,
    cells: List[str],
    seeds: List[int],
    cfg: Dict[str, Any],
    device: torch.device,
    output_root: Path,
    max_epochs: int,
    max_train_utts: Optional[int] = None,
    max_probe_utts: Optional[int] = None,
    max_test_utts: Optional[int] = None,
) -> Dict[str, List[Dict[str, Any]]]:
    split_paths = ensure_disjoint_splits(cfg, force_rebuild=False)
    base_model, sp, audit_cfg = load_backbone_model(model_tag=model_tag, track="track_a", device=device)
    set_batch_count(base_model, 100000.0)
    fbank = get_fbank_extractor(device)

    train_rows = prepare_tokenized_items(load_split(split_paths["train"]), sp, audit_cfg)
    probing_rows = load_split(split_paths["probing"])
    if max_train_utts is not None:
        vi_sub = [r for r in train_rows if r.get("stratum") == "S_VI_ACCENT"][: max(1, max_train_utts // 2)]
        cs_sub = [r for r in train_rows if r.get("stratum") != "S_VI_ACCENT"][: max(1, max_train_utts - len(vi_sub))]
        train_rows = vi_sub + cs_sub
    if max_probe_utts is not None:
        vi_p = [r for r in probing_rows if r.get("stratum") == "S_VI_ACCENT"][: max(1, max_probe_utts // 2)]
        cs_p = [r for r in probing_rows if r.get("stratum") != "S_VI_ACCENT"][: max(1, max_probe_utts - len(vi_p))]
        probing_rows = vi_p + cs_p

    need_single = any(not CELL_DEFS[c]["use_mlws"] for c in cells)
    need_mlws = any(CELL_DEFS[c]["use_mlws"] for c in cells)

    cache_tr_single = (
        precompute_encoder_cache(base_model, fbank, train_rows, device, use_mlws=False) if need_single else None
    )
    cache_pr_single = (
        precompute_encoder_cache(base_model, fbank, probing_rows, device, use_mlws=False) if need_single else None
    )
    cache_tr_mlws = (
        precompute_encoder_cache(base_model, fbank, train_rows, device, use_mlws=True, tap_stacks=DEFAULT_TAP_STACKS)
        if need_mlws
        else None
    )
    cache_pr_mlws = (
        precompute_encoder_cache(base_model, fbank, probing_rows, device, use_mlws=True, tap_stacks=DEFAULT_TAP_STACKS)
        if need_mlws
        else None
    )
    ref_probe_cache = cache_pr_single or cache_pr_mlws
    assert ref_probe_cache is not None
    baseline_probe = evaluate_probing_set(
        base_model, fbank, probing_rows, sp, audit_cfg, device, ref_probe_cache, mlws=None
    )
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    results: Dict[str, List[Dict[str, Any]]] = {}
    for run_id in cells:
        spec = CELL_DEFS[run_id]
        c_tr = cache_tr_mlws if spec["use_mlws"] else cache_tr_single
        c_pr = cache_pr_mlws if spec["use_mlws"] else cache_pr_single
        results[run_id] = []
        for seed in seeds:
            tr_res = train_ablation_run(
                model_tag=model_tag,
                run_id=run_id,
                seed=seed,
                cfg=cfg,
                device=device,
                output_root=output_root,
                use_mlws=spec["use_mlws"],
                use_dialect_sampling=spec["use_dialect_sampling"],
                cluster_assignments_path=output_root / "clusters/cluster_assignments_train.json",
                use_rf_mask=spec["use_rf_mask"],
                rf_mask_naive_400ms=spec["rf_mask_naive_400ms"],
                max_epochs=max_epochs,
                max_train_utts=max_train_utts,
                max_probe_utts=max_probe_utts,
                cached_train_enc=c_tr,
                cached_probing_enc=c_pr,
                baseline_probe=baseline_probe,
            )
            ev_res = evaluate_checkpoint(
                ckpt_path=Path(tr_res["best_ckpt"]),
                cfg=cfg,
                device=device,
                out_dir=Path(tr_res["run_dir"]),
                max_test_utts=max_test_utts,
            )
            results[run_id].append(ev_res)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--mode", choices=["audit", "smoke", "full"], default="smoke")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/vipvl_ablation")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2026])
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--run-gipformer15", action="store_true", default=True)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    if args.mode == "audit":
        payload = run_audit(args.config)
        out = args.output_root / "audit.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Wrote {out}")
        return

    cfg = load_experiment_config(args.config)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")

    if args.mode == "smoke":
        _run_cell_seeds(
            model_tag="vietnote78",
            cells=["E0_baseline", "E4_full_bundle"],
            seeds=[42],
            cfg=cfg,
            device=dev,
            output_root=args.output_root,
            max_epochs=min(2, args.max_epochs),
        )
        build_ablation_report(output_root=args.output_root)
        return

    # Full 3-seed ablation matrix on vietnote78
    main_cells = ["E0_baseline", "E1_mlws", "E2_dialect_sample", "E3_rf_mask", "E3b_naive_400ms", "E4_full_bundle"]
    vn_results = _run_cell_seeds(
        model_tag="vietnote78",
        cells=main_cells,
        seeds=args.seeds,
        cfg=cfg,
        device=dev,
        output_root=args.output_root,
        max_epochs=args.max_epochs,
    )

    # Conditional leave-one-out if E4_full_bundle underperforms any single-factor cell (E1, E2, E3)
    def _mean_score(cell: str) -> float:
        vals = [
            0.5 * r["offline"]["Overall_WER"] + 0.5 * r["offline"]["CS_EN_WER"]
            for r in vn_results[cell]
        ]
        return float(sum(vals) / len(vals))

    e4_score = _mean_score("E4_full_bundle")
    singles = {c: _mean_score(c) for c in ("E1_mlws", "E2_dialect_sample", "E3_rf_mask")}
    if any(e4_score > sc for sc in singles.values()):
        _run_cell_seeds(
            model_tag="vietnote78",
            cells=["E4_minus_m1", "E4_minus_m2", "E4_minus_m3"],
            seeds=args.seeds,
            cfg=cfg,
            device=dev,
            output_root=args.output_root,
            max_epochs=args.max_epochs,
        )

    # Cross-backbone validation on gipformer15: E0_baseline + top-2 winning cells
    if args.run_gipformer15:
        candidates = ["E1_mlws", "E2_dialect_sample", "E3_rf_mask", "E4_full_bundle"]
        top2 = sorted(candidates, key=_mean_score)[:2]
        _run_cell_seeds(
            model_tag="gipformer15",
            cells=["E0_baseline"] + top2,
            seeds=args.seeds,
            cfg=cfg,
            device=dev,
            output_root=args.output_root,
            max_epochs=args.max_epochs,
        )

    build_ablation_report(output_root=args.output_root)


if __name__ == "__main__":
    main()
