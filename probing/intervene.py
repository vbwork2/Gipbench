"""Phase 3.3: Causal Intervention Modes & Probing-Set Calibration (with --lock-blank-logit)."""

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.vietnote_loader import (
    get_fbank_extractor,
    greedy_decode_batch,
    greedy_decode_utterance,
    load_audio_16k,
    load_vietnote_model,
)
from probing.data_utils import compute_corpus_metrics, load_experiment_config, load_split
from probing.hook_engine import InterventionSpec, NeuronHookManager


def evaluate_with_intervention(
    model,
    fbank,
    rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    spec: Optional[InterventionSpec] = None,
    cached_encoders: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    cached_wavs: Optional[Dict[str, np.ndarray]] = None,
    measure_drift: bool = True,
    chunk_frames: int = 16,
    decode_batch_size: int = 32,
) -> Dict[str, Any]:
    """Decode a split under optional InterventionSpec and return metrics."""
    model.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    interventions = [spec] if (spec is not None and spec.mode != "none") else []
    is_encoder_hook = any(s.module_name.startswith("encoder.") for s in interventions)

    # First ensure encoder outputs (with encoder hook if active, else cached clean) are computed.
    enc_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    clean_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    enc_ms_list: List[float] = []

    enc_interventions = interventions if is_encoder_hook else []
    for row in rows:
        uid = row["id"]
        clean_enc = cached_encoders.get(uid) if cached_encoders is not None else None
        if clean_enc is None or is_encoder_hook:
            if cached_wavs is not None and uid in cached_wavs:
                wav = cached_wavs[uid]
            else:
                wav = load_audio_16k(REPO_ROOT / row["audio"])
                if cached_wavs is not None:
                    cached_wavs[uid] = wav
            t0 = time.perf_counter()
            with torch.inference_mode():
                x, x_lens = fbank([torch.from_numpy(wav)])
                if is_encoder_hook:
                    with NeuronHookManager(model, interventions=enc_interventions, blank_id=blank_id, measure_drift=False):
                        cur_enc, cur_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                    if clean_enc is None:
                        clean_enc_out, clean_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                        clean_enc = (clean_enc_out, clean_lens)
                        if cached_encoders is not None:
                            cached_encoders[uid] = clean_enc
                else:
                    cur_enc, cur_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                    clean_enc = (cur_enc, cur_lens)
                    if cached_encoders is not None:
                        cached_encoders[uid] = clean_enc
            enc_ms_list.append((time.perf_counter() - t0) * 1000.0)
            enc_items.append((cur_enc, cur_lens))
        else:
            enc_items.append(clean_enc)
            enc_ms_list.append(0.0)
        clean_items.append(clean_enc)

    # Batched greedy decode over cached/hooked encoder frames
    hyp_texts: List[str] = []
    dec_ms_list: List[float] = []
    drifts: List[float] = []
    joiner_interventions = [] if is_encoder_hook else interventions

    for start in range(0, len(rows), decode_batch_size):
        end = min(len(rows), start + decode_batch_size)
        b_enc = enc_items[start:end]
        b_clean = clean_items[start:end] if (measure_drift or (spec is not None and spec.lock_blank_logit)) else None
        if interventions:
            # Note: if encoder hook is active, output_linear hook only needs clean_pad to measure drift/lock blank
            hook_list = interventions
            with NeuronHookManager(
                model, interventions=hook_list, blank_id=blank_id, measure_drift=measure_drift
            ) as mgr:
                texts, dec_ms = greedy_decode_batch(
                    model,
                    b_enc,
                    sp,
                    device,
                    blank_id=blank_id,
                    context_size=ctx_size,
                    hook_manager=mgr,
                    clean_enc_list=b_clean,
                )
                b_drift = mgr.mean_blank_logit_drift()
        else:
            texts, dec_ms = greedy_decode_batch(
                model, b_enc, sp, device, blank_id=blank_id, context_size=ctx_size
            )
            b_drift = 0.0
        hyp_texts.extend(texts)
        dec_ms_list.extend(dec_ms)
        drifts.extend([b_drift] * (end - start))

    records = [
        {
            **row,
            "hyp_text": hyp,
            "encode_ms": ems,
            "decode_ms": dms,
            "chunk_latencies_ms": [],
            "mean_blank_logit_drift": dr,
        }
        for row, hyp, ems, dms, dr in zip(rows, hyp_texts, enc_ms_list, dec_ms_list, drifts)
    ]
    return compute_corpus_metrics(records, sp=sp, token_taxonomy=token_taxonomy)


def build_spec_from_config(
    config_entry: Dict[str, Any],
    scores_payload: Dict[str, Any],
    lock_blank_logit: bool = False,
    blank_id: int = 0,
    seed: int = 42,
) -> InterventionSpec:
    mode = config_entry["mode"]
    if mode == "none":
        return InterventionSpec(module_name="", mode="none", lock_blank_logit=lock_blank_logit, blank_id=blank_id)

    lname = config_entry["module_name"]
    layer = scores_payload["layers"][lname]
    k = config_entry.get("k")
    alpha = float(config_entry.get("alpha", 1.0))
    protected = bool(config_entry.get("accent_protected", False))
    gate_thresh = config_entry.get("gate_threshold")

    indices: Optional[List[int]] = None
    if mode == "random_ablation":
        rng = random.Random(seed)
        k_val = int(k or 16)
        indices = sorted(rng.sample(range(int(layer["dim"])), min(k_val, int(layer["dim"]))))
    elif k is not None:
        rank_key = "rankings_protected" if protected else "rankings_unfiltered"
        indices = [int(i) for i in layer[rank_key][str(int(k))]]

    return InterventionSpec(
        module_name=lname,
        mode=mode,
        neuron_indices=indices,
        cs_pass_mean=layer["mu_pass"],
        steering_vector=layer["v_steer"],
        alpha=alpha,
        gate_threshold=gate_thresh,
        lock_blank_logit=lock_blank_logit,
        blank_id=blank_id,
    )


def _calibration_objective(metrics: Dict[str, Any], baseline: Dict[str, Any]) -> float:
    cs_wer = metrics["CS_EN_WER"]
    overall_pen = max(0.0, metrics["Overall_WER"] - baseline["Overall_WER"])
    vi_pen = max(0.0, metrics["VI_Accent_Macro_WER"] - baseline["VI_Accent_Macro_WER"])
    del_pen = max(0.0, (metrics["Deletion_Rate"] - baseline["Deletion_Rate"]) - 1.5)
    return float(cs_wer + 0.3 * overall_pen + 0.4 * vi_pen + 3.0 * del_pen)


def _pick_best_layer(scores_payload: Dict[str, Any], prefix: str) -> str:
    cands = [k for k in scores_payload["layers"] if k.startswith(prefix)]
    assert cands, f"No layers found with prefix {prefix}"
    return max(cands, key=lambda k: float(scores_payload["layers"][k]["s_causal"].max().item()))


def calibrate_on_probing_set(
    cfg: Dict[str, Any],
    track_b_checkpoint: Path,
    device: str = "cuda",
) -> Path:
    """Select all K, alpha, and gate_threshold values strictly on the Probing Set."""
    m_cfg = cfg["model"]
    p_cfg = cfg["probing"]
    probing_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "probing.jsonl")
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    k_values = [int(k) for k in p_cfg["k_values"]]
    alphas = [float(a) for a in p_cfg["alphas"]]

    calibrated: Dict[str, Any] = {"probing_baselines": {}, "configs": {}, "sweep_logs": {}}

    # Track A Calibration
    model_a, sp, audit_cfg = load_vietnote_model(
        track="track_a", checkpoint=m_cfg["checkpoint_path"], audit_path=m_cfg["audit_path"], device=dev
    )
    fbank = get_fbank_extractor(dev)
    blank_id = int(audit_cfg["blank_id"])
    scores_a = torch.load(
        str(REPO_ROOT / p_cfg["output_dir"] / "track_a/neuron_scores.pt"), map_location="cpu", weights_only=False
    )
    cache_a: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    wav_cache: Dict[str, np.ndarray] = {}
    base_a = evaluate_with_intervention(
        model_a, fbank, probing_rows, sp, audit_cfg, dev, None, cache_a, wav_cache, measure_drift=False
    )
    calibrated["probing_baselines"]["track_a"] = base_a
    print("[Calibrate Track A Baseline]:", json.dumps(base_a))

    best_enc_a = _pick_best_layer(scores_a, "encoder.")
    joiner_a = "joiner.hook_base_tanh"

    def _sweep(model, cache, scores, candidates: List[Dict[str, Any]], baseline: Dict[str, Any], tag: str):
        best_entry = None
        best_obj = float("inf")
        logs = []
        for entry in candidates:
            spec = build_spec_from_config(entry, scores, lock_blank_logit=False, blank_id=blank_id)
            met = evaluate_with_intervention(
                model, fbank, probing_rows, sp, audit_cfg, dev, spec, cache, wav_cache, measure_drift=False
            )
            obj = _calibration_objective(met, baseline)
            logs.append({"entry": entry, "obj": round(obj, 3), "metrics": met})
            if obj < best_obj:
                best_obj = obj
                best_entry = entry
        calibrated["sweep_logs"][tag] = logs
        print(f"  Best {tag}: {best_entry} (obj={best_obj:.3f})")
        return best_entry

    enc_a_cands = [
        {"track": "track_a", "module_name": best_enc_a, "mode": "mean_ablation", "k": k}
        for k in (4, 16, 64)
    ] + [
        {"track": "track_a", "module_name": best_enc_a, "mode": "steering", "k": None, "alpha": a}
        for a in (0.5, 1.0)
    ]
    calibrated["configs"]["track_a_encoder_mean"] = _sweep(
        model_a,
        cache_a,
        scores_a,
        [{"track": "track_a", "module_name": best_enc_a, "mode": "mean_ablation", "k": k} for k in (4, 16, 64)],
        base_a,
        "track_a_encoder_mean",
    )
    calibrated["configs"]["track_a_encoder_steer"] = _sweep(
        model_a,
        cache_a,
        scores_a,
        [{"track": "track_a", "module_name": best_enc_a, "mode": "steering", "k": None, "alpha": a} for a in (0.5, 1.0)],
        base_a,
        "track_a_encoder_steer",
    )
    calibrated["configs"]["track_a_joiner_mean"] = _sweep(
        model_a,
        cache_a,
        scores_a,
        [{"track": "track_a", "module_name": joiner_a, "mode": "mean_ablation", "k": k} for k in k_values],
        base_a,
        "track_a_joiner_mean",
    )
    calibrated["configs"]["track_a_joiner_steer"] = _sweep(
        model_a,
        cache_a,
        scores_a,
        [{"track": "track_a", "module_name": joiner_a, "mode": "steering", "k": None, "alpha": a} for a in alphas],
        base_a,
        "track_a_joiner_steer",
    )
    del model_a, cache_a
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Track B Calibration
    model_b, sp, audit_cfg = load_vietnote_model(
        track="track_b",
        checkpoint=track_b_checkpoint,
        audit_path=m_cfg["audit_path"],
        device=dev,
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
    )
    scores_b = torch.load(
        str(REPO_ROOT / p_cfg["output_dir"] / "track_b/neuron_scores.pt"), map_location="cpu", weights_only=False
    )
    cache_b: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    base_b = evaluate_with_intervention(
        model_b, fbank, probing_rows, sp, audit_cfg, dev, None, cache_b, wav_cache, measure_drift=False
    )
    calibrated["probing_baselines"]["track_b"] = base_b
    print("[Calibrate Track B Baseline]:", json.dumps(base_b))

    best_mlp_b = _pick_best_layer(scores_b, "joiner.mlp_blocks.")
    other_mlp_b = [k for k in scores_b["layers"] if k.startswith("joiner.mlp_blocks.") and k != best_mlp_b]

    calibrated["configs"]["track_b_zero"] = _sweep(
        model_b,
        cache_b,
        scores_b,
        [{"track": "track_b", "module_name": best_mlp_b, "mode": "zero_ablation", "k": k} for k in k_values]
        + [{"track": "track_b", "module_name": m, "mode": "zero_ablation", "k": k} for m in other_mlp_b for k in (16, 64)],
        base_b,
        "track_b_zero",
    )
    calibrated["configs"]["track_b_mean"] = _sweep(
        model_b,
        cache_b,
        scores_b,
        [{"track": "track_b", "module_name": best_mlp_b, "mode": "mean_ablation", "k": k} for k in k_values]
        + [{"track": "track_b", "module_name": m, "mode": "mean_ablation", "k": k} for m in other_mlp_b for k in (16, 64)],
        base_b,
        "track_b_mean",
    )
    calibrated["configs"]["track_b_steer"] = _sweep(
        model_b,
        cache_b,
        scores_b,
        [{"track": "track_b", "module_name": best_mlp_b, "mode": "steering", "k": k, "alpha": a}
         for k in (None, 32)
         for a in alphas]
        + [{"track": "track_b", "module_name": m, "mode": "steering", "k": None, "alpha": a}
           for m in other_mlp_b
           for a in (0.5, 1.0)],
        base_b,
        "track_b_steer",
    )
    gate_threshs = scores_b.get("candidate_gate_thresholds", [0.6, 0.8, 1.0])
    best_steer = calibrated["configs"]["track_b_steer"]
    calibrated["configs"]["track_b_conditional_gate"] = _sweep(
        model_b,
        cache_b,
        scores_b,
        [
            {
                "track": "track_b",
                "module_name": best_steer["module_name"],
                "mode": "conditional_gate",
                "k": best_steer.get("k"),
                "alpha": best_steer["alpha"],
                "gate_threshold": float(gt),
            }
            for gt in gate_threshs
        ],
        base_b,
        "track_b_conditional_gate",
    )
    calibrated["configs"]["track_b_accent_protected"] = _sweep(
        model_b,
        cache_b,
        scores_b,
        [
            {
                "track": "track_b",
                "module_name": best_mlp_b,
                "mode": "mean_ablation",
                "k": k,
                "accent_protected": True,
            }
            for k in k_values
        ]
        + [
            {
                "track": "track_b",
                "module_name": best_mlp_b,
                "mode": "steering",
                "k": k,
                "alpha": a,
                "accent_protected": True,
            }
            for k in (16, 32, 64)
            for a in (0.5, 1.0)
        ],
        base_b,
        "track_b_accent_protected",
    )

    out_path = REPO_ROOT / p_cfg["output_dir"] / "calibrated_configs.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calibrated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Saved calibrated configs -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument(
        "--track-b-ckpt",
        type=Path,
        default=REPO_ROOT / "exp/deepjoiner/checkpoints/deep_joiner_best.pt",
    )
    parser.add_argument("--track", choices=["track_a", "track_b"], default="track_b")
    parser.add_argument("--split", choices=["probing", "test"], default="probing")
    parser.add_argument("--module", default="joiner.mlp_blocks.1.hook_act")
    parser.add_argument(
        "--mode",
        choices=["none", "zero_ablation", "mean_ablation", "steering", "conditional_gate", "random_ablation"],
        default="none",
    )
    parser.add_argument("--k", type=int, default=16)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--gate-threshold", type=float, default=0.8)
    parser.add_argument("--accent-protected", action="store_true")
    parser.add_argument("--lock-blank-logit", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    if args.calibrate:
        calibrate_on_probing_set(cfg, args.track_b_ckpt, device=args.device)
        return

    m_cfg = cfg["model"]
    p_cfg = cfg["probing"]
    rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / f"{args.split}.jsonl")
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ckpt = m_cfg["checkpoint_path"] if args.track == "track_a" else args.track_b_ckpt
    model, sp, audit_cfg = load_vietnote_model(
        track=args.track,
        checkpoint=ckpt,
        audit_path=m_cfg["audit_path"],
        device=dev,
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
    )
    fbank = get_fbank_extractor(dev)
    scores = torch.load(
        str(REPO_ROOT / p_cfg["output_dir"] / f"{args.track}/neuron_scores.pt"),
        map_location="cpu",
        weights_only=False,
    )
    entry = {
        "module_name": args.module,
        "mode": args.mode,
        "k": args.k,
        "alpha": args.alpha,
        "gate_threshold": args.gate_threshold,
        "accent_protected": args.accent_protected,
    }
    spec = build_spec_from_config(
        entry,
        scores,
        lock_blank_logit=args.lock_blank_logit,
        blank_id=int(audit_cfg["blank_id"]),
        seed=int(cfg["seed"]),
    )
    metrics = evaluate_with_intervention(model, fbank, rows, sp, audit_cfg, dev, spec=spec)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
