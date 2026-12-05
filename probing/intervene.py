"""Phase 3.3 (Iteration 2): Multi-Backbone, Multi-Site Causal Interventions & Probing Calibration."""

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import (
    get_fbank_extractor,
    greedy_decode_batch,
    load_audio_16k,
    load_backbone_model,
)
from probing.data_utils import compute_corpus_metrics, load_experiment_config, load_split
from probing.hook_engine import InterventionSpec, NeuronHookManager


def _normalize_specs(
    spec: Optional[Union[InterventionSpec, Sequence[InterventionSpec]]],
) -> List[InterventionSpec]:
    if spec is None:
        return []
    if isinstance(spec, InterventionSpec):
        return [spec] if spec.mode != "none" else []
    return [s for s in spec if s is not None and s.mode != "none"]


def encode_rows_batched(
    model,
    fbank,
    rows: List[Dict[str, Any]],
    device: torch.device,
    enc_interventions: Optional[Sequence[InterventionSpec]] = None,
    cached_wavs: Optional[Dict[str, np.ndarray]] = None,
    blank_id: int = 0,
    max_batch_sec: float = 16.0,
) -> Tuple[List[Tuple[torch.Tensor, torch.Tensor]], List[float]]:
    """Run forward_encoder in duration-capped batches (4 GB VRAM safe) and return per-row outputs in order."""
    indexed = list(enumerate(rows))
    indexed.sort(key=lambda iv: float(iv[1].get("duration", 0.0)))

    batches: List[List[Tuple[int, Dict[str, Any]]]] = []
    cur: List[Tuple[int, Dict[str, Any]]] = []
    cur_dur = 0.0
    for idx, r in indexed:
        d = max(1.0, float(r.get("duration", 4.0)))
        if cur and (cur_dur + d > max_batch_sec or len(cur) >= 8):
            batches.append(cur)
            cur = [(idx, r)]
            cur_dur = d
        else:
            cur.append((idx, r))
            cur_dur += d
    if cur:
        batches.append(cur)

    enc_out_ordered: List[Optional[Tuple[torch.Tensor, torch.Tensor]]] = [None] * len(rows)
    ms_ordered: List[float] = [0.0] * len(rows)
    active_enc = [s for s in (enc_interventions or []) if s.mode != "none"]

    with torch.no_grad():
        for b in batches:
            waves = []
            for _idx, r in b:
                uid = r["id"]
                if cached_wavs is not None and uid in cached_wavs:
                    w = cached_wavs[uid]
                else:
                    w = load_audio_16k(REPO_ROOT / r["audio"])
                    if cached_wavs is not None:
                        cached_wavs[uid] = w
                waves.append(torch.from_numpy(w))
            t0 = time.perf_counter()
            x, x_lens = fbank(waves)
            if active_enc:
                with NeuronHookManager(model, interventions=active_enc, blank_id=blank_id, measure_drift=False):
                    enc, elens = model.forward_encoder(x.to(device), x_lens.to(device))
            else:
                enc, elens = model.forward_encoder(x.to(device), x_lens.to(device))
            batch_ms = (time.perf_counter() - t0) * 1000.0
            per_ms = batch_ms / max(1, len(b))
            for pos, (orig_idx, _r) in enumerate(b):
                L = int(elens[pos].item())
                enc_out_ordered[orig_idx] = (
                    enc[pos : pos + 1, :L, :].detach(),
                    elens[pos : pos + 1].detach(),
                )
                ms_ordered[orig_idx] = per_ms
            del x, x_lens, enc, elens

    return [item for item in enc_out_ordered if item is not None], ms_ordered


def evaluate_with_intervention(
    model,
    fbank,
    rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    spec: Optional[Union[InterventionSpec, Sequence[InterventionSpec]]] = None,
    cached_encoders: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
    cached_wavs: Optional[Dict[str, np.ndarray]] = None,
    measure_drift: bool = True,
    chunk_frames: int = 16,
    decode_batch_size: int = 32,
    precomputed_enc_items: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Dict[str, Any]:
    """Decode a split under single or multi-site InterventionSpecs and return metrics."""
    model.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    interventions = _normalize_specs(spec)
    enc_interventions = [s for s in interventions if s.module_name.startswith("encoder.")]
    is_encoder_hook = bool(enc_interventions)

    if cached_encoders is not None and any(r["id"] not in cached_encoders for r in rows):
        missing_rows = [r for r in rows if r["id"] not in cached_encoders]
        m_encs, _ = encode_rows_batched(
            model, fbank, missing_rows, device, enc_interventions=None, cached_wavs=cached_wavs, blank_id=blank_id
        )
        for r, ce in zip(missing_rows, m_encs):
            cached_encoders[r["id"]] = ce

    clean_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    if cached_encoders is not None:
        clean_items = [cached_encoders[r["id"]] for r in rows]

    if precomputed_enc_items is not None:
        enc_items = precomputed_enc_items
        enc_ms_list = [0.0] * len(rows)
    elif is_encoder_hook:
        enc_items, enc_ms_list = encode_rows_batched(
            model, fbank, rows, device, enc_interventions=enc_interventions, cached_wavs=cached_wavs, blank_id=blank_id
        )
    elif cached_encoders is not None:
        enc_items = clean_items
        enc_ms_list = [0.0] * len(rows)
    else:
        enc_items, enc_ms_list = encode_rows_batched(
            model, fbank, rows, device, enc_interventions=None, cached_wavs=cached_wavs, blank_id=blank_id
        )
        clean_items = enc_items

    hyp_texts: List[str] = []
    dec_ms_list: List[float] = []
    drifts: List[float] = []
    need_clean = measure_drift or any(s.lock_blank_logit for s in interventions)

    with torch.no_grad():
        for start in range(0, len(rows), decode_batch_size):
            end = min(len(rows), start + decode_batch_size)
            b_enc = enc_items[start:end]
            b_clean = clean_items[start:end] if need_clean else None
            if interventions:
                with NeuronHookManager(
                    model, interventions=interventions, blank_id=blank_id, measure_drift=measure_drift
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
    random_seed = config_entry.get("random_seed")
    base_mode = config_entry.get("base_mode")

    indices: Optional[List[int]] = None
    eff_mode = mode
    if mode == "random_ablation" or random_seed is not None:
        r_seed = int(random_seed if random_seed is not None else seed)
        rng = random.Random(r_seed)
        k_val = int(k if k is not None else 64)
        dim = int(layer["dim"])
        indices = sorted(rng.sample(range(dim), min(k_val, dim)))
        if mode == "random_ablation":
            eff_mode = str(base_mode or "mean_ablation")
    elif k is not None:
        rank_key = "rankings_protected" if protected else "rankings_unfiltered"
        ranks = layer[rank_key]
        k_str = str(int(k))
        if k_str in ranks:
            indices = [int(i) for i in ranks[k_str]]
        else:
            # Fallback if k was outside precomputed dictionary keys
            scores_tensor = layer["combined_score"].clone()
            if protected:
                scores_tensor[layer["accent_sensitive_mask"]] = -1e9
            indices = [int(i) for i in torch.argsort(scores_tensor, descending=True)[: int(k)].tolist()]

    return InterventionSpec(
        module_name=lname,
        mode=eff_mode,
        neuron_indices=indices,
        cs_pass_mean=layer["mu_pass"],
        steering_vector=layer["v_steer"],
        alpha=alpha,
        gate_threshold=gate_thresh,
        lock_blank_logit=lock_blank_logit,
        blank_id=blank_id,
    )


def build_specs_from_entry(
    config_entry: Union[Dict[str, Any], Sequence[Dict[str, Any]]],
    scores_payload: Dict[str, Any],
    lock_blank_logit: bool = False,
    blank_id: int = 0,
    seed: int = 42,
) -> List[InterventionSpec]:
    """Build single or multi-site List[InterventionSpec] from calibration JSON entry."""
    if isinstance(config_entry, (list, tuple)):
        return [
            build_spec_from_config(e, scores_payload, lock_blank_logit=lock_blank_logit, blank_id=blank_id, seed=seed)
            for e in config_entry
        ]
    if "sites" in config_entry:
        return [
            build_spec_from_config(e, scores_payload, lock_blank_logit=lock_blank_logit, blank_id=blank_id, seed=seed)
            for e in config_entry["sites"]
        ]
    return [
        build_spec_from_config(
            config_entry, scores_payload, lock_blank_logit=lock_blank_logit, blank_id=blank_id, seed=seed
        )
    ]


def _calibration_objective(metrics: Dict[str, Any], baseline: Dict[str, Any]) -> float:
    cs_wer = metrics["CS_EN_WER"]
    overall_pen = max(0.0, metrics["Overall_WER"] - baseline["Overall_WER"])
    vi_pen = max(0.0, metrics["VI_Accent_Macro_WER"] - baseline["VI_Accent_Macro_WER"])
    del_pen = max(0.0, (metrics["Deletion_Rate"] - baseline["Deletion_Rate"]) - 1.5)
    return float(cs_wer + 0.3 * overall_pen + 0.4 * vi_pen + 3.0 * del_pen)


def _pick_best_layer(scores_payload: Dict[str, Any], prefix: str) -> str:
    cands = [k for k in scores_payload["layers"] if k.startswith(prefix)]
    assert cands, f"No layers found with prefix {prefix}"
    return max(
        cands,
        key=lambda k: (
            float(torch.nan_to_num(scores_payload["layers"][k]["s_causal"], nan=-1e9).max().item()),
            float(torch.nan_to_num(scores_payload["layers"][k]["s_bias"], nan=-1e9).max().item()),
        ),
    )


def calibrate_on_probing_set(
    model_tag: str,
    cfg: Dict[str, Any],
    track_b_checkpoint: Optional[Path] = None,
    device: str = "cuda",
    run_tag: str = "",
) -> Path:
    """Select all K, alpha, gate_threshold, and multi-site joint configs strictly on Probing Set."""
    t_cfg = cfg["training"]
    p_cfg = cfg["probing"]
    suffix = f"_{run_tag}" if run_tag else ""
    probe_root = REPO_ROOT / p_cfg["output_dir"] / model_tag
    if track_b_checkpoint is None:
        track_b_checkpoint = (
            REPO_ROOT / t_cfg["output_dir"] / model_tag / f"checkpoints/deep_joiner{suffix}_best.pt"
        )

    probing_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "probing.jsonl")
    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    k_values = [int(k) for k in p_cfg["k_values"]]
    alphas = [float(a) for a in p_cfg["alphas"]]

    calibrated: Dict[str, Any] = {
        "model_tag": model_tag,
        "run_tag": run_tag,
        "probing_baselines": {},
        "configs": {},
        "sweep_logs": {},
    }

    def _sweep(model, cache, scores, candidates: List[Dict[str, Any]], baseline: Dict[str, Any], tag: str):
        best_entry = None
        best_obj = float("inf")
        best_met = None
        logs = []
        for ci, entry in enumerate(candidates):
            t_c = time.perf_counter()
            specs = build_specs_from_entry(entry, scores, lock_blank_logit=False, blank_id=int(audit_cfg["blank_id"]))
            met = evaluate_with_intervention(
                model, fbank, probing_rows, sp, audit_cfg, dev, specs, cache, wav_cache, measure_drift=False
            )
            obj = _calibration_objective(met, baseline)
            print(
                f"  -> [{tag} {ci+1}/{len(candidates)}] {time.perf_counter()-t_c:.1f}s | "
                f"obj={obj:.2f} CS={met['CS_EN_WER']:.2f}% WER={met['Overall_WER']:.2f}%",
                flush=True,
            )
            logs.append({"entry": entry, "obj": round(obj, 3), "metrics": met})
            if obj < best_obj:
                best_obj = obj
                best_entry = entry
                best_met = met
        calibrated["sweep_logs"][tag] = logs
        print(
            f"[{model_tag}] Best {tag}: obj={best_obj:.3f} | "
            f"CS_EN={best_met['CS_EN_WER']:.2f}% WER={best_met['Overall_WER']:.2f}% "
            f"VI={best_met['VI_Accent_Macro_WER']:.2f}%"
        )
        return best_entry, best_obj

    wav_cache: Dict[str, np.ndarray] = {}
    base_cal_path = probe_root / "calibrated_configs.json"
    if suffix and base_cal_path.is_file():
        prev_cal = json.loads(base_cal_path.read_text(encoding="utf-8"))
        calibrated["probing_baselines"]["track_a"] = prev_cal["probing_baselines"]["track_a"]
        for k in ("track_a_encoder_mean", "track_a_encoder_steer", "track_a_joiner_mean", "track_a_joiner_steer"):
            calibrated["configs"][k] = prev_cal["configs"][k]
            if k in prev_cal.get("sweep_logs", {}):
                calibrated["sweep_logs"][k] = prev_cal["sweep_logs"][k]
        print(f"[{model_tag}] Reused Track A Probing calibration from {base_cal_path}")
        model_b, sp, audit_cfg = load_backbone_model(
            model_tag=model_tag,
            track="track_b",
            checkpoint=track_b_checkpoint,
            device=dev,
        )
        fbank = get_fbank_extractor(dev)
    else:
        # Track A Calibration
        model_a, sp, audit_cfg = load_backbone_model(model_tag=model_tag, track="track_a", device=dev)
        fbank = get_fbank_extractor(dev)
        scores_a = torch.load(str(probe_root / "track_a/neuron_scores.pt"), map_location="cpu", weights_only=False)
        cache_a: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        base_a = evaluate_with_intervention(
            model_a, fbank, probing_rows, sp, audit_cfg, dev, None, cache_a, wav_cache, measure_drift=False
        )
        calibrated["probing_baselines"]["track_a"] = base_a
        print(f"[{model_tag}] Calibrate Track A Baseline:", json.dumps(base_a))

        best_enc_a = _pick_best_layer(scores_a, "encoder.")
        joiner_a = "joiner.hook_base_tanh"

        calibrated["configs"]["track_a_encoder_mean"], _ = _sweep(
            model_a,
            cache_a,
            scores_a,
            [{"track": "track_a", "module_name": best_enc_a, "mode": "mean_ablation", "k": k} for k in (4, 16, 64)],
            base_a,
            "track_a_encoder_mean",
        )
        calibrated["configs"]["track_a_encoder_steer"], _ = _sweep(
            model_a,
            cache_a,
            scores_a,
            [{"track": "track_a", "module_name": best_enc_a, "mode": "steering", "k": None, "alpha": a} for a in alphas],
            base_a,
            "track_a_encoder_steer",
        )
        calibrated["configs"]["track_a_joiner_mean"], _ = _sweep(
            model_a,
            cache_a,
            scores_a,
            [{"track": "track_a", "module_name": joiner_a, "mode": "mean_ablation", "k": k} for k in k_values],
            base_a,
            "track_a_joiner_mean",
        )
        calibrated["configs"]["track_a_joiner_steer"], _ = _sweep(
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
        model_b, sp, audit_cfg = load_backbone_model(
            model_tag=model_tag,
            track="track_b",
            checkpoint=track_b_checkpoint,
            device=dev,
        )

    track_b_scores_dir = f"track_b{suffix}" if suffix else "track_b"
    scores_b = torch.load(
        str(probe_root / f"{track_b_scores_dir}/neuron_scores.pt"), map_location="cpu", weights_only=False
    )
    cache_b: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    base_b = evaluate_with_intervention(
        model_b, fbank, probing_rows, sp, audit_cfg, dev, None, cache_b, wav_cache, measure_drift=False
    )
    calibrated["probing_baselines"]["track_b"] = base_b
    print(f"[{model_tag}] Calibrate Track B Baseline:", json.dumps(base_b))

    best_mlp_b = _pick_best_layer(scores_b, "joiner.mlp_blocks.")
    other_mlp_b = [k for k in scores_b["layers"] if k.startswith("joiner.mlp_blocks.") and k != best_mlp_b]
    best_enc_b = _pick_best_layer(scores_b, "encoder.")

    b_mode_results: List[Tuple[float, str, Dict[str, Any]]] = []
    for tag_name, cands in [
        (
            "track_b_zero",
            [{"track": "track_b", "module_name": best_mlp_b, "mode": "zero_ablation", "k": k} for k in k_values]
            + [{"track": "track_b", "module_name": m, "mode": "zero_ablation", "k": k} for m in other_mlp_b for k in (16, 64)],
        ),
        (
            "track_b_mean",
            [{"track": "track_b", "module_name": best_mlp_b, "mode": "mean_ablation", "k": k} for k in k_values]
            + [{"track": "track_b", "module_name": m, "mode": "mean_ablation", "k": k} for m in other_mlp_b for k in (16, 64)],
        ),
        (
            "track_b_steer",
            [
                {"track": "track_b", "module_name": best_mlp_b, "mode": "steering", "k": k, "alpha": a}
                for k in (None, 32, 64)
                for a in alphas
            ]
            + [
                {"track": "track_b", "module_name": m, "mode": "steering", "k": None, "alpha": a}
                for m in other_mlp_b
                for a in (0.5, 1.0)
            ],
        ),
    ]:
        best_e, best_o = _sweep(model_b, cache_b, scores_b, cands, base_b, tag_name)
        calibrated["configs"][tag_name] = best_e
        b_mode_results.append((best_o, tag_name, best_e))

    gate_threshs = scores_b.get("candidate_gate_thresholds", [0.6, 0.8, 1.0])
    best_steer = calibrated["configs"]["track_b_steer"]
    best_e_gate, best_o_gate = _sweep(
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
    calibrated["configs"]["track_b_conditional_gate"] = best_e_gate
    b_mode_results.append((best_o_gate, "track_b_conditional_gate", best_e_gate))

    best_e_ap, best_o_ap = _sweep(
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
    calibrated["configs"]["track_b_accent_protected"] = best_e_ap
    b_mode_results.append((best_o_ap, "track_b_accent_protected", best_e_ap))

    # Best overall DeepJoinerMLP config + best Top-K config (with explicit integer K for Random-K comparison)
    b_mode_results.sort(key=lambda x: x[0])
    calibrated["configs"]["track_b_best_joiner"] = b_mode_results[0][2]
    topk_entries = [x for x in b_mode_results if x[2].get("k") is not None]
    if topk_entries:
        calibrated["configs"]["track_b_best_topk"] = topk_entries[0][2]
    else:
        # Pick best Top-K across log entries if overall winner had k=None
        calibrated["configs"]["track_b_best_topk"] = calibrated["configs"]["track_b_mean"]

    # WS4.1: Track B + Encoder Steering Only
    best_b_enc_steer, _ = _sweep(
        model_b,
        cache_b,
        scores_b,
        [{"track": "track_b", "module_name": best_enc_b, "mode": "steering", "k": None, "alpha": a} for a in alphas],
        base_b,
        "track_b_encoder_steer",
    )
    calibrated["configs"]["track_b_encoder_steer"] = best_b_enc_steer

    # WS4.2: Compact 3x3 Probing Grid for Track B + Joint (encode once per alpha_enc for speed)
    a_enc_star = float(best_b_enc_steer["alpha"])
    enc_alphas = sorted({round(max(0.1, a_enc_star * m), 3) for m in (0.5, 1.0, 1.5)})
    j_star = calibrated["configs"]["track_b_best_joiner"]
    j_cands: List[Dict[str, Any]] = []
    if j_star.get("mode") in ("steering", "conditional_gate"):
        a_j_star = float(j_star.get("alpha", 1.0))
        for m in (0.5, 1.0, 1.5):
            e_copy = dict(j_star)
            e_copy["alpha"] = round(max(0.1, a_j_star * m), 3)
            j_cands.append(e_copy)
    else:
        k_j_star = int(j_star.get("k") or 32)
        for kv in sorted({max(4, k_j_star // 2), k_j_star, min(k_values[-1], k_j_star * 2)}):
            e_copy = dict(j_star)
            e_copy["k"] = int(kv)
            j_cands.append(e_copy)

    best_joint_entry = None
    best_joint_obj = float("inf")
    best_joint_met = None
    joint_logs = []
    for ae in enc_alphas:
        enc_site = {
            "track": "track_b",
            "module_name": best_enc_b,
            "mode": "steering",
            "k": None,
            "alpha": float(ae),
        }
        enc_spec = build_spec_from_config(enc_site, scores_b, lock_blank_logit=False, blank_id=int(audit_cfg["blank_id"]))
        steered_enc, _ = encode_rows_batched(
            model_b,
            fbank,
            probing_rows,
            dev,
            enc_interventions=[enc_spec],
            cached_wavs=wav_cache,
            blank_id=int(audit_cfg["blank_id"]),
        )
        for jc in j_cands:
            entry = {"track": "track_b", "mode": "joint", "sites": [enc_site, jc]}
            specs = build_specs_from_entry(entry, scores_b, lock_blank_logit=False, blank_id=int(audit_cfg["blank_id"]))
            met = evaluate_with_intervention(
                model_b,
                fbank,
                probing_rows,
                sp,
                audit_cfg,
                dev,
                specs,
                cache_b,
                wav_cache,
                measure_drift=False,
                precomputed_enc_items=steered_enc,
            )
            obj = _calibration_objective(met, base_b)
            joint_logs.append({"entry": entry, "obj": round(obj, 3), "metrics": met})
            if obj < best_joint_obj:
                best_joint_obj = obj
                best_joint_entry = entry
                best_joint_met = met
        del steered_enc
    calibrated["sweep_logs"]["track_b_joint"] = joint_logs
    calibrated["configs"]["track_b_joint"] = best_joint_entry
    print(
        f"[{model_tag}] Best track_b_joint: obj={best_joint_obj:.3f} | "
        f"CS_EN={best_joint_met['CS_EN_WER']:.2f}% WER={best_joint_met['Overall_WER']:.2f}% "
        f"VI={best_joint_met['VI_Accent_Macro_WER']:.2f}%"
    )

    # Calibrate lock_blank_logit in (False, True) strictly on Probing Set for best DeepJoinerMLP config
    lock_results = []
    for lb in (False, True):
        sp_lb = build_specs_from_entry(
            calibrated["configs"]["track_b_best_joiner"],
            scores_b,
            lock_blank_logit=lb,
            blank_id=int(audit_cfg["blank_id"]),
        )
        met_lb = evaluate_with_intervention(
            model_b, fbank, probing_rows, sp, audit_cfg, dev, sp_lb, cache_b, wav_cache, measure_drift=False
        )
        lock_results.append((_calibration_objective(met_lb, base_b), lb, met_lb))
    lock_results.sort(key=lambda x: x[0])
    calibrated["best_lock_blank_logit"] = bool(lock_results[0][1])
    calibrated["sweep_logs"]["track_b_best_lock"] = [
        {"lock_blank_logit": lb, "obj": round(o, 3), "metrics": m} for o, lb, m in lock_results
    ]
    print(f"[{model_tag}] Calibrated best_lock_blank_logit={calibrated['best_lock_blank_logit']} on Probing Set")

    out_path = probe_root / f"calibrated_configs{suffix}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(calibrated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{model_tag}] Saved calibrated configs -> {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--model-tag", choices=["vietnote78", "gipformer15"], default="vietnote78")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--track-b-ckpt", type=Path, default=None)
    parser.add_argument("--run-tag", type=str, default="")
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
        calibrate_on_probing_set(
            args.model_tag, cfg, args.track_b_ckpt, device=args.device, run_tag=args.run_tag
        )
        return

    p_cfg = cfg["probing"]
    probe_root = REPO_ROOT / p_cfg["output_dir"] / args.model_tag
    rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / f"{args.split}.jsonl")
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    ckpt = None if args.track == "track_a" else (
        args.track_b_ckpt or (REPO_ROOT / cfg["training"]["output_dir"] / args.model_tag / "checkpoints/deep_joiner_best.pt")
    )
    model, sp, audit_cfg = load_backbone_model(
        model_tag=args.model_tag,
        track=args.track,
        checkpoint=ckpt,
        device=dev,
    )
    fbank = get_fbank_extractor(dev)
    scores = torch.load(
        str(probe_root / f"{args.track}/neuron_scores.pt"),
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
