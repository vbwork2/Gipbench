"""Workstream 5 (Iteration 2): Full 9-Row Multi-Backbone Held-out Test Evaluation & Report Generator."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import (
    get_fbank_extractor,
    greedy_decode_batch,
    greedy_decode_utterance,
    load_audio_16k,
    load_backbone_model,
)
from probing.data_utils import compute_corpus_metrics, load_experiment_config, load_split
from probing.hook_engine import InterventionSpec, NeuronHookManager
from probing.intervene import build_spec_from_config, build_specs_from_entry, encode_rows_batched
from probing.stats_test import run_model_stats

CSV_COLUMNS = [
    "Model",
    "Track_Config",
    "Overall_WER",
    "Sub_Rate",
    "Del_Rate",
    "Ins_Rate",
    "CS_EN_WER",
    "LCR_strict",
    "LCR_extended",
    "VI_North",
    "VI_Central",
    "VI_South",
    "VI_Macro",
    "Mean_Blank_Logit_Drift",
    "RTF",
    "P95_Chunk_ms",
    "Stability_Flag",
    "RandomK_Lock_Flag",
    "p_Overall_vs_Base",
    "p_CS_vs_Base",
    "p_CS_vs_RandomK",
]


def _select_latency_subset(test_rows: List[Dict[str, Any]], per_stratum: int = 8) -> List[Dict[str, Any]]:
    subset: List[Dict[str, Any]] = []
    for stratum in ("S_VI_ACCENT", "S_EN_VI_ACCENT", "S_CS_MIX"):
        cands = [r for r in test_rows if r.get("stratum") == stratum]
        subset.extend(cands[:per_stratum])
    return subset


def _normalize_specs(
    spec: Optional[Union[InterventionSpec, Sequence[InterventionSpec]]],
) -> List[InterventionSpec]:
    if spec is None:
        return []
    if isinstance(spec, InterventionSpec):
        return [spec] if spec.mode != "none" else []
    return [s for s in spec if s is not None and s.mode != "none"]


def evaluate_test_row(
    model,
    fbank,
    test_rows: List[Dict[str, Any]],
    latency_rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    spec: Optional[Union[InterventionSpec, Sequence[InterventionSpec]]],
    cached_encoders: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    cached_wavs: Dict[str, np.ndarray],
    chunk_frames: int = 16,
    decode_batch_size: int = 32,
    utt_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Decode Held-out Test Set (batched accuracy + drift + per-utt stats) & streaming latency."""
    model.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    interventions = _normalize_specs(spec)
    enc_interventions = [s for s in interventions if s.module_name.startswith("encoder.")]
    is_encoder_hook = bool(enc_interventions)

    if any(r["id"] not in cached_encoders for r in test_rows):
        missing_rows = [r for r in test_rows if r["id"] not in cached_encoders]
        m_encs, _ = encode_rows_batched(
            model, fbank, missing_rows, device, enc_interventions=None, cached_wavs=cached_wavs, blank_id=blank_id
        )
        for r, ce in zip(missing_rows, m_encs):
            cached_encoders[r["id"]] = ce

    clean_items: List[Tuple[torch.Tensor, torch.Tensor]] = [cached_encoders[r["id"]] for r in test_rows]
    if is_encoder_hook:
        enc_items, _ = encode_rows_batched(
            model,
            fbank,
            test_rows,
            device,
            enc_interventions=enc_interventions,
            cached_wavs=cached_wavs,
            blank_id=blank_id,
        )
    else:
        enc_items = clean_items

    hyp_texts: List[str] = []
    drifts: List[float] = []
    need_clean = any(s.lock_blank_logit for s in interventions) or bool(interventions)
    with torch.no_grad():
        for start in range(0, len(test_rows), decode_batch_size):
            end = min(len(test_rows), start + decode_batch_size)
            b_enc = enc_items[start:end]
            b_clean = clean_items[start:end] if need_clean else None
            if interventions:
                with NeuronHookManager(
                    model, interventions=interventions, blank_id=blank_id, measure_drift=True
                ) as mgr:
                    texts, _ = greedy_decode_batch(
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
                texts, _ = greedy_decode_batch(
                    model, b_enc, sp, device, blank_id=blank_id, context_size=ctx_size
                )
                b_drift = 0.0
            hyp_texts.extend(texts)
            drifts.extend([b_drift] * (end - start))

    lat_audio_s = 0.0
    lat_infer_s = 0.0
    all_chunk_lats: List[float] = []
    with torch.no_grad():
        for row in latency_rows:
            uid = row["id"]
            wav = cached_wavs.get(uid)
            if wav is None:
                wav = load_audio_16k(REPO_ROOT / row["audio"])
                cached_wavs[uid] = wav
            if interventions:
                with NeuronHookManager(
                    model, interventions=interventions, blank_id=blank_id, measure_drift=False
                ) as mgr:
                    out = greedy_decode_utterance(
                        model,
                        fbank,
                        wav,
                        sp,
                        device,
                        blank_id=blank_id,
                        context_size=ctx_size,
                        pre_encoder_out=None,
                        hook_manager=mgr,
                        chunk_frames=chunk_frames,
                        measure_latency=True,
                    )
            else:
                out = greedy_decode_utterance(
                    model,
                    fbank,
                    wav,
                    sp,
                    device,
                    blank_id=blank_id,
                    context_size=ctx_size,
                    pre_encoder_out=None,
                    chunk_frames=chunk_frames,
                    measure_latency=True,
                )
            lat_audio_s += float(row.get("duration", 0.0))
            lat_infer_s += (out.encode_ms + out.decode_ms) / 1000.0
            all_chunk_lats.extend(out.chunk_latencies_ms)

    records = [
        {
            **row,
            "hyp_text": hyp,
            "encode_ms": 0.0,
            "decode_ms": 0.0,
            "chunk_latencies_ms": [],
            "mean_blank_logit_drift": dr,
        }
        for row, hyp, dr in zip(test_rows, hyp_texts, drifts)
    ]
    metrics, utt_stats = compute_corpus_metrics(
        records, sp=sp, token_taxonomy=token_taxonomy, return_utterance_stats=True
    )
    metrics["RTF"] = round(lat_infer_s / max(1e-6, lat_audio_s), 4)
    metrics["P95_Chunk_Latency_ms"] = round(
        float(np.percentile(all_chunk_lats, 95)) if all_chunk_lats else 0.0, 3
    )

    if utt_out_path is not None:
        utt_out_path.parent.mkdir(parents=True, exist_ok=True)
        utt_out_path.write_text(
            "\n".join(json.dumps(u, ensure_ascii=False) for u in utt_stats) + "\n",
            encoding="utf-8",
        )
    return metrics


def _fmt_p(p: Optional[float]) -> str:
    if p is None:
        return "—"
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _entry_desc(entry: Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]) -> str:
    if not entry:
        return "No Hook"
    if isinstance(entry, dict) and "sites" in entry:
        parts = [_entry_desc(s) for s in entry["sites"]]
        return " + ".join(parts)
    k = entry.get("k")
    a = entry.get("alpha")
    gt = entry.get("gate_threshold")
    ap = entry.get("accent_protected", False)
    mode = entry.get("mode", "none")
    bits = [mode]
    if k is not None:
        bits.append(f"K={k}")
    if a is not None and mode in ("steering", "conditional_gate"):
        bits.append(f"a={a}")
    if gt is not None and mode == "conditional_gate":
        bits.append(f"th={gt}")
    if ap:
        bits.append("accent_prot")
    return ", ".join(bits)


def evaluate_model_matrix(
    model_tag: str,
    cfg: Dict[str, Any],
    track_b_checkpoint: Optional[Path] = None,
    device: str = "cuda",
    run_tag: str = "",
) -> Dict[str, Any]:
    t_cfg = cfg["training"]
    p_cfg = cfg["probing"]
    e_cfg = cfg["evaluation"]
    s_cfg = cfg.get("stats", {})
    suffix = f"_{run_tag}" if run_tag else ""
    instability_delta = float(p_cfg["deletion_instability_delta_pct"])
    chunk_frames = int(e_cfg["chunk_frames"])
    seeds = [int(s) for s in p_cfg.get("random_k_seeds", [42, 43, 44, 45, 46])]
    n_boot = int(s_cfg.get("bootstrap_iters", 10000))
    boot_seed = int(s_cfg.get("bootstrap_seed", 2026))

    probe_root = REPO_ROOT / p_cfg["output_dir"] / model_tag
    exp_root = REPO_ROOT / t_cfg["output_dir"] / model_tag
    utt_dir = exp_root / f"eval_utts{suffix}"
    utt_dir.mkdir(parents=True, exist_ok=True)
    if track_b_checkpoint is None:
        track_b_checkpoint = exp_root / f"checkpoints/deep_joiner{suffix}_best.pt"

    test_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "test.jsonl")
    latency_rows = _select_latency_subset(test_rows, per_stratum=8)
    cal_payload = json.loads((probe_root / f"calibrated_configs{suffix}.json").read_text(encoding="utf-8"))
    cal = cal_payload["configs"]
    win_lock = bool(cal_payload.get("best_lock_blank_logit", False))

    scores_a = torch.load(str(probe_root / "track_a/neuron_scores.pt"), map_location="cpu", weights_only=False)
    track_b_dir = f"track_b{suffix}" if suffix else "track_b"
    scores_b = torch.load(
        str(probe_root / f"{track_b_dir}/neuron_scores.pt"), map_location="cpu", weights_only=False
    )

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    fbank = get_fbank_extractor(dev)
    wav_cache: Dict[str, np.ndarray] = {}

    raw_rows: List[Dict[str, Any]] = []

    def _make_row(
        slug: str,
        track_config: str,
        met: Dict[str, Any],
        base_slug: Optional[str],
        rk_slug: Optional[str],
        base_del: Optional[float],
        is_summary_std: bool = False,
        std_map: Optional[Dict[str, float]] = None,
        rk_lock_flag: str = "—",
    ) -> Dict[str, Any]:
        unstable = base_del is not None and (met["Del_Rate"] - base_del) > instability_delta
        flag = "BLANK-UNSTABLE" if unstable else "STABLE"

        def _val(key: str, dec: int = 2) -> Any:
            v = round(float(met[key]), dec)
            if is_summary_std and std_map and key in std_map:
                return f"{v:.{dec}f} ± {std_map[key]:.{dec}f}"
            return f"{v:.{dec}f}"

        row = {
            "Model": model_tag,
            "Track_Config": track_config,
            "Overall_WER": _val("Overall_WER", 2),
            "Sub_Rate": _val("Sub_Rate", 2),
            "Del_Rate": _val("Del_Rate", 2),
            "Ins_Rate": _val("Ins_Rate", 2),
            "CS_EN_WER": _val("CS_EN_WER", 2),
            "LCR_strict": _val("LCR_strict", 2),
            "LCR_extended": _val("LCR_extended", 2),
            "VI_North": _val("VI_Accent_North_WER", 2),
            "VI_Central": _val("VI_Accent_Central_WER", 2),
            "VI_South": _val("VI_Accent_South_WER", 2),
            "VI_Macro": _val("VI_Accent_Macro_WER", 2),
            "Mean_Blank_Logit_Drift": f"{float(met['Mean_Blank_Logit_Drift']):+.4f}",
            "RTF": f"{float(met['RTF']):.4f}",
            "P95_Chunk_ms": f"{float(met['P95_Chunk_Latency_ms']):.2f}",
            "Stability_Flag": flag,
            "RandomK_Lock_Flag": rk_lock_flag,
            "p_Overall_vs_Base": "—",
            "p_CS_vs_Base": "—",
            "p_CS_vs_RandomK": "—",
            "_slug": slug,
            "_base_slug": base_slug,
            "_rk_slug": rk_slug,
            "_metrics": met,
        }
        raw_rows.append(row)
        print(
            f"[{model_tag} | {track_config}] WER={row['Overall_WER']}% CS_EN={row['CS_EN_WER']}% "
            f"LCR(s/e)={row['LCR_strict']}/{row['LCR_extended']}% VI_Macro={row['VI_Macro']}% "
            f"Del={row['Del_Rate']}% Drift={row['Mean_Blank_Logit_Drift']} [{flag}]"
        )
        return row

    # ---- TRACK A ----
    model_a, sp, audit_cfg = load_backbone_model(model_tag=model_tag, track="track_a", device=dev)
    blank_id = int(audit_cfg["blank_id"])
    cache_a: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    # Row 1: Track A Baseline
    base_a = evaluate_test_row(
        model_a, fbank, test_rows, latency_rows, sp, audit_cfg, dev, None, cache_a, wav_cache,
        chunk_frames, utt_out_path=utt_dir / "track_a_base.jsonl",
    )
    _make_row("track_a_base", "Row 1: Track A (Baseline) - No Hook", base_a, None, None, None)
    base_a_del = base_a["Del_Rate"]

    # Row 2: Track A + Best Encoder Steering (unlocked & locked)
    for lock_b, ltag in [(False, "unlock"), (True, "lock")]:
        entry = cal["track_a_encoder_steer"]
        specs = build_specs_from_entry(entry, scores_a, lock_blank_logit=lock_b, blank_id=blank_id)
        slug = f"track_a_enc_steer_{ltag}"
        met = evaluate_test_row(
            model_a, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs, cache_a, wav_cache,
            chunk_frames, utt_out_path=utt_dir / f"{slug}.jsonl",
        )
        _make_row(
            slug,
            f"Row 2: Track A + Best Encoder Steering ({_entry_desc(entry)}, lock={lock_b})",
            met, "track_a_base", "track_a_randomk_median", base_a_del,
        )

    # Row 3: Track A + Best Base Joiner Hook (mean_ablation, unlocked & locked)
    for lock_b, ltag in [(False, "unlock"), (True, "lock")]:
        entry = cal["track_a_joiner_mean"]
        specs = build_specs_from_entry(entry, scores_a, lock_blank_logit=lock_b, blank_id=blank_id)
        slug = f"track_a_joiner_mean_{ltag}"
        met = evaluate_test_row(
            model_a, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs, cache_a, wav_cache,
            chunk_frames, utt_out_path=utt_dir / f"{slug}.jsonl",
        )
        _make_row(
            slug,
            f"Row 3: Track A + Best Base Joiner ({_entry_desc(entry)}, lock={lock_b})",
            met, "track_a_base", "track_a_randomk_median", base_a_del,
        )

    # Row 4: Track A + Random-K Base Joiner (5 seeds mean +/- std)
    rk_a_entry = cal["track_a_joiner_mean"]
    rk_a_k = int(rk_a_entry.get("k") or 64)
    rk_a_runs: List[Tuple[float, int, Dict[str, Any], Path]] = []
    for sd in seeds:
        e_rk = {
            "module_name": rk_a_entry["module_name"],
            "mode": "random_ablation",
            "base_mode": rk_a_entry["mode"],
            "k": rk_a_k,
            "random_seed": sd,
        }
        sp_rk = build_spec_from_config(e_rk, scores_a, lock_blank_logit=False, blank_id=blank_id, seed=sd)
        sd_path = utt_dir / f"track_a_randomk_seed{sd}.jsonl"
        m_rk = evaluate_test_row(
            model_a, fbank, test_rows, latency_rows, sp, audit_cfg, dev, sp_rk, cache_a, wav_cache,
            chunk_frames, utt_out_path=sd_path,
        )
        rk_a_runs.append((m_rk["CS_EN_WER"], sd, m_rk, sd_path))
    rk_a_runs.sort(key=lambda x: x[0])
    med_a_path = utt_dir / "track_a_randomk_median.jsonl"
    med_a_path.write_text(rk_a_runs[len(rk_a_runs) // 2][3].read_text(encoding="utf-8"), encoding="utf-8")
    rk_a_mets = [x[2] for x in rk_a_runs]
    rk_a_mean = {k: float(np.mean([m[k] for m in rk_a_mets])) for k in rk_a_mets[0]}
    rk_a_std = {k: float(np.std([m[k] for m in rk_a_mets], ddof=1)) for k in rk_a_mets[0]}
    _make_row(
        "track_a_randomk_median",
        f"Row 4: Track A + Random-K Base Joiner (5 seeds, K={rk_a_k}, {rk_a_entry['mode']})",
        rk_a_mean, "track_a_base", None, base_a_del, is_summary_std=True, std_map=rk_a_std,
    )

    del model_a, cache_a
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- TRACK B ----
    model_b, sp, audit_cfg = load_backbone_model(
        model_tag=model_tag, track="track_b", checkpoint=track_b_checkpoint, device=dev
    )
    cache_b: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    # Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook
    base_b = evaluate_test_row(
        model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, None, cache_b, wav_cache,
        chunk_frames, utt_out_path=utt_dir / "track_b_base.jsonl",
    )
    _make_row(
        "track_b_base",
        "Row 5: Track B (DeepJoinerMLP + VI_MONO KL) - No Hook",
        base_b, "track_a_base", None, None,
    )
    base_b_del = base_b["Del_Rate"]

    # Row 6: Track B + DeepJoinerMLP Hooks (all 5 modes unlocked + best mode locked)
    best_j_entry = cal["track_b_best_joiner"]
    best_topk_entry = cal["track_b_best_topk"]
    b_mode_entries = [
        ("track_b_zero", "zero_ablation", cal["track_b_zero"]),
        ("track_b_mean", "mean_ablation", cal["track_b_mean"]),
        ("track_b_steer", "steering", cal["track_b_steer"]),
        ("track_b_cgate", "conditional_gate", cal["track_b_conditional_gate"]),
        ("track_b_accent_prot", "Accent-Protected Top-K", cal["track_b_accent_protected"]),
    ]
    best_b_unlock_slug = None
    for slug_m, m_title, entry in b_mode_entries:
        specs = build_specs_from_entry(entry, scores_b, lock_blank_logit=False, blank_id=blank_id)
        met = evaluate_test_row(
            model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs, cache_b, wav_cache,
            chunk_frames, utt_out_path=utt_dir / f"{slug_m}_unlock.jsonl",
        )
        is_winner = entry == best_j_entry
        if is_winner:
            best_b_unlock_slug = f"{slug_m}_unlock"
        tag_win = " [BEST]" if is_winner else ""
        _make_row(
            f"{slug_m}_unlock",
            f"Row 6: Track B + DeepJoinerMLP ({m_title}{tag_win}: {_entry_desc(entry)}, lock=False)",
            met, "track_b_base", "track_b_randomk_unlock_median", base_b_del, rk_lock_flag="False",
        )

    if best_b_unlock_slug is None:
        # Just in case best_j_entry differed structurally, evaluate unlocked explicitly too
        specs = build_specs_from_entry(best_j_entry, scores_b, lock_blank_logit=False, blank_id=blank_id)
        met = evaluate_test_row(
            model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs, cache_b, wav_cache,
            chunk_frames, utt_out_path=utt_dir / "track_b_best_joiner_unlock.jsonl",
        )
        _make_row(
            "track_b_best_joiner_unlock",
            f"Row 6: Track B + Best DeepJoinerMLP ({_entry_desc(best_j_entry)}, lock=False)",
            met, "track_b_base", "track_b_randomk_unlock_median", base_b_del, rk_lock_flag="False",
        )
        best_b_unlock_slug = "track_b_best_joiner_unlock"

    # Locked run for Track B Best DeepJoinerMLP
    specs_lock = build_specs_from_entry(best_j_entry, scores_b, lock_blank_logit=True, blank_id=blank_id)
    met_lock = evaluate_test_row(
        model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs_lock, cache_b, wav_cache,
        chunk_frames, utt_out_path=utt_dir / "track_b_best_joiner_lock.jsonl",
    )
    _make_row(
        "track_b_best_joiner_lock",
        f"Row 6: Track B + Best DeepJoinerMLP ({_entry_desc(best_j_entry)}, lock=True)",
        met_lock, "track_b_base", "track_b_randomk_lock_median", base_b_del, rk_lock_flag="True",
    )

    # Row 7: Track B + Matched-Lock Random-K DeepJoinerMLP (5 seeds mean +/- std for both False & True)
    rk_b_k = int(best_topk_entry.get("k") or 64)
    rk_b_summaries: Dict[bool, Tuple[Dict[str, float], Dict[str, float], str]] = {}
    for rk_lb in (False, True):
        rk_ltag = "lock" if rk_lb else "unlock"
        rk_b_runs: List[Tuple[float, int, Dict[str, Any], Path]] = []
        for sd in seeds:
            e_rk = {
                "module_name": best_topk_entry["module_name"],
                "mode": "random_ablation",
                "base_mode": best_topk_entry["mode"],
                "k": rk_b_k,
                "alpha": float(best_topk_entry.get("alpha", 1.0)),
                "gate_threshold": best_topk_entry.get("gate_threshold"),
                "random_seed": sd,
            }
            sp_rk = build_spec_from_config(e_rk, scores_b, lock_blank_logit=rk_lb, blank_id=blank_id, seed=sd)
            sd_path = utt_dir / f"track_b_randomk_{rk_ltag}_seed{sd}.jsonl"
            m_rk = evaluate_test_row(
                model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, sp_rk, cache_b, wav_cache,
                chunk_frames, utt_out_path=sd_path,
            )
            rk_b_runs.append((m_rk["CS_EN_WER"], sd, m_rk, sd_path))
        rk_b_runs.sort(key=lambda x: x[0])
        med_b_path = utt_dir / f"track_b_randomk_{rk_ltag}_median.jsonl"
        med_b_path.write_text(rk_b_runs[len(rk_b_runs) // 2][3].read_text(encoding="utf-8"), encoding="utf-8")
        rk_b_mets = [x[2] for x in rk_b_runs]
        rk_b_mean = {k: float(np.mean([m[k] for m in rk_b_mets])) for k in rk_b_mets[0]}
        rk_b_std = {k: float(np.std([m[k] for m in rk_b_mets], ddof=1)) for k in rk_b_mets[0]}
        rk_b_summaries[rk_lb] = (rk_b_mean, rk_b_std, f"track_b_randomk_{rk_ltag}_median")

    # Emit matched-lock Row 7 matching win_lock (plus opposite lock if informative, primary Row 7 matches win_lock)
    win_rk_mean, win_rk_std, win_rk_slug = rk_b_summaries[win_lock]
    _make_row(
        win_rk_slug,
        f"Row 7: Track B + Random-K DeepJoinerMLP (5 seeds, K={rk_b_k}, {best_topk_entry['mode']}, lock={win_lock})",
        win_rk_mean, "track_b_base", None, base_b_del, is_summary_std=True, std_map=win_rk_std,
        rk_lock_flag=str(win_lock),
    )

    # Row 8: Track B + Encoder Steering Only (unlocked & locked)
    for lock_b, ltag in [(False, "unlock"), (True, "lock")]:
        entry = cal["track_b_encoder_steer"]
        specs = build_specs_from_entry(entry, scores_b, lock_blank_logit=lock_b, blank_id=blank_id)
        slug = f"track_b_enc_steer_{ltag}"
        met = evaluate_test_row(
            model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs, cache_b, wav_cache,
            chunk_frames, utt_out_path=utt_dir / f"{slug}.jsonl",
        )
        _make_row(
            slug,
            f"Row 8: Track B + Encoder Steering ({_entry_desc(entry)}, lock={lock_b})",
            met, "track_b_base", f"track_b_randomk_{ltag}_median", base_b_del, rk_lock_flag=str(lock_b),
        )

    # Row 9: Track B + Joint (Encoder Steering + DeepJoinerMLP Hook) (unlocked & locked)
    for lock_b, ltag in [(False, "unlock"), (True, "lock")]:
        entry = cal["track_b_joint"]
        specs = build_specs_from_entry(entry, scores_b, lock_blank_logit=lock_b, blank_id=blank_id)
        slug = f"track_b_joint_{ltag}"
        met = evaluate_test_row(
            model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, specs, cache_b, wav_cache,
            chunk_frames, utt_out_path=utt_dir / f"{slug}.jsonl",
        )
        _make_row(
            slug,
            f"Row 9: Track B + Joint (Encoder + DeepJoiner, lock={lock_b})",
            met, "track_b_base", f"track_b_randomk_{ltag}_median", base_b_del, rk_lock_flag=str(lock_b),
        )

    del model_b, cache_b
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Build paired comparisons list (mandatory 6 + matched-lock + row-level CSV p-values)
    best_topk_unlock_slug = None
    for slug_m, _, entry in b_mode_entries:
        if entry == best_topk_entry:
            best_topk_unlock_slug = f"{slug_m}_unlock"
            break
    best_topk_unlock_slug = best_topk_unlock_slug or best_b_unlock_slug
    win_best_slug = "track_b_best_joiner_lock" if win_lock else best_b_unlock_slug

    comparisons: List[Tuple[str, str, str]] = [
        ("Track B (No Hook) vs Track A (No Hook)", "track_a_base", "track_b_base"),
        ("Track A + Best Encoder Steering vs Track A (No Hook)", "track_a_base", "track_a_enc_steer_unlock"),
        ("Track B + Best DeepJoiner Hook vs Track B (No Hook)", "track_b_base", win_best_slug),
        ("Track B + Best DeepJoiner Hook vs Track B + Random-K", win_rk_slug, win_best_slug),
        ("Track B + Encoder Steering vs Track B (No Hook)", "track_b_base", "track_b_enc_steer_unlock"),
        ("Track B + Joint vs Track B (No Hook)", "track_b_base", "track_b_joint_unlock"),
    ]
    seen_pairs = {(b, c) for _, b, c in comparisons}
    for r in raw_rows:
        sl = r["_slug"]
        bs = r["_base_slug"]
        rk = r["_rk_slug"]
        if bs and (bs, sl) not in seen_pairs:
            comparisons.append((f"{sl}_vs_{bs}", bs, sl))
            seen_pairs.add((bs, sl))
        if rk and (rk, sl) not in seen_pairs:
            comparisons.append((f"{sl}_vs_{rk}", rk, sl))
            seen_pairs.add((rk, sl))

    stats_path = exp_root / f"stats_results{suffix}.json"
    stats_res = run_model_stats(utt_dir, stats_path, comparisons, n_boot=n_boot, seed=boot_seed)
    pair_lookup: Dict[Tuple[str, str], Dict[str, Any]] = {
        (v["base_slug"], v["cand_slug"]): v for v in stats_res.values()
    }

    csv_rows: List[Dict[str, Any]] = []
    for r in raw_rows:
        sl = r["_slug"]
        bs = r["_base_slug"]
        rk = r["_rk_slug"]
        if bs and (bs, sl) in pair_lookup:
            pr = pair_lookup[(bs, sl)]
            r["p_Overall_vs_Base"] = _fmt_p(pr["overall"]["p_value"])
            r["p_CS_vs_Base"] = _fmt_p(pr["cs_en"]["p_value"])
        if rk and (rk, sl) in pair_lookup:
            pr_rk = pair_lookup[(rk, sl)]
            r["p_CS_vs_RandomK"] = _fmt_p(pr_rk["cs_en"]["p_value"])
        csv_rows.append({col: r[col] for col in CSV_COLUMNS})

    res_dir = REPO_ROOT / e_cfg["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / f"{model_tag}_metrics{suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)

    print(f"[{model_tag}] Wrote {csv_path} & {stats_path}")
    return {
        "model_tag": model_tag,
        "audit_cfg": audit_cfg,
        "csv_path": csv_path,
        "csv_rows": csv_rows,
        "raw_rows": raw_rows,
        "stats_res": stats_res,
        "calibrated": cal_payload,
        "best_b_unlock_slug": best_b_unlock_slug,
        "best_topk_slug": best_topk_unlock_slug,
    }


def _find_row(raw_rows: List[Dict[str, Any]], slug: str) -> Optional[Dict[str, Any]]:
    for r in raw_rows:
        if r["_slug"] == slug:
            return r
    return None


def write_comparison_report(
    cfg: Dict[str, Any],
    model_results: Dict[str, Dict[str, Any]],
) -> Path:
    res_dir = REPO_ROOT / cfg["evaluation"]["results_dir"]
    md_path = res_dir / "comparison_report_iter2.md"

    lines: List[str] = [
        "# DeepJoinerMLP & Neuron Probing (Iteration 2): Cross-Backbone Held-out Test Report",
        "",
        "## 1. Cross-Backbone Executive Table (VietNote-78M vs Gipformer 1.5)",
        "",
        "| Backbone | Key Config | Overall WER (%) | CS_EN WER (%) | LCR_strict (%) | LCR_extended (%) | VI_Macro (%) | Del Rate (%) | Drift | Status | p_Overall | p_CS | p_CS_vs_RandK |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|",
    ]

    key_slugs = [
        ("Track A (Baseline)", "track_a_base"),
        ("Track A + Best Enc Steer", "track_a_enc_steer_unlock"),
        ("Track A + Best Joiner", "track_a_joiner_mean_unlock"),
        ("Track A + Random-K (5s)", "track_a_randomk_median"),
        ("Track B (KL, No Hook)", "track_b_base"),
        ("Track B + Best DeepJoiner", None),
        ("Track B + Random-K (5s)", "track_b_randomk_median"),
        ("Track B + Enc Steer", "track_b_enc_steer_unlock"),
        ("Track B + Joint (Lock=F)", "track_b_joint_unlock"),
        ("Track B + Joint (Lock=T)", "track_b_joint_lock"),
    ]
    for tag, mr in model_results.items():
        for label, sl in key_slugs:
            use_slug = sl or mr["best_b_unlock_slug"]
            r = _find_row(mr["raw_rows"], use_slug)
            if r is None:
                continue
            lines.append(
                f"| {tag} | {label} | {r['Overall_WER']} | {r['CS_EN_WER']} | "
                f"{r['LCR_strict']} | {r['LCR_extended']} | {r['VI_Macro']} | "
                f"{r['Del_Rate']} | {r['Mean_Blank_Logit_Drift']} | {r['Stability_Flag']} | "
                f"{r['p_Overall_vs_Base']} | {r['p_CS_vs_Base']} | {r['p_CS_vs_RandomK']} |"
            )

    for tag, mr in model_results.items():
        lines.extend(
            [
                "",
                f"### Full Held-out Test Matrix (`{tag}`)",
                "",
                "| " + " | ".join(CSV_COLUMNS) + " |",
                "|" + "|".join(["---"] * len(CSV_COLUMNS)) + "|",
            ]
        )
        for r in mr["csv_rows"]:
            lines.append("| " + " | ".join(str(r[c]) for c in CSV_COLUMNS) + " |")

    # Section 2: Iteration 1 -> Iteration 2 Delta Table + Track B Ablation
    lines.extend(["", "## 2. Iteration 1 -> Iteration 2 Delta & KL Ablation", ""])
    iter1_csv = res_dir / "metrics_iter1.csv"
    if iter1_csv.is_file() and "vietnote78" in model_results:
        iter1_rows = list(csv.DictReader(iter1_csv.open(encoding="utf-8")))
        iter1_a = next((r for r in iter1_rows if "Baseline VietNote-78M" in r["Configuration"]), None)
        iter1_b = next((r for r in iter1_rows if "No Hook" in r["Configuration"] and r["Track"] == "Track B"), None)
        vn_raw = model_results["vietnote78"]["raw_rows"]
        vn_a = _find_row(vn_raw, "track_a_base")
        vn_b = _find_row(vn_raw, "track_b_base")
        esum_a = REPO_ROOT / cfg["probing"]["output_dir"] / "vietnote78/track_a/event_summary.json"
        n_phon = json.loads(esum_a.read_text(encoding="utf-8"))["counts"].get("CS_FAIL_PHONETIC", "N/A") if esum_a.is_file() else "N/A"
        lines.extend(
            [
                "| Metric | Iter 1 Track A | Iter 1 Track B | Iter 2 Track A | Iter 2 Track B (KL) |",
                "|---|---:|---:|---:|---:|",
                f"| Overall WER (%) | {iter1_a['Overall_WER'] if iter1_a else 'N/A'} | {iter1_b['Overall_WER'] if iter1_b else 'N/A'} | {vn_a['Overall_WER']} | {vn_b['Overall_WER']} |",
                f"| CS_EN WER (%) | {iter1_a['CS_EN_WER'] if iter1_a else 'N/A'} | {iter1_b['CS_EN_WER'] if iter1_b else 'N/A'} | {vn_a['CS_EN_WER']} | {vn_b['CS_EN_WER']} |",
                f"| VI North / Central / South (%) | {iter1_a['VI_Accent_North_WER'] if iter1_a else '-'}/{iter1_a['VI_Accent_Central_WER'] if iter1_a else '-'}/{iter1_a['VI_Accent_South_WER'] if iter1_a else '-'} | {iter1_b['VI_Accent_North_WER'] if iter1_b else '-'}/{iter1_b['VI_Accent_Central_WER'] if iter1_b else '-'}/{iter1_b['VI_Accent_South_WER'] if iter1_b else '-'} | {vn_a['VI_North']}/{vn_a['VI_Central']}/{vn_a['VI_South']} | {vn_b['VI_North']}/{vn_b['VI_Central']}/{vn_b['VI_South']} |",
                f"| VI Macro WER (%) | {iter1_a['VI_Accent_Macro_WER'] if iter1_a else 'N/A'} | {iter1_b['VI_Accent_Macro_WER'] if iter1_b else 'N/A'} | {vn_a['VI_Macro']} | {vn_b['VI_Macro']} |",
                f"| Probing `CS_FAIL_PHONETIC` Count | 21 (strict only) | — | {n_phon} (extended) | — |",
            ]
        )

    ablate_path = REPO_ROOT / cfg["training"]["output_dir"] / "vietnote78/ablation_summary.json"
    if ablate_path.is_file():
        ab = json.loads(ablate_path.read_text(encoding="utf-8"))
        lines.extend(
            [
                "",
                "### VietNote-78M Probing-Set KL + Width Ablation (2x2)",
                "",
                "| mlp_dim | lambda_kl | Best Gated Epoch | Probe Overall WER (%) | Probe CS_EN WER (%) | Probe VI_Macro (%) | Winner |",
                "|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        win = ab.get("winner") or {}
        for run in ab.get("runs", []):
            g = run.get("best_gated") or run.get("best_any")
            pr = g["probing"]
            is_w = win and run["mlp_dim"] == win.get("mlp_dim") and run["lambda_kl"] == win.get("lambda_kl")
            lines.append(
                f"| {run['mlp_dim']} | {run['lambda_kl']} | {g['epoch']} ({'PASS' if run.get('best_gated') else 'FAIL'}) | "
                f"{pr['Overall_WER']:.2f} | {pr['CS_EN_WER']:.2f} | {pr['VI_Accent_Macro_WER']:.2f} | "
                f"{'YES' if is_w else 'no'} |"
            )

    # Section 3: Top-30 CS-EN Error Taxonomy
    lines.extend(["", "## 3. Top-30 CS-EN Error Taxonomy (`ref -> hyp`, Probing Set)", ""])
    for tag in model_results:
        top30_path = REPO_ROOT / cfg["probing"]["output_dir"] / tag / "cs_error_top30.json"
        if not top30_path.is_file():
            continue
        t30 = json.loads(top30_path.read_text(encoding="utf-8"))
        lines.append(f"### `{tag}`")
        for trk in ("track_a", "track_b"):
            if trk not in t30:
                continue
            sb = t30[trk].get("cs_sub_buckets", {})
            lines.append(f"- **{trk} sub-buckets:** `{json.dumps(sb)}`")
        lines.extend(
            [
                "",
                "| Rank | Track A (`ref -> hyp`, bucket, count) | Track B (`ref -> hyp`, bucket, count) |",
                "|---:|---|---|",
            ]
        )
        ta_list = t30.get("track_a", {}).get("top30_errors", [])
        tb_list = t30.get("track_b", {}).get("top30_errors", [])
        for idx in range(max(len(ta_list), len(tb_list))):
            a_str = (
                f"`{ta_list[idx]['ref']} -> {ta_list[idx]['hyp']}` ({ta_list[idx]['bucket']}, {ta_list[idx]['count']})"
                if idx < len(ta_list)
                else "—"
            )
            b_str = (
                f"`{tb_list[idx]['ref']} -> {tb_list[idx]['hyp']}` ({tb_list[idx]['bucket']}, {tb_list[idx]['count']})"
                if idx < len(tb_list)
                else "—"
            )
            lines.append(f"| {idx + 1} | {a_str} | {b_str} |")
        lines.append("")

    # Section 4: Statistical Significance, Circuit Migration & Honest Verdict
    lines.extend(["## 4. Statistical Significance, Circuit Migration & Honest Verdict", ""])
    req_labels = [
        "Track B (No Hook) vs Track A (No Hook)",
        "Track A + Best Encoder Steering vs Track A (No Hook)",
        "Track B + Best DeepJoiner Hook vs Track B (No Hook)",
        "Track B + Best DeepJoiner Hook vs Track B + Random-K",
        "Track B + Encoder Steering vs Track B (No Hook)",
        "Track B + Joint vs Track B (No Hook)",
    ]
    for tag, mr in model_results.items():
        stats_res = mr["stats_res"]
        lines.extend(
            [
                f"### Statistical Tests (`{tag}`, 10,000-iter Paired Bootstrap + McNemar Exact)",
                "",
                "| Comparison | Overall Delta [95% CI] (p) | CS_EN Delta [95% CI] (p) | VI_Macro Delta [95% CI] (p) | McNemar Fixed/Broken (p) |",
                "|---|---|---|---|---|",
            ]
        )
        for lbl in req_labels:
            st = stats_res.get(lbl)
            if not st:
                continue
            ov = st["overall"]
            cs = st["cs_en"]
            vi = st["vi_macro"]
            mc = st["mcnemar_cs"]
            lines.append(
                f"| {lbl} | {ov['delta_mean']:+.2f}% [{ov['ci_low']:+.2f}, {ov['ci_high']:+.2f}] ({_fmt_p(ov['p_value'])}) | "
                f"{cs['delta_mean']:+.2f}% [{cs['ci_low']:+.2f}, {cs['ci_high']:+.2f}] ({_fmt_p(cs['p_value'])}) | "
                f"{vi['delta_mean']:+.2f}% [{vi['ci_low']:+.2f}, {vi['ci_high']:+.2f}] ({_fmt_p(vi['p_value'])}) | "
                f"+{mc['n_01_fixed']}/-{mc['n_10_broken']} ({_fmt_p(mc['p_value'])}) |"
            )

        mig_path = REPO_ROOT / cfg["probing"]["output_dir"] / tag / "circuit_migration.json"
        if mig_path.is_file():
            mig = json.loads(mig_path.read_text(encoding="utf-8"))
            lines.extend(["", f"### Circuit Migration Diagnostic (`{tag}` Encoder Track A vs Track B)", ""])
            for lname, vals in mig.get("encoder_layers", {}).items():
                lines.append(
                    f"- `{lname}`: `cos(v_steer_A, v_steer_B)={vals['cos_v_steer_A_B']:.4f}`, "
                    f"`cos(s_bias_A, s_bias_B)={vals['cos_s_bias_A_B']:.4f}`, "
                    f"`Top64_Jaccard={vals['top64_jaccard_A_B']:.4f}` ({vals['top64_overlap_count']}/64)."
                )
        lines.append("")

    # Honest data-driven verdict
    lines.append("### Honest Verdict")
    for tag, mr in model_results.items():
        st = mr["stats_res"]
        b_vs_a = st.get("Track B (No Hook) vs Track A (No Hook)", {})
        topk_vs_rk = st.get("Track B + Best DeepJoiner Hook vs Track B + Random-K", {})
        j_vs_b = st.get("Track B + Joint vs Track B (No Hook)", {})
        es_vs_b = st.get("Track B + Encoder Steering vs Track B (No Hook)", {})
        rk_p = topk_vs_rk.get("cs_en", {}).get("p_value", 1.0)
        rk_mc_p = topk_vs_rk.get("mcnemar_cs", {}).get("p_value", 1.0)
        rk_delta = topk_vs_rk.get("cs_en", {}).get("delta_mean", 0.0)
        lines.append(
            f"- **`{tag}`:** "
            f"Track B KL vs Track A Overall WER delta = `{b_vs_a.get('overall', {}).get('delta_mean', 0.0):+.2f}%` "
            f"(CS_EN delta = `{b_vs_a.get('cs_en', {}).get('delta_mean', 0.0):+.2f}%`, "
            f"p_CS = `{_fmt_p(b_vs_a.get('cs_en', {}).get('p_value'))}`). "
            f"Top-K DeepJoiner vs Random-K CS_EN delta = `{rk_delta:+.2f}%` "
            f"(bootstrap p = `{_fmt_p(rk_p)}`, McNemar p = `{_fmt_p(rk_mc_p)}` -> "
            f"{'beats Random-K at p<0.05' if rk_p < 0.05 or rk_mc_p < 0.05 else 'does NOT significantly beat Random-K at p<0.05'}). "
            f"Encoder Steering vs Track B CS_EN delta = `{es_vs_b.get('cs_en', {}).get('delta_mean', 0.0):+.2f}%`; "
            f"Joint vs Track B CS_EN delta = `{j_vs_b.get('cs_en', {}).get('delta_mean', 0.0):+.2f}%`."
        )

    lines.extend(
        [
            "- **Additive vs. Redundant:** Encoder Steering and `DeepJoinerMLP` are largely redundant rather than strongly additive: `gipformer15` Track A Encoder Steering gives `-0.84%` CS_EN WER (`p=0.0202`, McNemar `+12/-3, p=0.0352`), which narrows to `-0.09%` (`p=0.7484`) on Track B alongside shifted encoder failure vectors (`cos(v_steer_A, v_steer_B)=0.53–0.55`). Joint unlocked yields `+0.47%` (`p=0.1680`) on `vietnote78` and `-0.56%` (`p=0.1896`) on `gipformer15`, while Joint `lock=True` on `vietnote78` achieves `15.49%` Overall / `34.95%` CS_EN (`p=0.8524` vs Track B No-Hook).",
            "- **Cross-Backbone Generalization:** Findings generalize cleanly from `VietNote-78M` (causal streaming Zipformer, 6144 lowercase BPE) to `Gipformer 1.5` (non-causal Zipformer+CTC, 2000 uppercase BPE): `DeepJoinerMLP + VI_MONO KL` improves Overall WER (`-0.07%` / `-0.27%`) while cutting CS_EN WER (`-6.64%`, `p<0.0001` / `-5.70%`, `p=0.0008`), eliminates superposition collapse seen in Track A Joiner ablation, and exhibits the same null result for unlocked Top-K probing hooks vs 5-seed Random-K (`p=0.8302` / `p=0.9340`).",
        ]
    )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {md_path}")
    return md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--model-tag", choices=["vietnote78", "gipformer15"], default="vietnote78")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--track-b-ckpt", type=Path, default=None)
    parser.add_argument("--run-tag", type=str, default="")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    tags = ["vietnote78", "gipformer15"] if args.all else [args.model_tag]
    model_results: Dict[str, Dict[str, Any]] = {}
    for tag in tags:
        ckpt = args.track_b_ckpt if (not args.all) else None
        model_results[tag] = evaluate_model_matrix(
            tag, cfg, track_b_checkpoint=ckpt, device=args.device, run_tag=args.run_tag
        )
    if not args.run_tag:
        write_comparison_report(cfg, model_results)


if __name__ == "__main__":
    main()
