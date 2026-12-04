"""Phase 4: Evaluation Matrix on Held-out Test Set & Comparison Report Generator."""

import argparse
import csv
import json
from pathlib import Path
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
from probing.intervene import build_spec_from_config


def _select_latency_subset(test_rows: List[Dict[str, Any]], per_stratum: int = 8) -> List[Dict[str, Any]]:
    subset: List[Dict[str, Any]] = []
    for stratum in ("S_VI_ACCENT", "S_EN_VI_ACCENT", "S_CS_MIX"):
        cands = [r for r in test_rows if r.get("stratum") == stratum]
        subset.extend(cands[:per_stratum])
    return subset


def evaluate_test_row(
    model,
    fbank,
    test_rows: List[Dict[str, Any]],
    latency_rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    spec: Optional[InterventionSpec],
    cached_encoders: Dict[str, Tuple[torch.Tensor, torch.Tensor]],
    cached_wavs: Dict[str, np.ndarray],
    chunk_frames: int = 16,
    decode_batch_size: int = 32,
) -> Dict[str, Any]:
    """Decode Held-out Test Set (batched accuracy + drift) and measure single-utt streaming RTF/P95 latency."""
    model.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    interventions = [spec] if (spec is not None and spec.mode != "none") else []
    is_encoder_hook = any(s.module_name.startswith("encoder.") for s in interventions)

    # 1. Compute/fetch encoder outputs for all 320 Held-out Test utterances
    enc_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    clean_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for row in test_rows:
        uid = row["id"]
        clean_enc = cached_encoders.get(uid)
        if clean_enc is None or is_encoder_hook:
            wav = cached_wavs.get(uid)
            if wav is None:
                wav = load_audio_16k(REPO_ROOT / row["audio"])
                cached_wavs[uid] = wav
            with torch.inference_mode():
                x, x_lens = fbank([torch.from_numpy(wav)])
                if is_encoder_hook:
                    with NeuronHookManager(
                        model, interventions=interventions, blank_id=blank_id, measure_drift=False
                    ):
                        cur_enc, cur_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                    if clean_enc is None:
                        c_enc, c_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                        clean_enc = (c_enc, c_lens)
                        cached_encoders[uid] = clean_enc
                else:
                    cur_enc, cur_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                    clean_enc = (cur_enc, cur_lens)
                    cached_encoders[uid] = clean_enc
            enc_items.append((cur_enc, cur_lens))
        else:
            enc_items.append(clean_enc)
        clean_items.append(clean_enc)

    # 2. Batched greedy decode across all 320 utterances with exact Mean_Blank_Logit_Drift tracking
    hyp_texts: List[str] = []
    drifts: List[float] = []
    for start in range(0, len(test_rows), decode_batch_size):
        end = min(len(test_rows), start + decode_batch_size)
        b_enc = enc_items[start:end]
        b_clean = clean_items[start:end]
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

    # 3. Measure true uncached single-utterance streaming RTF & P95 chunk latency on representative subset
    lat_audio_s = 0.0
    lat_infer_s = 0.0
    all_chunk_lats: List[float] = []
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
    metrics = compute_corpus_metrics(records, sp=sp, token_taxonomy=token_taxonomy)
    metrics["RTF"] = round(lat_infer_s / max(1e-6, lat_audio_s), 4)
    metrics["P95_Chunk_Latency_ms"] = round(
        float(np.percentile(all_chunk_lats, 95)) if all_chunk_lats else 0.0, 3
    )
    return metrics


def run_eval_matrix(
    cfg: Dict[str, Any],
    track_b_checkpoint: Path,
    device: str = "cuda",
) -> Tuple[Path, Path]:
    m_cfg = cfg["model"]
    p_cfg = cfg["probing"]
    e_cfg = cfg["evaluation"]
    instability_delta = float(p_cfg["deletion_instability_delta_pct"])
    chunk_frames = int(e_cfg["chunk_frames"])

    test_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "test.jsonl")
    latency_rows = _select_latency_subset(test_rows, per_stratum=8)
    cal_path = REPO_ROOT / p_cfg["output_dir"] / "calibrated_configs.json"
    cal = json.loads(cal_path.read_text(encoding="utf-8"))["configs"]

    scores_a = torch.load(
        str(REPO_ROOT / p_cfg["output_dir"] / "track_a/neuron_scores.pt"),
        map_location="cpu",
        weights_only=False,
    )
    scores_b = torch.load(
        str(REPO_ROOT / p_cfg["output_dir"] / "track_b/neuron_scores.pt"),
        map_location="cpu",
        weights_only=False,
    )

    dev = torch.device(device if (device != "cuda" or torch.cuda.is_available()) else "cpu")
    fbank = get_fbank_extractor(dev)

    # Load Track A
    model_a, sp, audit_cfg = load_vietnote_model(
        track="track_a",
        checkpoint=m_cfg["checkpoint_path"],
        audit_path=m_cfg["audit_path"],
        device=dev,
    )
    blank_id = int(audit_cfg["blank_id"])
    cache_a: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    wav_cache: Dict[str, np.ndarray] = {}

    rows_out: List[Dict[str, Any]] = []

    def _record_row(
        group_name: str,
        label: str,
        track: str,
        lock_blank: bool,
        metrics: Dict[str, Any],
        base_del_rate: Optional[float],
        entry_cfg: Optional[Dict[str, Any]],
    ) -> None:
        unstable = False
        if base_del_rate is not None and (metrics["Deletion_Rate"] - base_del_rate) > instability_delta:
            unstable = True
        flag = "BLANK-UNSTABLE" if unstable else "STABLE"
        rows_out.append(
            {
                "Row_Group": group_name,
                "Configuration": label,
                "Track": track,
                "Lock_Blank_Logit": lock_blank,
                "Flag": flag,
                "Hook_Module": entry_cfg.get("module_name", "-") if entry_cfg else "-",
                "Mode": entry_cfg.get("mode", "none") if entry_cfg else "none",
                "K": entry_cfg.get("k", "-") if entry_cfg else "-",
                "Alpha": entry_cfg.get("alpha", "-") if entry_cfg else "-",
                **metrics,
            }
        )
        print(
            f"[{label} | lock={lock_blank}] WER={metrics['Overall_WER']:.2f}% "
            f"CS_EN={metrics['CS_EN_WER']:.2f}% LCR={metrics['LCR']:.2f}% "
            f"VI(N/C/S)={metrics['VI_Accent_North_WER']:.1f}/{metrics['VI_Accent_Central_WER']:.1f}/{metrics['VI_Accent_South_WER']:.1f} "
            f"Del={metrics['Deletion_Rate']:.2f}% Drift={metrics['Mean_Blank_Logit_Drift']:+.4f} "
            f"RTF={metrics['RTF']:.4f} P95={metrics['P95_Chunk_Latency_ms']:.1f}ms [{flag}]"
        )

    # 1. Track A Baseline
    base_a_met = evaluate_test_row(
        model_a, fbank, test_rows, latency_rows, sp, audit_cfg, dev, None, cache_a, wav_cache, chunk_frames
    )
    _record_row("1. Track A Baseline", "Track A (Baseline VietNote-78M) - No Hook", "Track A", False, base_a_met, None, None)
    base_a_del = base_a_met["Deletion_Rate"]

    # 2. Track A + Best Encoder Hook (mean_ablation & steering)
    # 3. Track A + Best Joiner Hook (mean_ablation & steering)
    # 7. Control Check (Track A Random-K)
    track_a_specs = [
        ("2. Track A + Encoder Hook", "Track A + Best Encoder (mean_ablation)", cal["track_a_encoder_mean"]),
        ("2. Track A + Encoder Hook", "Track A + Best Encoder (steering)", cal["track_a_encoder_steer"]),
        ("3. Track A + Joiner Hook", "Track A + Best Joiner (mean_ablation)", cal["track_a_joiner_mean"]),
        ("3. Track A + Joiner Hook", "Track A + Best Joiner (steering)", cal["track_a_joiner_steer"]),
        (
            "7. Control Check",
            "Control: Track A Random-K Joiner Ablation",
            {
                "module_name": "joiner.hook_base_tanh",
                "mode": "random_ablation",
                "k": cal["track_a_joiner_mean"].get("k", 16),
            },
        ),
    ]
    for grp, label, entry in track_a_specs:
        for lock_blank in (False, True):
            spec = build_spec_from_config(
                entry, scores_a, lock_blank_logit=lock_blank, blank_id=blank_id, seed=int(cfg["seed"])
            )
            met = evaluate_test_row(
                model_a, fbank, test_rows, latency_rows, sp, audit_cfg, dev, spec, cache_a, wav_cache, chunk_frames
            )
            _record_row(grp, label, "Track A", lock_blank, met, base_a_del, entry)

    del model_a, cache_a
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Load Track B
    model_b, sp, audit_cfg = load_vietnote_model(
        track="track_b",
        checkpoint=track_b_checkpoint,
        audit_path=m_cfg["audit_path"],
        device=dev,
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
    )
    cache_b: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}

    # 4. Track B Baseline
    base_b_met = evaluate_test_row(
        model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, None, cache_b, wav_cache, chunk_frames
    )
    _record_row("4. Track B Baseline", "Track B (VietNote + DeepJoinerMLP) - No Hook", "Track B", False, base_b_met, None, None)
    base_b_del = base_b_met["Deletion_Rate"]

    # 5. Track B + Best DeepJoinerMLP Hook (zero, mean, steering, conditional_gate)
    # 6. Track B + Accent-Protected Top-K Hook
    # 7. Control Check (Track B Random-K)
    track_b_specs = [
        ("5. Track B + DeepJoinerMLP Hook", "Track B + DeepJoinerMLP (zero_ablation)", cal["track_b_zero"]),
        ("5. Track B + DeepJoinerMLP Hook", "Track B + DeepJoinerMLP (mean_ablation)", cal["track_b_mean"]),
        ("5. Track B + DeepJoinerMLP Hook", "Track B + DeepJoinerMLP (steering)", cal["track_b_steer"]),
        ("5. Track B + DeepJoinerMLP Hook", "Track B + DeepJoinerMLP (conditional_gate)", cal["track_b_conditional_gate"]),
        ("6. Track B + Accent-Protected", "Track B + Accent-Protected Top-K", cal["track_b_accent_protected"]),
        (
            "7. Control Check",
            "Control: Track B Random-K DeepJoinerMLP Ablation",
            {
                "module_name": cal["track_b_mean"]["module_name"],
                "mode": "random_ablation",
                "k": cal["track_b_mean"].get("k", 16),
            },
        ),
    ]
    for grp, label, entry in track_b_specs:
        for lock_blank in (False, True):
            spec = build_spec_from_config(
                entry, scores_b, lock_blank_logit=lock_blank, blank_id=blank_id, seed=int(cfg["seed"])
            )
            met = evaluate_test_row(
                model_b, fbank, test_rows, latency_rows, sp, audit_cfg, dev, spec, cache_b, wav_cache, chunk_frames
            )
            _record_row(grp, label, "Track B", lock_blank, met, base_b_del, entry)

    res_dir = REPO_ROOT / e_cfg["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / "metrics.csv"
    md_path = res_dir / "comparison_report.md"

    fieldnames = list(rows_out[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows_out)

    # Generate Markdown comparison report
    unstable_runs = [r for r in rows_out if r["Flag"] == "BLANK-UNSTABLE"]
    train_log_path = REPO_ROOT / cfg["training"]["output_dir"] / "train_log.json"
    train_log = json.loads(train_log_path.read_text(encoding="utf-8")) if train_log_path.is_file() else []

    lines = [
        "# VietNote-Zipformer-78M: DeepJoinerMLP & Code-Switching Neuron Probing Report",
        "",
        "## 1. Experiment Provenance & Guardrails",
        f"- **Model:** `{audit_cfg['model_name']}` (`vocab_size={audit_cfg['vocab_size']}`, `blank_id={audit_cfg['blank_id']}`, `params={audit_cfg['num_parameters']:,}`)",
        f"- **Held-out Test Set:** `{len(test_rows)}` utterances (`S_VI_ACCENT`, `S_EN_VI_ACCENT`, `S_CS_MIX`), strictly speaker-disjoint and hash-disjoint from Train and Probing.",
        "- **No Test Leakage:** All $K$, $\\alpha$, `v_steer`, `mu_pass`, and `conditional_gate` thresholds were calibrated strictly on the Probing Set (`exp/deepjoiner/probing/calibrated_configs.json`).",
        f"- **Blank Instability Guardrail:** Any intervention increasing `Deletion_Rate` by more than `+{instability_delta:.1f}%` absolute relative to its Track's No-Hook baseline is flagged `BLANK-UNSTABLE`.",
        "- **Latency Measurement:** `RTF` and `P95_Chunk_Latency_ms` (640 ms chunks) measured with uncached single-utterance streaming decode over 24 representative Held-out Test utterances (8 per stratum).",
        "",
        "## 2. Held-out Test Set Evaluation Matrix (Without & With `--lock-blank-logit`)",
        "",
        "| Row Group | Configuration | Lock Blank | Overall WER (%) | Sub / Del / Ins | CS_EN WER (%) | LCR (%) | VI North / Central / South WER (%) | Del Rate (%) | Blank Logit Drift | RTF | P95 Chunk (ms) | Status |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in rows_out:
        vi_ncs = f"{r['VI_Accent_North_WER']:.2f} / {r['VI_Accent_Central_WER']:.2f} / {r['VI_Accent_South_WER']:.2f}"
        sdi = f"{r['Sub']} / {r['Del']} / {r['Ins']}"
        lines.append(
            f"| {r['Row_Group']} | {r['Configuration']} | {r['Lock_Blank_Logit']} | "
            f"{r['Overall_WER']:.2f} | {sdi} | {r['CS_EN_WER']:.2f} | {r['LCR']:.2f} | "
            f"{vi_ncs} | {r['Deletion_Rate']:.2f} | {r['Mean_Blank_Logit_Drift']:+.4f} | "
            f"{r['RTF']:.4f} | {r['P95_Chunk_Latency_ms']:.2f} | {r['Flag']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Diagnostic Findings",
            f"- **Track A Baseline:** Overall WER = `{base_a_met['Overall_WER']:.2f}%`, CS_EN WER = `{base_a_met['CS_EN_WER']:.2f}%`, LCR = `{base_a_met['LCR']:.2f}%`, VI Macro WER = `{base_a_met['VI_Accent_Macro_WER']:.2f}%`.",
            f"- **Track B (DeepJoinerMLP, No Hook):** Overall WER = `{base_b_met['Overall_WER']:.2f}%`, CS_EN WER = `{base_b_met['CS_EN_WER']:.2f}%`, LCR = `{base_b_met['LCR']:.2f}%`, VI Macro WER = `{base_b_met['VI_Accent_Macro_WER']:.2f}%`.",
            f"- **Blank Instability Summary:** {len(unstable_runs)} run(s) flagged `BLANK-UNSTABLE` across all Track A and Track B sweeps.",
        ]
    )
    if unstable_runs:
        for ur in unstable_runs:
            lines.append(
                f"  - `{ur['Configuration']}` (`lock_blank={ur['Lock_Blank_Logit']}`): Del Rate = `{ur['Deletion_Rate']:.2f}%`, Drift = `{ur['Mean_Blank_Logit_Drift']:+.4f}`."
            )

    if train_log:
        lines.extend(
            [
                "",
                "## 4. DeepJoinerMLP Training Trajectory (Probing Set Validation)",
                "",
                "| Stage | Epoch | Total Loss | L1 Sparsity | Probe Overall WER (%) | Probe CS_EN WER (%) | Probe LCR (%) | Probe VI Macro WER (%) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for item in train_log:
            tr = item.get("train", {})
            pr = item["probing"]
            lines.append(
                f"| {item['stage']} | {item['epoch']} | {tr.get('total_loss', 0.0):.4f} | {tr.get('l1_loss', 0.0):.4f} | "
                f"{pr['Overall_WER']:.2f} | {pr['CS_EN_WER']:.2f} | {pr['LCR']:.2f} | {pr['VI_Accent_Macro_WER']:.2f} |"
            )

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {csv_path} and {md_path}")
    return csv_path, md_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument(
        "--track-b-ckpt",
        type=Path,
        default=REPO_ROOT / "exp/deepjoiner/checkpoints/deep_joiner_best.pt",
    )
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    run_eval_matrix(cfg, args.track_b_ckpt, device=args.device)


if __name__ == "__main__":
    main()
