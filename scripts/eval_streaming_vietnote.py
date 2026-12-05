"""WS-C: True Causal Streaming Verification (chunk_size=16, left_context_frames=128) on VietNote-78M."""

import argparse
import csv
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import get_fbank_extractor, load_backbone_model
from probing.data_utils import load_experiment_config, load_split
from probing.intervene import build_specs_from_entry
from probing.stats_test import compare_pair, load_utterance_stats
from scripts.eval_matrix import _select_latency_subset, evaluate_test_row

STREAMING_COLS = [
    "Model",
    "Track_Config",
    "Chunk_Size_Frames",
    "Chunk_Ms",
    "Left_Context_Frames",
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
    "p_Overall_vs_TrackA_Stream",
    "p_CS_vs_TrackA_Stream",
]


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--left-context-frames", type=int, default=128)
    parser.add_argument("--run-tag", type=str, default="iter2p5")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    p_cfg = cfg["probing"]
    t_cfg = cfg["training"]
    e_cfg = cfg["evaluation"]
    s_cfg = cfg.get("stats", {})
    instability_delta = float(p_cfg["deletion_instability_delta_pct"])
    n_boot = int(s_cfg.get("bootstrap_iters", 10000))
    boot_seed = int(s_cfg.get("bootstrap_seed", 2026))

    # Zipformer encoder runs at 50 Hz after 2x subsampling -> 16 frames = 320 ms; output runs at 25 Hz -> 8 frames = 320 ms
    chunk_ms = int(round(args.chunk_size * 20.0))
    decode_chunk_frames = max(1, args.chunk_size // 2)

    test_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "test.jsonl")
    latency_rows = _select_latency_subset(test_rows, per_stratum=8)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    fbank = get_fbank_extractor(dev)
    wav_cache: Dict[str, Any] = {}

    exp_root = REPO_ROOT / t_cfg["output_dir"] / "vietnote78"
    utt_dir = exp_root / f"streaming_utts{suffix}"
    utt_dir.mkdir(parents=True, exist_ok=True)
    probe_root = REPO_ROOT / p_cfg["output_dir"] / "vietnote78"

    # 1. Track A Streaming Baseline
    model_a, sp, audit_cfg = load_backbone_model(
        model_tag="vietnote78",
        track="track_a",
        device=dev,
        chunk_size=args.chunk_size,
        left_context_frames=args.left_context_frames,
    )
    assert bool(audit_cfg.get("causal", False)), "vietnote78 must be causal for streaming check"
    cache_a: Dict[str, Any] = {}
    met_a = evaluate_test_row(
        model_a,
        fbank,
        test_rows,
        latency_rows,
        sp,
        audit_cfg,
        dev,
        None,
        cache_a,
        wav_cache,
        chunk_frames=decode_chunk_frames,
        utt_out_path=utt_dir / "track_a_stream.jsonl",
    )
    del model_a, cache_a
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # 2. Track B Iter 2.5 Streaming (No Hook & Best Calibrated DeepJoiner Hook)
    ckpt_b = exp_root / f"checkpoints/deep_joiner{suffix}_best.pt"
    model_b, sp, audit_cfg = load_backbone_model(
        model_tag="vietnote78",
        track="track_b",
        checkpoint=ckpt_b,
        device=dev,
        chunk_size=args.chunk_size,
        left_context_frames=args.left_context_frames,
    )
    blank_id = int(audit_cfg["blank_id"])
    cache_b: Dict[str, Any] = {}
    met_b = evaluate_test_row(
        model_b,
        fbank,
        test_rows,
        latency_rows,
        sp,
        audit_cfg,
        dev,
        None,
        cache_b,
        wav_cache,
        chunk_frames=decode_chunk_frames,
        utt_out_path=utt_dir / "track_b_stream.jsonl",
    )

    cal_payload = json.loads((probe_root / f"calibrated_configs{suffix}.json").read_text(encoding="utf-8"))
    best_j_entry = cal_payload["configs"]["track_b_best_joiner"]
    best_lock = bool(cal_payload.get("best_lock_blank_logit", False))
    track_b_scores_dir = f"track_b{suffix}" if suffix else "track_b"
    scores_b = torch.load(
        str(probe_root / f"{track_b_scores_dir}/neuron_scores.pt"), map_location="cpu", weights_only=False
    )
    specs_b = build_specs_from_entry(best_j_entry, scores_b, lock_blank_logit=best_lock, blank_id=blank_id)
    met_b_hook = evaluate_test_row(
        model_b,
        fbank,
        test_rows,
        latency_rows,
        sp,
        audit_cfg,
        dev,
        specs_b,
        cache_b,
        wav_cache,
        chunk_frames=decode_chunk_frames,
        utt_out_path=utt_dir / "track_b_hook_stream.jsonl",
    )
    del model_b, cache_b
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    utts_a = load_utterance_stats(utt_dir / "track_a_stream.jsonl")
    utts_b = load_utterance_stats(utt_dir / "track_b_stream.jsonl")
    utts_bh = load_utterance_stats(utt_dir / "track_b_hook_stream.jsonl")
    st_b_vs_a = compare_pair(utts_a, utts_b, n_boot=n_boot, seed=boot_seed)
    st_bh_vs_a = compare_pair(utts_a, utts_bh, n_boot=n_boot, seed=boot_seed)

    base_b_del = met_b["Del_Rate"]
    rows_out: List[Dict[str, Any]] = []
    configs = [
        ("vietnote78 Track A Baseline (Streaming chunk=16)", met_a, None, "—", "—", "STABLE"),
        (
            "vietnote78 Track B Iter 2.5 (Streaming chunk=16, No Hook)",
            met_b,
            st_b_vs_a,
            _fmt_p(st_b_vs_a["overall"]["p_value"]),
            _fmt_p(st_b_vs_a["cs_en"]["p_value"]),
            "STABLE",
        ),
        (
            f"vietnote78 Track B Iter 2.5 + Best DeepJoiner Hook ({best_j_entry['mode']}, K={best_j_entry.get('k')}, lock={best_lock}, Streaming chunk=16)",
            met_b_hook,
            st_bh_vs_a,
            _fmt_p(st_bh_vs_a["overall"]["p_value"]),
            _fmt_p(st_bh_vs_a["cs_en"]["p_value"]),
            "BLANK-UNSTABLE" if (met_b_hook["Del_Rate"] - base_b_del) > instability_delta else "STABLE",
        ),
    ]
    for label, m, _st, p_ov, p_cs, flag in configs:
        rows_out.append(
            {
                "Model": "vietnote78",
                "Track_Config": label,
                "Chunk_Size_Frames": args.chunk_size,
                "Chunk_Ms": chunk_ms,
                "Left_Context_Frames": args.left_context_frames,
                "Overall_WER": f"{m['Overall_WER']:.2f}",
                "Sub_Rate": f"{m['Sub_Rate']:.2f}",
                "Del_Rate": f"{m['Del_Rate']:.2f}",
                "Ins_Rate": f"{m['Ins_Rate']:.2f}",
                "CS_EN_WER": f"{m['CS_EN_WER']:.2f}",
                "LCR_strict": f"{m['LCR_strict']:.2f}",
                "LCR_extended": f"{m['LCR_extended']:.2f}",
                "VI_North": f"{m['VI_Accent_North_WER']:.2f}",
                "VI_Central": f"{m['VI_Accent_Central_WER']:.2f}",
                "VI_South": f"{m['VI_Accent_South_WER']:.2f}",
                "VI_Macro": f"{m['VI_Accent_Macro_WER']:.2f}",
                "Mean_Blank_Logit_Drift": f"{m['Mean_Blank_Logit_Drift']:+.4f}",
                "RTF": f"{m['RTF']:.4f}",
                "P95_Chunk_ms": f"{m['P95_Chunk_Latency_ms']:.2f}",
                "Stability_Flag": flag,
                "p_Overall_vs_TrackA_Stream": p_ov,
                "p_CS_vs_TrackA_Stream": p_cs,
            }
        )
        print(
            f"[Streaming chunk={args.chunk_size} | {label}] WER={m['Overall_WER']:.2f}% "
            f"CS_EN={m['CS_EN_WER']:.2f}% LCR_ext={m['LCR_extended']:.2f}% "
            f"VI_Macro={m['VI_Accent_Macro_WER']:.2f}% Del={m['Del_Rate']:.2f}% "
            f"RTF={m['RTF']:.4f} P95={m['P95_Chunk_Latency_ms']:.2f}ms [{flag}]"
        )

    res_dir = REPO_ROOT / e_cfg["results_dir"]
    res_dir.mkdir(parents=True, exist_ok=True)
    csv_path = res_dir / f"vietnote78_streaming{suffix}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=STREAMING_COLS)
        writer.writeheader()
        writer.writerows(rows_out)

    json_path = exp_root / f"streaming_check{suffix}.json"
    json_path.write_text(
        json.dumps(
            {
                "chunk_size": args.chunk_size,
                "chunk_ms": chunk_ms,
                "left_context_frames": args.left_context_frames,
                "decode_chunk_frames": decode_chunk_frames,
                "rows": rows_out,
                "stats": {"track_b_vs_track_a": st_b_vs_a, "track_b_hook_vs_track_a": st_bh_vs_a},
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {csv_path} and {json_path}")


if __name__ == "__main__":
    main()
