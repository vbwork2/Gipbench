"""Isolated evaluation entrypoint for ViP-VL ablation (offline + chunk_size=16 streaming).

NOTE: Never imports ViP-VL / ChunkFormer offline dependencies.
"""

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vipvl_ablation.mlws import (
    DEFAULT_TAP_STACKS,
    MultiLayerWeightedSum,
    extract_multilayer_offline,
    extract_multilayer_streaming_utterance,
    get_mlws_layer_dims,
)
from models.backbone_loader import (
    get_fbank_extractor,
    greedy_decode_batch,
    load_audio_16k,
    load_backbone_model,
)
from probing.data_utils import compute_corpus_metrics, load_experiment_config, load_split


def _select_latency_subset(test_rows: List[Dict[str, Any]], per_stratum: int = 8) -> List[Dict[str, Any]]:
    subset: List[Dict[str, Any]] = []
    for stratum in ("S_VI_ACCENT", "S_EN_VI_ACCENT", "S_CS_MIX"):
        cands = [r for r in test_rows if r.get("stratum") == stratum]
        subset.extend(cands[:per_stratum])
    return subset


def count_inference_params(model, mlws: Optional[MultiLayerWeightedSum] = None) -> int:
    total = sum(p.numel() for p in model.parameters())
    if mlws is not None:
        total += sum(p.numel() for p in mlws.parameters())
    return int(total)


def load_ablation_checkpoint(
    ckpt_path: Path,
    device: torch.device,
    chunk_size: int = -1,
    left_context_frames: int = -1,
) -> Tuple[Any, Any, Dict[str, Any], Optional[MultiLayerWeightedSum], Dict[str, Any]]:
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    ab_cfg = raw.get("ablation_config", {})
    meta = raw.get("meta", {})
    model_tag = ab_cfg.get("model_tag") or meta.get("model_tag", "vietnote78")

    model, sp, audit_cfg = load_backbone_model(
        model_tag=model_tag,
        track="track_b",
        checkpoint=ckpt_path,
        device=device,
        mlp_dim=int(ab_cfg.get("mlp_dim", meta.get("mlp_dim", 2048))),
        num_layers=int(ab_cfg.get("num_layers", meta.get("num_layers", 2))),
        dropout=float(ab_cfg.get("dropout", meta.get("dropout", 0.15))),
        modality_dropout=0.0,
        chunk_size=chunk_size,
        left_context_frames=left_context_frames,
    )
    model.eval()

    mlws: Optional[MultiLayerWeightedSum] = None
    if ab_cfg.get("use_mlws", False) and raw.get("mlws") is not None:
        tap_stacks = tuple(ab_cfg.get("tap_stacks", list(DEFAULT_TAP_STACKS)))
        layer_dims = get_mlws_layer_dims(model, tap_stacks=tap_stacks)
        mlws = MultiLayerWeightedSum(
            layer_dims=layer_dims,
            out_dim=int(audit_cfg["encoder_dim"]),
            option="B",
        )
        mlws.load_state_dict(raw["mlws"], strict=True)
        mlws.to(device)
        mlws.eval()

    return model, sp, audit_cfg, mlws, ab_cfg


@torch.inference_mode()
def evaluate_mode(
    model,
    fbank,
    test_rows: List[Dict[str, Any]],
    latency_rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    *,
    mlws: Optional[MultiLayerWeightedSum] = None,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
    streaming: bool = False,
    chunk_size_50hz: int = 16,
    left_context_50hz: int = 128,
    decode_batch_size: int = 32,
    utt_out_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluate accuracy, VI_MONO, CS_EN, English-term recall, blank drift, and RTF."""
    model.eval()
    if mlws is not None:
        mlws.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    enc_items: List[Tuple[torch.Tensor, torch.Tensor]] = []
    last_items: List[Tuple[torch.Tensor, torch.Tensor]] = []

    for r in test_rows:
        wav = load_audio_16k(REPO_ROOT / r["audio"])
        x, x_lens = fbank([torch.from_numpy(wav)])
        x = x.to(device)
        x_lens = x_lens.to(device)
        if streaming:
            tapped, enc_last, enc_lens = extract_multilayer_streaming_utterance(
                model,
                x,
                int(x_lens[0].item()),
                chunk_size_50hz=chunk_size_50hz,
                left_context_50hz=left_context_50hz,
                tap_stacks=tap_stacks,
            )
            enc_fused = mlws(tapped) if mlws is not None else enc_last
        elif mlws is not None:
            tapped, enc_last, enc_lens = extract_multilayer_offline(
                model, x, x_lens, tap_stacks=tap_stacks
            )
            enc_fused = mlws(tapped)
        else:
            enc_last, enc_lens = model.forward_encoder(x, x_lens)
            enc_fused = enc_last
        enc_items.append((enc_fused, enc_lens))
        last_items.append((enc_last, enc_lens))

    hyp_texts: List[str] = []
    for start in range(0, len(test_rows), decode_batch_size):
        end = min(len(test_rows), start + decode_batch_size)
        texts, _ = greedy_decode_batch(
            model, enc_items[start:end], sp, device, blank_id=blank_id, context_size=ctx_size
        )
        hyp_texts.extend(texts)

    # Measure end-to-end latency and step-level blank logit drift on the latency subset.
    lat_audio_s = 0.0
    lat_infer_s = 0.0
    chunk_lats_ms: List[float] = []
    drift_vals: List[float] = []
    decode_chunk_frames = max(1, chunk_size_50hz // 2) if streaming else chunk_size_50hz

    for row in latency_rows:
        wav = load_audio_16k(REPO_ROOT / row["audio"])
        wav_t = torch.from_numpy(wav)
        t0 = time.perf_counter()
        x, x_lens = fbank([wav_t])
        x = x.to(device)
        x_lens = x_lens.to(device)
        if streaming:
            tapped, enc_last, enc_lens = extract_multilayer_streaming_utterance(
                model,
                x,
                int(x_lens[0].item()),
                chunk_size_50hz=chunk_size_50hz,
                left_context_50hz=left_context_50hz,
                tap_stacks=tap_stacks,
            )
            enc = mlws(tapped) if mlws is not None else enc_last
        elif mlws is not None:
            tapped, enc_last, enc_lens = extract_multilayer_offline(
                model, x, x_lens, tap_stacks=tap_stacks
            )
            enc = mlws(tapped)
        else:
            enc_last, enc_lens = model.forward_encoder(x, x_lens)
            enc = enc_last
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        enc_ms = (time.perf_counter() - t0) * 1000.0

        t_len = int(enc_lens[0].item())
        ctx = [-1] * (ctx_size - 1) + [blank_id]
        dec_in = torch.tensor([ctx], dtype=torch.int64, device=device)
        dec_out = model.decoder(dec_in, need_pad=False)
        t_dec0 = time.perf_counter()
        chunk_t0 = t_dec0
        for t in range(t_len):
            logits = model.joiner(enc[:, t : t + 1, :], dec_out, project_input=True).squeeze(0).squeeze(0)
            # Base anchor blank logit using unmodified encoder_proj(h_last) + decoder_proj + tanh + output_linear
            base_z0 = torch.tanh(
                model.joiner.encoder_proj(enc_last[:, t : t + 1, :]) + model.joiner.decoder_proj(dec_out)
            )
            base_blank = float(model.joiner.output_linear(base_z0).squeeze(0).squeeze(0)[blank_id].item())
            drift_vals.append(float(logits[blank_id].item()) - base_blank)

            y = int(logits.argmax(dim=-1).item())
            if y != blank_id:
                ctx = ctx[1:] + [y]
                dec_in = torch.tensor([ctx], dtype=torch.int64, device=device)
                dec_out = model.decoder(dec_in, need_pad=False)

            if (t + 1) % decode_chunk_frames == 0 or t == t_len - 1:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                now = time.perf_counter()
                n_in_chunk = (t % decode_chunk_frames) + 1
                chunk_lats_ms.append(enc_ms * (n_in_chunk / max(1, t_len)) + (now - chunk_t0) * 1000.0)
                chunk_t0 = now
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        dec_ms = (time.perf_counter() - t_dec0) * 1000.0
        lat_audio_s += float(row.get("duration", 0.0))
        lat_infer_s += (enc_ms + dec_ms) / 1000.0

    records = [
        {
            **row,
            "hyp_text": hyp,
            "encode_ms": 0.0,
            "decode_ms": 0.0,
            "chunk_latencies_ms": [],
            "mean_blank_logit_drift": float(np.mean(drift_vals)) if drift_vals else 0.0,
        }
        for row, hyp in zip(test_rows, hyp_texts)
    ]
    metrics, utt_stats = compute_corpus_metrics(
        records, sp=sp, token_taxonomy=token_taxonomy, return_utterance_stats=True
    )

    # Enrich utt_stats with speaker & speaker_cluster for speaker-clustered bootstrap.
    row_by_id = {r["id"]: r for r in test_rows}
    vi_err = 0
    vi_ref = 0
    for u in utt_stats:
        src = row_by_id[u["utt_id"]]
        u["speaker"] = src.get("speaker", u["utt_id"])
        u["speaker_cluster"] = src.get("speaker_cluster", u["speaker"])
        if u.get("stratum") == "S_VI_ACCENT":
            vi_err += int(u["S"]) + int(u["D"]) + int(u["I"])
            vi_ref += int(u["N"])

    vi_mono_wer = 100.0 * vi_err / max(1, vi_ref)
    metrics["VI_MONO_WER"] = round(vi_mono_wer, 3)
    metrics["English_Term_Recall"] = round(100.0 - float(metrics["CS_EN_WER"]), 3)
    metrics["VI_Phonetic_Failure_Rate"] = float(metrics["LCR_extended"])
    metrics["Mean_Blank_Logit_Drift"] = round(float(np.mean(drift_vals)) if drift_vals else 0.0, 5)
    metrics["RTF"] = round(lat_infer_s / max(1e-6, lat_audio_s), 4)
    metrics["P95_Chunk_Latency_ms"] = round(
        float(np.percentile(chunk_lats_ms, 95)) if chunk_lats_ms else 0.0, 3
    )

    if utt_out_path is not None:
        utt_out_path.parent.mkdir(parents=True, exist_ok=True)
        utt_out_path.write_text(
            "\n".join(json.dumps(u, ensure_ascii=False) for u in utt_stats) + "\n",
            encoding="utf-8",
        )
    return metrics


def evaluate_checkpoint(
    ckpt_path: Path,
    cfg: Dict[str, Any],
    device: torch.device,
    out_dir: Optional[Path] = None,
    max_test_utts: Optional[int] = None,
    chunk_size: int = 16,
    left_context_frames: int = 128,
) -> Dict[str, Any]:
    test_rows = load_split(REPO_ROOT / cfg["splits"]["output_dir"] / "test.jsonl")
    if max_test_utts is not None:
        vi_t = [r for r in test_rows if r.get("stratum") == "S_VI_ACCENT"][: max(1, max_test_utts // 2)]
        cs_t = [r for r in test_rows if r.get("stratum") != "S_VI_ACCENT"][: max(1, max_test_utts - len(vi_t))]
        test_rows = vi_t + cs_t
    latency_rows = _select_latency_subset(test_rows, per_stratum=8)
    if not latency_rows:
        latency_rows = test_rows[: min(8, len(test_rows))]

    target_dir = out_dir or ckpt_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    fbank = get_fbank_extractor(device)

    model, sp, audit_cfg, mlws, ab_cfg = load_ablation_checkpoint(
        ckpt_path, device=device, chunk_size=-1, left_context_frames=-1
    )
    tap_stacks = tuple(ab_cfg.get("tap_stacks", list(DEFAULT_TAP_STACKS)))
    param_count = count_inference_params(model, mlws=mlws)

    # Baseline Track-B param count (no MLWS) for Param_Delta calculation
    base_param_count = count_inference_params(model, mlws=None)
    param_delta = param_count - base_param_count
    param_delta_pct = 100.0 * param_delta / max(1, base_param_count)

    offline_metrics = evaluate_mode(
        model,
        fbank,
        test_rows,
        latency_rows,
        sp,
        audit_cfg,
        device,
        mlws=mlws,
        tap_stacks=tap_stacks,
        streaming=False,
        chunk_size_50hz=chunk_size,
        utt_out_path=target_dir / "test_utts_offline.jsonl",
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    streaming_metrics: Optional[Dict[str, Any]] = None
    if bool(audit_cfg.get("causal", False)):
        model_s, sp_s, audit_s, mlws_s, _ = load_ablation_checkpoint(
            ckpt_path,
            device=device,
            chunk_size=chunk_size,
            left_context_frames=left_context_frames,
        )
        streaming_metrics = evaluate_mode(
            model_s,
            fbank,
            test_rows,
            latency_rows,
            sp_s,
            audit_s,
            device,
            mlws=mlws_s,
            tap_stacks=tap_stacks,
            streaming=True,
            chunk_size_50hz=chunk_size,
            left_context_50hz=left_context_frames,
            utt_out_path=target_dir / "test_utts_streaming.jsonl",
        )
        del model_s
        if device.type == "cuda":
            torch.cuda.empty_cache()

    payload = {
        "ablation_config": ab_cfg,
        "checkpoint": str(ckpt_path),
        "param_count": param_count,
        "base_param_count": base_param_count,
        "param_delta": param_delta,
        "param_delta_pct": round(param_delta_pct, 4),
        "mlws_diagnostics": mlws.diagnostics() if mlws is not None else None,
        "offline": offline_metrics,
        "streaming_chunk16": streaming_metrics,
    }
    (target_dir / "eval_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--chunk-size", type=int, default=16)
    parser.add_argument("--left-context-frames", type=int, default=128)
    parser.add_argument("--max-test-utts", type=int, default=None)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    res = evaluate_checkpoint(
        ckpt_path=args.checkpoint,
        cfg=cfg,
        device=dev,
        out_dir=args.out_dir,
        max_test_utts=args.max_test_utts,
        chunk_size=args.chunk_size,
        left_context_frames=args.left_context_frames,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
