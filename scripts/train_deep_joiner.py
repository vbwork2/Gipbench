"""Phase 2: Controlled Stage 1 & Stage 2 Training for DeepJoinerMLP on VietNote-78M."""

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import k2
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.vietnote_loader import (
    get_fbank_extractor,
    greedy_decode_utterance,
    load_audio_16k,
    load_vietnote_model,
    normalize_transcript,
)
from probing.data_utils import (
    compute_corpus_metrics,
    ensure_disjoint_splits,
    load_experiment_config,
    load_split,
)


def set_batch_count(model: torch.nn.Module, batch_count: float) -> None:
    for name, module in model.named_modules():
        if hasattr(module, "batch_count"):
            module.batch_count = batch_count
        if hasattr(module, "name"):
            module.name = name


def prepare_tokenized_items(
    rows: List[Dict[str, Any]], sp
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for r in rows:
        norm = normalize_transcript(r.get("text_tagged", ""))
        tokens = sp.encode(norm)
        if not tokens:
            continue
        items.append({**r, "norm_text": norm, "tokens": tokens})
    return items


def make_duration_batches(
    items: List[Dict[str, Any]],
    batch_size: int,
    rng: random.Random,
) -> List[List[Dict[str, Any]]]:
    """Bucket by duration with local jitter to minimize padding waste on 4 GB VRAM."""
    jittered = sorted(items, key=lambda x: x["duration"] + rng.uniform(-0.8, 0.8))
    batches = [jittered[i : i + batch_size] for i in range(0, len(jittered), batch_size)]
    rng.shuffle(batches)
    return batches


def _compute_batch_losses(
    model,
    fbank,
    batch: List[Dict[str, Any]],
    device: torch.device,
    prune_range: int,
    simple_loss_scale: float,
    lambda_l1: float,
    encoder_frozen: bool,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    waves = [torch.from_numpy(load_audio_16k(REPO_ROOT / item["audio"])) for item in batch]
    x, x_lens = fbank(waves)
    x = x.to(device)
    x_lens = x_lens.to(device)
    y = k2.RaggedTensor([item["tokens"] for item in batch])

    if encoder_frozen:
        with torch.no_grad():
            encoder_out, encoder_out_lens = model.forward_encoder(x, x_lens)
            blank_id = model.decoder.blank_id
            from icefall.utils import add_sos

            sos_y = add_sos(y, sos_id=blank_id)
            sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id).to(device)
            decoder_out = model.decoder(sos_y_padded)
            y_padded = y.pad(mode="constant", padding_value=0).to(torch.int64).to(device)
            row_splits = y.shape.row_splits(1)
            y_lens = (row_splits[1:] - row_splits[:-1]).to(device)

            boundary = torch.zeros((encoder_out.size(0), 4), dtype=torch.int64, device=device)
            boundary[:, 2] = y_lens
            boundary[:, 3] = encoder_out_lens

            lm = model.simple_lm_proj(decoder_out)
            am = model.simple_am_proj(encoder_out)
            simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
                lm=lm.float(),
                am=am.float(),
                symbols=y_padded,
                termination_symbol=blank_id,
                lm_only_scale=0.0,
                am_only_scale=0.0,
                boundary=boundary,
                reduction="sum",
                return_grad=True,
            )
            ranges = k2.get_rnnt_prune_ranges(
                px_grad=px_grad,
                py_grad=py_grad,
                boundary=boundary,
                s_range=prune_range,
            )
            am_pruned, lm_pruned = k2.do_rnnt_pruning(
                am=model.joiner.encoder_proj(encoder_out),
                lm=model.joiner.decoder_proj(decoder_out),
                ranges=ranges,
            )

        logits = model.joiner(am_pruned, lm_pruned, project_input=False)
        pruned_loss = k2.rnnt_loss_pruned(
            logits=logits.float(),
            symbols=y_padded,
            ranges=ranges,
            termination_symbol=blank_id,
            boundary=boundary,
            reduction="sum",
        )
    else:
        simple_loss, pruned_loss, _, _, _ = model(x=x, x_lens=x_lens, y=y, prune_range=prune_range)

    num_frames = float(x_lens.sum().item())
    num_tokens = float(sum(len(item["tokens"]) for item in batch))
    norm_denom = max(1.0, num_tokens)

    l1_loss = model.joiner.get_l1_sparsity_loss()
    rnnt_norm = (pruned_loss + simple_loss_scale * simple_loss) / norm_denom
    total_loss = rnnt_norm + lambda_l1 * l1_loss

    stats = {
        "pruned_loss": float(pruned_loss.detach().item() / norm_denom),
        "simple_loss": float(simple_loss.detach().item() / norm_denom),
        "l1_loss": float(l1_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "num_frames": num_frames,
    }
    return total_loss, stats


def _configure_stage1(model, lr: float, out_linear_scale: float, weight_decay: float):
    for p in model.parameters():
        p.requires_grad_(False)
    model.encoder_embed.eval()
    model.encoder.eval()
    model.decoder.eval()
    model.joiner.train()

    main_params = []
    out_params = []
    for name, param in model.joiner.named_parameters():
        if name.startswith(("fusion_in.", "mlp_blocks.", "out_proj.", "res_scale")):
            param.requires_grad_(True)
            main_params.append(param)
        elif name.startswith("output_linear."):
            param.requires_grad_(True)
            out_params.append(param)

    param_groups = [{"params": main_params, "lr": lr, "weight_decay": weight_decay}]
    if out_params and out_linear_scale > 0.0:
        param_groups.append({"params": out_params, "lr": lr * out_linear_scale, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


def _configure_stage2(
    model,
    lr: float,
    encoder_lr_scale: float,
    unfreeze_stacks: int,
    out_linear_scale: float,
    weight_decay: float,
):
    for p in model.parameters():
        p.requires_grad_(False)

    model.encoder_embed.eval()
    model.decoder.eval()
    model.joiner.train()

    total_stacks = len(model.encoder.encoders)
    unfrozen_indices = set(range(max(0, total_stacks - unfreeze_stacks), total_stacks))
    for i, enc_stack in enumerate(model.encoder.encoders):
        if i in unfrozen_indices:
            enc_stack.train()
            for p in enc_stack.parameters():
                p.requires_grad_(True)
        else:
            enc_stack.eval()

    joiner_params = []
    out_params = []
    enc_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("encoder."):
            enc_params.append(param)
        elif name.startswith("joiner.output_linear."):
            out_params.append(param)
        else:
            joiner_params.append(param)

    param_groups = [
        {"params": joiner_params, "lr": lr, "weight_decay": weight_decay},
        {"params": enc_params, "lr": lr * encoder_lr_scale, "weight_decay": weight_decay},
    ]
    if out_params and out_linear_scale > 0.0:
        param_groups.append({"params": out_params, "lr": lr * out_linear_scale, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


@torch.inference_mode()
def evaluate_probing_set(
    model,
    fbank,
    probing_rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    cached_encoders: Optional[Dict[str, Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Dict[str, Any]:
    model.eval()
    records = []
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    for row in probing_rows:
        pre_enc = cached_encoders.get(row["id"]) if cached_encoders is not None else None
        wav = None if pre_enc is not None else load_audio_16k(REPO_ROOT / row["audio"])
        if pre_enc is None and cached_encoders is not None:
            wav_t = torch.from_numpy(wav)
            x, x_lens = fbank([wav_t])
            enc, enc_lens = model.forward_encoder(x.to(device), x_lens.to(device))
            cached_encoders[row["id"]] = (enc, enc_lens)
            pre_enc = (enc, enc_lens)

        out = greedy_decode_utterance(
            model,
            fbank,
            wav if wav is not None else np.empty(0, dtype=np.float32),
            sp,
            device,
            blank_id=blank_id,
            context_size=ctx_size,
            pre_encoder_out=pre_enc,
        )
        records.append(
            {
                **row,
                "hyp_text": out.text,
                "encode_ms": out.encode_ms,
                "decode_ms": out.decode_ms,
                "chunk_latencies_ms": out.chunk_latencies_ms,
                "mean_blank_logit_drift": 0.0,
            }
        )
    return compute_corpus_metrics(records, sp=sp, token_taxonomy=token_taxonomy)


def run_epoch(
    model,
    fbank,
    batches: List[List[Dict[str, Any]]],
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_accum: int,
    grad_clip_norm: float,
    prune_range: int,
    simple_loss_scale: float,
    lambda_l1: float,
    encoder_frozen: bool,
) -> Dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    agg = {"pruned_loss": 0.0, "simple_loss": 0.0, "l1_loss": 0.0, "total_loss": 0.0}
    steps = 0

    for idx, batch in enumerate(batches):
        loss, stats = _compute_batch_losses(
            model,
            fbank,
            batch,
            device,
            prune_range=prune_range,
            simple_loss_scale=simple_loss_scale,
            lambda_l1=lambda_l1,
            encoder_frozen=encoder_frozen,
        )
        scaled = loss / float(grad_accum)
        scaled.backward()

        for k in agg:
            agg[k] += stats[k]
        steps += 1

        if (idx + 1) % grad_accum == 0 or (idx + 1) == len(batches):
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip_norm
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    return {k: round(v / max(1, steps), 5) for k, v in agg.items()}


def save_checkpoint(model, path: Path, meta: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta}, str(path))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml"
    )
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--build-splits-only", action="store_true")
    parser.add_argument("--rebuild-splits", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    split_paths = ensure_disjoint_splits(cfg, force_rebuild=args.rebuild_splits)
    split_summary = json.loads(split_paths["summary"].read_text(encoding="utf-8"))
    print("Splits verified:", json.dumps(split_summary))
    if args.build_splits_only:
        return

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    out_dir = REPO_ROOT / t_cfg["output_dir"]
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    model, sp, audit_cfg = load_vietnote_model(
        track="track_b",
        checkpoint=m_cfg["checkpoint_path"],
        audit_path=m_cfg["audit_path"],
        device=dev,
        mlp_dim=int(m_cfg["mlp_dim"]),
        num_layers=int(m_cfg["num_layers"]),
        dropout=float(m_cfg["dropout"]),
        modality_dropout=float(m_cfg["modality_dropout"]),
        warm_start_from_track_a=True,
    )
    set_batch_count(model, 100000.0)
    fbank = get_fbank_extractor(dev)

    train_rows = prepare_tokenized_items(load_split(split_paths["train"]), sp)
    probing_rows = load_split(split_paths["probing"])
    print(f"Loaded {len(train_rows)} tokenized train utts, {len(probing_rows)} probing utts on {dev}")

    cached_probing_enc: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
    baseline_probe = evaluate_probing_set(
        model, fbank, probing_rows, sp, audit_cfg, dev, cached_encoders=cached_probing_enc
    )
    print("Step-0 Probing (Warm-Start Baseline):", json.dumps(baseline_probe))

    best_score = (
        0.5 * baseline_probe["CS_EN_WER"] + 0.5 * baseline_probe["Overall_WER"]
    )
    best_meta = {"epoch": 0, "stage": "warm_start", "probing": baseline_probe}
    best_path = ckpt_dir / "deep_joiner_best.pt"
    save_checkpoint(model, best_path, best_meta)

    history: List[Dict[str, Any]] = [best_meta]
    lambda_l1 = float(t_cfg["lambda_l1"])
    simple_scale = float(t_cfg["simple_loss_scale"])
    prune_range = int(t_cfg["prune_range"])
    clip_norm = float(t_cfg["grad_clip_norm"])

    # Stage 1: Joiner Warmup
    s1 = t_cfg["stage1"]
    s1_epochs = int(args.stage1_epochs if args.stage1_epochs is not None else s1["epochs"])
    opt1 = _configure_stage1(
        model,
        lr=float(s1["lr"]),
        out_linear_scale=float(s1["output_linear_lr_scale"]),
        weight_decay=float(s1["weight_decay"]),
    )

    for ep in range(1, s1_epochs + 1):
        t0 = time.perf_counter()
        model.encoder_embed.eval()
        model.encoder.eval()
        model.decoder.eval()
        model.joiner.train()

        batches = make_duration_batches(train_rows, int(s1["batch_size"]), rng)
        train_stats = run_epoch(
            model,
            fbank,
            batches,
            opt1,
            dev,
            grad_accum=int(s1["grad_accum"]),
            grad_clip_norm=clip_norm,
            prune_range=prune_range,
            simple_loss_scale=simple_scale,
            lambda_l1=lambda_l1,
            encoder_frozen=True,
        )
        probe_metrics = evaluate_probing_set(
            model, fbank, probing_rows, sp, audit_cfg, dev, cached_encoders=cached_probing_enc
        )
        vi_penalty = max(0.0, probe_metrics["VI_Accent_Macro_WER"] - baseline_probe["VI_Accent_Macro_WER"] - 1.5)
        score = 0.5 * probe_metrics["CS_EN_WER"] + 0.5 * probe_metrics["Overall_WER"] + 2.0 * vi_penalty
        dt = time.perf_counter() - t0
        entry = {
            "stage": "stage1",
            "epoch": ep,
            "elapsed_s": round(dt, 1),
            "train": train_stats,
            "probing": probe_metrics,
            "selection_score": round(score, 3),
        }
        history.append(entry)
        print(
            f"[Stage 1 Ep {ep}/{s1_epochs}] {dt:.1f}s | loss={train_stats['total_loss']:.4f} "
            f"(l1={train_stats['l1_loss']:.4f}) | Probe WER={probe_metrics['Overall_WER']:.2f}% "
            f"CS_EN={probe_metrics['CS_EN_WER']:.2f}% LCR={probe_metrics['LCR']:.2f}% "
            f"VI_Macro={probe_metrics['VI_Accent_Macro_WER']:.2f}%"
        )
        if score <= best_score:
            best_score = score
            save_checkpoint(model, best_path, entry)

    save_checkpoint(model, ckpt_dir / "deep_joiner_stage1.pt", history[-1])

    # Stage 2: Optional Joint Fine-Tuning of top encoder stack + DeepJoinerMLP
    s2 = t_cfg["stage2"]
    s2_epochs = int(args.stage2_epochs if args.stage2_epochs is not None else s2["epochs"])
    if s2_epochs > 0:
        cached_probing_enc.clear()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        # Load best Stage 1 weights before Stage 2
        best_sd = torch.load(str(best_path), map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(best_sd, strict=True)
        opt2 = _configure_stage2(
            model,
            lr=float(s2["lr"]),
            encoder_lr_scale=float(s2["encoder_lr_scale"]),
            unfreeze_stacks=int(s2["unfreeze_encoder_stacks"]),
            out_linear_scale=float(s1["output_linear_lr_scale"]),
            weight_decay=float(s2["weight_decay"]),
        )
        for ep in range(1, s2_epochs + 1):
            t0 = time.perf_counter()
            model.encoder_embed.eval()
            model.decoder.eval()
            for idx_st, enc_st in enumerate(model.encoder.encoders):
                if idx_st >= len(model.encoder.encoders) - int(s2["unfreeze_encoder_stacks"]):
                    enc_st.train()
                else:
                    enc_st.eval()
            model.joiner.train()

            batches = make_duration_batches(train_rows, int(s2["batch_size"]), rng)
            train_stats = run_epoch(
                model,
                fbank,
                batches,
                opt2,
                dev,
                grad_accum=int(s2["grad_accum"]),
                grad_clip_norm=clip_norm,
                prune_range=prune_range,
                simple_loss_scale=simple_scale,
                lambda_l1=lambda_l1,
                encoder_frozen=False,
            )
            # Encoder changed in Stage 2 -> recompute encoder outputs on Probing Set.
            probe_metrics = evaluate_probing_set(
                model, fbank, probing_rows, sp, audit_cfg, dev, cached_encoders=None
            )
            vi_penalty = max(
                0.0, probe_metrics["VI_Accent_Macro_WER"] - baseline_probe["VI_Accent_Macro_WER"] - 1.5
            )
            score = 0.5 * probe_metrics["CS_EN_WER"] + 0.5 * probe_metrics["Overall_WER"] + 2.0 * vi_penalty
            dt = time.perf_counter() - t0
            entry = {
                "stage": "stage2",
                "epoch": ep,
                "elapsed_s": round(dt, 1),
                "train": train_stats,
                "probing": probe_metrics,
                "selection_score": round(score, 3),
            }
            history.append(entry)
            print(
                f"[Stage 2 Ep {ep}/{s2_epochs}] {dt:.1f}s | loss={train_stats['total_loss']:.4f} "
                f"(l1={train_stats['l1_loss']:.4f}) | Probe WER={probe_metrics['Overall_WER']:.2f}% "
                f"CS_EN={probe_metrics['CS_EN_WER']:.2f}% LCR={probe_metrics['LCR']:.2f}% "
                f"VI_Macro={probe_metrics['VI_Accent_Macro_WER']:.2f}%"
            )
            if score <= best_score:
                best_score = score
                save_checkpoint(model, best_path, entry)

    log_path = out_dir / "train_log.json"
    log_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Training complete. Best checkpoint: {best_path}; log: {log_path}")


if __name__ == "__main__":
    main()
