"""Phase 2 (Iteration 2): Multi-Backbone Stage 1 & Stage 2 Training with VI_MONO KL Distillation."""

import argparse
import json
from pathlib import Path
import random
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import k2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import (
    encode_text_for_model,
    get_fbank_extractor,
    greedy_decode_batch,
    load_audio_16k,
    load_backbone_model,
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
    rows: List[Dict[str, Any]], sp, audit_cfg: Dict[str, Any]
) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    unk_id = int(audit_cfg.get("unk_id", -1))
    for r in rows:
        raw_text = r.get("text_tagged", "")
        norm = normalize_transcript(raw_text)
        tokens = encode_text_for_model(sp, raw_text, audit_cfg)
        if not tokens:
            continue
        if unk_id >= 0 and all(t == unk_id for t in tokens):
            raise ValueError(f"All tokens became <unk> for {r.get('id')}: {raw_text!r}")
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


@torch.no_grad()
def precompute_frozen_encoders(
    model,
    fbank,
    rows: List[Dict[str, Any]],
    device: torch.device,
    max_batch_sec: float = 16.0,
) -> Dict[str, Tuple[torch.Tensor, int]]:
    """Run frozen Zipformer encoder once in fp16 CPU cache using duration-capped batches (4 GB VRAM safe)."""
    model.eval()
    sorted_rows = sorted(rows, key=lambda r: float(r.get("duration", 0.0)))
    cache: Dict[str, Tuple[torch.Tensor, int]] = {}
    batches: List[List[Dict[str, Any]]] = []
    cur: List[Dict[str, Any]] = []
    cur_dur = 0.0
    for r in sorted_rows:
        d = max(1.0, float(r.get("duration", 4.0)))
        if cur and (cur_dur + d > max_batch_sec or len(cur) >= 8):
            batches.append(cur)
            cur = [r]
            cur_dur = d
        else:
            cur.append(r)
            cur_dur += d
    if cur:
        batches.append(cur)

    for batch in batches:
        waves = [torch.from_numpy(load_audio_16k(REPO_ROOT / item["audio"])) for item in batch]
        x, x_lens = fbank(waves)
        enc_out, enc_lens = model.forward_encoder(x.to(device), x_lens.to(device))
        for i, item in enumerate(batch):
            L = int(enc_lens[i].item())
            cache[item["id"]] = (enc_out[i, :L].detach().half().cpu(), L)
        del x, x_lens, enc_out, enc_lens
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


def _pad_cached_encoders(
    batch: List[Dict[str, Any]],
    cached_encoders: Dict[str, Tuple[torch.Tensor, int]],
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    encs = [cached_encoders[item["id"]][0] for item in batch]
    lens = [cached_encoders[item["id"]][1] for item in batch]
    max_t = max(lens)
    dim = encs[0].shape[-1]
    padded = torch.zeros((len(batch), max_t, dim), dtype=torch.float32, device=device)
    for i, (e, L) in enumerate(zip(encs, lens)):
        padded[i, :L] = e.to(device=device, dtype=torch.float32)
    lens_t = torch.tensor(lens, dtype=torch.int64, device=device)
    return padded, lens_t


def _compute_batch_losses(
    model,
    fbank,
    batch: List[Dict[str, Any]],
    device: torch.device,
    prune_range: int,
    simple_loss_scale: float,
    lambda_l1: float,
    lambda_kl: float,
    kl_temp: float,
    encoder_frozen: bool,
    cached_train_enc: Optional[Dict[str, Tuple[torch.Tensor, int]]] = None,
    lambda_delta_vi: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    from icefall.utils import add_sos

    y = k2.RaggedTensor([item["tokens"] for item in batch])
    blank_id = model.decoder.blank_id

    if encoder_frozen:
        with torch.no_grad():
            if cached_train_enc is not None:
                encoder_out, encoder_out_lens = _pad_cached_encoders(batch, cached_train_enc, device)
            else:
                waves = [torch.from_numpy(load_audio_16k(REPO_ROOT / item["audio"])) for item in batch]
                x, x_lens = fbank(waves)
                encoder_out, encoder_out_lens = model.forward_encoder(x.to(device), x_lens.to(device))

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

        logits_student, z0, delta = model.joiner.forward_with_base(am_pruned, lm_pruned, project_input=False)
        pruned_loss = k2.rnnt_loss_pruned(
            logits=logits_student.float(),
            symbols=y_padded,
            ranges=ranges,
            termination_symbol=blank_id,
            boundary=boundary,
            reduction="sum",
        )

        # Zero-extra-VRAM exact Track A teacher logits & masked residual Delta-L2 on VI_MONO frames
        vi_mask = torch.tensor(
            [item.get("stratum") == "S_VI_ACCENT" for item in batch],
            dtype=torch.bool,
            device=device,
        )
        cs_mask = ~vi_mask
        t_max = logits_student.size(1)
        valid_frame_mask = torch.arange(t_max, device=device)[None, :] < encoder_out_lens[:, None]
        valid_mask_3d = valid_frame_mask.unsqueeze(-1).expand(-1, -1, logits_student.size(2)).float()

        has_vi = bool(vi_mask.any().item())
        has_cs = bool(cs_mask.any().item())
        if lambda_kl > 0.0 and has_vi:
            with torch.no_grad():
                logits_teacher = model.joiner.output_linear(z0.detach())
            t_kd = float(kl_temp)
            log_p_s = F.log_softmax(logits_student[vi_mask].float() / t_kd, dim=-1)
            p_t = F.softmax(logits_teacher[vi_mask].float() / t_kd, dim=-1)
            kl_tok = (t_kd ** 2) * F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
            loss_kl = (kl_tok * valid_mask_3d[vi_mask]).sum() / (valid_mask_3d[vi_mask].sum() + 1e-6)
        else:
            loss_kl = logits_student.new_tensor(0.0)

        if lambda_delta_vi > 0.0 and has_vi:
            delta_sq = (delta[vi_mask].float() ** 2).sum(dim=-1)
            loss_delta_vi = (delta_sq * valid_mask_3d[vi_mask]).sum() / (valid_mask_3d[vi_mask].sum() + 1e-6)
        else:
            loss_delta_vi = logits_student.new_tensor(0.0)

        delta_l2 = delta.detach().float().norm(dim=-1)
        vi_delta_norm = (
            float(((delta_l2[vi_mask] * valid_mask_3d[vi_mask]).sum() / (valid_mask_3d[vi_mask].sum() + 1e-6)).item())
            if has_vi
            else None
        )
        cs_delta_norm = (
            float(((delta_l2[cs_mask] * valid_mask_3d[cs_mask]).sum() / (valid_mask_3d[cs_mask].sum() + 1e-6)).item())
            if has_cs
            else None
        )
    else:
        waves = [torch.from_numpy(load_audio_16k(REPO_ROOT / item["audio"])) for item in batch]
        x, x_lens = fbank(waves)
        x = x.to(device)
        x_lens = x_lens.to(device)
        simple_loss, pruned_loss, _, _, _ = model(x=x, x_lens=x_lens, y=y, prune_range=prune_range)
        loss_kl = pruned_loss.new_tensor(0.0)
        loss_delta_vi = pruned_loss.new_tensor(0.0)
        vi_delta_norm = None
        cs_delta_norm = None

    num_tokens = float(sum(len(item["tokens"]) for item in batch))
    norm_denom = max(1.0, num_tokens)

    l1_loss = model.joiner.get_l1_sparsity_loss()
    rnnt_norm = (pruned_loss + simple_loss_scale * simple_loss) / norm_denom
    total_loss = rnnt_norm + lambda_kl * loss_kl + lambda_delta_vi * loss_delta_vi + lambda_l1 * l1_loss

    stats = {
        "pruned_loss": float(pruned_loss.detach().item() / norm_denom),
        "simple_loss": float(simple_loss.detach().item() / norm_denom),
        "kl_loss": float(loss_kl.detach().item()),
        "delta_vi_loss": float(loss_delta_vi.detach().item()),
        "l1_loss": float(l1_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "vi_delta_norm": vi_delta_norm,
        "cs_delta_norm": cs_delta_norm,
    }
    return total_loss, stats


def _configure_stage1(
    model,
    lr: float,
    out_linear_scale: float,
    weight_decay: float,
    freeze_output_linear: bool = True,
):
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
        elif name.startswith("output_linear.") and not freeze_output_linear and out_linear_scale > 0.0:
            param.requires_grad_(True)
            out_params.append(param)

    param_groups = [{"params": main_params, "lr": lr, "weight_decay": weight_decay}]
    if out_params:
        param_groups.append({"params": out_params, "lr": lr * out_linear_scale, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


def _configure_stage2(
    model,
    lr: float,
    encoder_lr_scale: float,
    unfreeze_stacks: int,
    out_linear_scale: float,
    weight_decay: float,
    freeze_output_linear: bool = True,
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
            if not freeze_output_linear and out_linear_scale > 0.0:
                out_params.append(param)
            else:
                param.requires_grad_(False)
        else:
            joiner_params.append(param)

    param_groups = [
        {"params": joiner_params, "lr": lr, "weight_decay": weight_decay},
        {"params": enc_params, "lr": lr * encoder_lr_scale, "weight_decay": weight_decay},
    ]
    if out_params:
        param_groups.append({"params": out_params, "lr": lr * out_linear_scale, "weight_decay": weight_decay})
    return torch.optim.AdamW(param_groups)


@torch.no_grad()
def evaluate_probing_set(
    model,
    fbank,
    probing_rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    cached_encoders: Optional[Dict[str, Tuple[torch.Tensor, int]]] = None,
    decode_batch_size: int = 32,
) -> Dict[str, Any]:
    model.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    if cached_encoders is not None and all(r["id"] in cached_encoders for r in probing_rows):
        enc_list = [
            (
                cached_encoders[r["id"]][0].to(device=device, dtype=torch.float32).unsqueeze(0),
                torch.tensor([cached_encoders[r["id"]][1]], dtype=torch.int64, device=device),
            )
            for r in probing_rows
        ]
    else:
        enc_list = []
        for r in probing_rows:
            wav = load_audio_16k(REPO_ROOT / r["audio"])
            x, x_lens = fbank([torch.from_numpy(wav)])
            enc, enc_lens = model.forward_encoder(x.to(device), x_lens.to(device))
            enc_list.append((enc, enc_lens))
            if cached_encoders is not None:
                L = int(enc_lens[0].item())
                cached_encoders[r["id"]] = (enc[0, :L].detach().half().cpu(), L)

    hyp_texts: List[str] = []
    for start in range(0, len(probing_rows), decode_batch_size):
        end = min(len(probing_rows), start + decode_batch_size)
        texts, _ = greedy_decode_batch(
            model,
            enc_list[start:end],
            sp,
            device,
            blank_id=blank_id,
            context_size=ctx_size,
        )
        hyp_texts.extend(texts)

    records = [
        {
            **row,
            "hyp_text": hyp,
            "encode_ms": 0.0,
            "decode_ms": 0.0,
            "chunk_latencies_ms": [],
            "mean_blank_logit_drift": 0.0,
        }
        for row, hyp in zip(probing_rows, hyp_texts)
    ]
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
    lambda_kl: float,
    kl_temp: float,
    encoder_frozen: bool,
    cached_train_enc: Optional[Dict[str, Tuple[torch.Tensor, int]]] = None,
    lambda_delta_vi: float = 0.0,
) -> Dict[str, float]:
    optimizer.zero_grad(set_to_none=True)
    agg = {"pruned_loss": 0.0, "simple_loss": 0.0, "kl_loss": 0.0, "delta_vi_loss": 0.0, "l1_loss": 0.0, "total_loss": 0.0}
    steps = 0
    vi_norms: List[float] = []
    cs_norms: List[float] = []

    for idx, batch in enumerate(batches):
        loss, stats = _compute_batch_losses(
            model,
            fbank,
            batch,
            device,
            prune_range=prune_range,
            simple_loss_scale=simple_loss_scale,
            lambda_l1=lambda_l1,
            lambda_kl=lambda_kl,
            kl_temp=kl_temp,
            encoder_frozen=encoder_frozen,
            cached_train_enc=cached_train_enc,
            lambda_delta_vi=lambda_delta_vi,
        )
        scaled = loss / float(grad_accum)
        scaled.backward()

        for k in agg:
            agg[k] += float(stats[k])
        if stats["vi_delta_norm"] is not None:
            vi_norms.append(float(stats["vi_delta_norm"]))
        if stats["cs_delta_norm"] is not None:
            cs_norms.append(float(stats["cs_delta_norm"]))
        steps += 1

        if (idx + 1) % grad_accum == 0 or (idx + 1) == len(batches):
            torch.nn.utils.clip_grad_norm_(
                [p for p in model.parameters() if p.requires_grad], grad_clip_norm
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    out = {k: round(v / max(1, steps), 5) for k, v in agg.items()}
    mean_vi = float(np.mean(vi_norms)) if vi_norms else 0.0
    mean_cs = float(np.mean(cs_norms)) if cs_norms else 0.0
    out["mean_delta_norm_vi"] = round(mean_vi, 5)
    out["mean_delta_norm_cs"] = round(mean_cs, 5)
    out["delta_norm_ratio_vi_over_cs"] = round(mean_vi / max(1e-6, mean_cs), 4) if mean_cs > 0 else 0.0
    return out


def save_checkpoint(model, path: Path, meta: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "meta": meta}, str(path))


def train_single_config(
    *,
    model_tag: str,
    cfg: Dict[str, Any],
    device: torch.device,
    mlp_dim: int,
    num_layers: int,
    dropout: float,
    lambda_kl: float,
    kl_temp: float,
    stage1_epochs: int,
    stage2_epochs: int,
    train_rows: List[Dict[str, Any]],
    probing_rows: List[Dict[str, Any]],
    cached_train_enc: Dict[str, Tuple[torch.Tensor, int]],
    cached_probing_enc: Dict[str, Tuple[torch.Tensor, int]],
    baseline_probe: Dict[str, Any],
    best_ckpt_path: Path,
    stage1_ckpt_path: Path,
    train_log_path: Optional[Path] = None,
    lambda_delta_vi: float = 0.0,
    max_vi_reg_override: Optional[float] = None,
) -> Dict[str, Any]:
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = random.Random(seed)

    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    max_vi_reg = float(
        max_vi_reg_override
        if max_vi_reg_override is not None
        else t_cfg.get("probing_vi_max_regression_pct", 0.30)
    )
    freeze_out = bool(t_cfg.get("freeze_output_linear_stage1", True))
    lambda_l1 = float(t_cfg["lambda_l1"])
    simple_scale = float(t_cfg["simple_loss_scale"])
    prune_range = int(t_cfg["prune_range"])
    clip_norm = float(t_cfg["grad_clip_norm"])

    model, sp, audit_cfg = load_backbone_model(
        model_tag=model_tag,
        track="track_b",
        device=device,
        mlp_dim=mlp_dim,
        num_layers=num_layers,
        dropout=dropout,
        modality_dropout=float(m_cfg["modality_dropout"]),
        warm_start_from_track_a=True,
    )
    set_batch_count(model, 100000.0)
    fbank = get_fbank_extractor(device)

    base_score = 0.5 * baseline_probe["Overall_WER"] + 0.5 * baseline_probe["CS_EN_WER"]
    best_gated_score: Optional[float] = None
    best_gated_entry: Optional[Dict[str, Any]] = None
    best_any_score = base_score
    best_any_entry: Dict[str, Any] = {
        "model_tag": model_tag,
        "mlp_dim": mlp_dim,
        "num_layers": num_layers,
        "dropout": dropout,
        "lambda_kl": lambda_kl,
        "lambda_delta_vi": lambda_delta_vi,
        "kl_temp": kl_temp,
        "epoch": 0,
        "stage": "warm_start",
        "passed_vi_gate": True,
        "probing": baseline_probe,
        "selection_score": round(base_score, 4),
    }

    # Initialize best_ckpt with Step 0 (or overwrite once a valid gated epoch beats Step 0)
    save_checkpoint(model, best_ckpt_path, best_any_entry)

    history: List[Dict[str, Any]] = [best_any_entry]
    s1 = t_cfg["stage1"]
    opt1 = _configure_stage1(
        model,
        lr=float(s1["lr"]),
        out_linear_scale=float(s1.get("output_linear_lr_scale", 0.0)),
        weight_decay=float(s1["weight_decay"]),
        freeze_output_linear=freeze_out,
    )

    for ep in range(1, stage1_epochs + 1):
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
            device,
            grad_accum=int(s1["grad_accum"]),
            grad_clip_norm=clip_norm,
            prune_range=prune_range,
            simple_loss_scale=simple_scale,
            lambda_l1=lambda_l1,
            lambda_kl=lambda_kl,
            kl_temp=kl_temp,
            encoder_frozen=True,
            cached_train_enc=cached_train_enc,
            lambda_delta_vi=lambda_delta_vi,
        )
        probe_metrics = evaluate_probing_set(
            model, fbank, probing_rows, sp, audit_cfg, device, cached_encoders=cached_probing_enc
        )
        vi_delta = probe_metrics["VI_Accent_Macro_WER"] - baseline_probe["VI_Accent_Macro_WER"]
        passed_gate = vi_delta <= max_vi_reg
        score = 0.5 * probe_metrics["Overall_WER"] + 0.5 * probe_metrics["CS_EN_WER"]
        dt = time.perf_counter() - t0
        entry = {
            "model_tag": model_tag,
            "mlp_dim": mlp_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "lambda_kl": lambda_kl,
            "lambda_delta_vi": lambda_delta_vi,
            "kl_temp": kl_temp,
            "stage": "stage1",
            "epoch": ep,
            "elapsed_s": round(dt, 1),
            "train": train_stats,
            "probing": probe_metrics,
            "vi_macro_delta": round(vi_delta, 4),
            "passed_vi_gate": passed_gate,
            "selection_score": round(score, 4),
        }
        history.append(entry)
        gate_str = "PASS" if passed_gate else f"FAIL(+{vi_delta:.2f}%)"
        print(
            f"[{model_tag} dim={mlp_dim} kl={lambda_kl} dvi={lambda_delta_vi} Ep {ep}/{stage1_epochs}] {dt:.1f}s | "
            f"loss={train_stats['total_loss']:.4f} kl={train_stats['kl_loss']:.4f} "
            f"d_vi={train_stats['mean_delta_norm_vi']:.3f} d_cs={train_stats['mean_delta_norm_cs']:.3f} | "
            f"Probe WER={probe_metrics['Overall_WER']:.2f}% CS_EN={probe_metrics['CS_EN_WER']:.2f}% "
            f"LCR_ext={probe_metrics['LCR_extended']:.2f}% VI_Macro={probe_metrics['VI_Accent_Macro_WER']:.2f}% "
            f"[{gate_str}]"
        )
        if passed_gate and (best_gated_score is None or score < best_gated_score):
            best_gated_score = score
            best_gated_entry = entry
            save_checkpoint(model, best_ckpt_path, entry)
        if score < best_any_score:
            best_any_score = score
            best_any_entry = entry

    save_checkpoint(model, stage1_ckpt_path, history[-1])

    # Optional Stage 2
    s2 = t_cfg["stage2"]
    if stage2_epochs > 0:
        best_sd = torch.load(str(best_ckpt_path), map_location="cpu", weights_only=False)["model"]
        model.load_state_dict(best_sd, strict=True)
        opt2 = _configure_stage2(
            model,
            lr=float(s2["lr"]),
            encoder_lr_scale=float(s2["encoder_lr_scale"]),
            unfreeze_stacks=int(s2["unfreeze_encoder_stacks"]),
            out_linear_scale=float(s1.get("output_linear_lr_scale", 0.0)),
            weight_decay=float(s2["weight_decay"]),
            freeze_output_linear=freeze_out,
        )
        for ep in range(1, stage2_epochs + 1):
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
                device,
                grad_accum=int(s2["grad_accum"]),
                grad_clip_norm=clip_norm,
                prune_range=prune_range,
                simple_loss_scale=simple_scale,
                lambda_l1=lambda_l1,
                lambda_kl=0.0,
                kl_temp=kl_temp,
                encoder_frozen=False,
                cached_train_enc=None,
            )
            probe_metrics = evaluate_probing_set(
                model, fbank, probing_rows, sp, audit_cfg, device, cached_encoders=None
            )
            vi_delta = probe_metrics["VI_Accent_Macro_WER"] - baseline_probe["VI_Accent_Macro_WER"]
            passed_gate = vi_delta <= max_vi_reg
            score = 0.5 * probe_metrics["Overall_WER"] + 0.5 * probe_metrics["CS_EN_WER"]
            dt = time.perf_counter() - t0
            entry = {
                "model_tag": model_tag,
                "mlp_dim": mlp_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "lambda_kl": lambda_kl,
                "kl_temp": kl_temp,
                "stage": "stage2",
                "epoch": ep,
                "elapsed_s": round(dt, 1),
                "train": train_stats,
                "probing": probe_metrics,
                "vi_macro_delta": round(vi_delta, 4),
                "passed_vi_gate": passed_gate,
                "selection_score": round(score, 4),
            }
            history.append(entry)
            if passed_gate and (best_gated_score is None or score < best_gated_score):
                best_gated_score = score
                best_gated_entry = entry
                save_checkpoint(model, best_ckpt_path, entry)

    if train_log_path is not None:
        train_log_path.parent.mkdir(parents=True, exist_ok=True)
        train_log_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "mlp_dim": mlp_dim,
        "lambda_kl": lambda_kl,
        "lambda_delta_vi": lambda_delta_vi,
        "best_gated": best_gated_entry,
        "best_any": best_any_entry,
        "checkpoint": str(best_ckpt_path.relative_to(REPO_ROOT).as_posix()),
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--model-tag", choices=["vietnote78", "gipformer15"], default="vietnote78")
    parser.add_argument("--mlp-dim", type=int, default=None)
    parser.add_argument("--lambda-kl", type=float, default=None)
    parser.add_argument("--lambda-delta-vi", type=float, default=0.0)
    parser.add_argument("--sweep-delta-vi", action="store_true")
    parser.add_argument("--max-vi-reg", type=float, default=None)
    parser.add_argument("--output-ckpt-name", type=str, default="deep_joiner_best.pt")
    parser.add_argument("--log-suffix", type=str, default="")
    parser.add_argument("--kl-temp", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--stage1-epochs", type=int, default=None)
    parser.add_argument("--stage2-epochs", type=int, default=None)
    parser.add_argument("--ablate", action="store_true")
    parser.add_argument("--build-splits-only", action="store_true")
    parser.add_argument("--rebuild-splits", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    cfg = load_experiment_config(args.config)
    split_paths = ensure_disjoint_splits(cfg, force_rebuild=args.rebuild_splits)
    split_summary = json.loads(split_paths["summary"].read_text(encoding="utf-8"))
    print("Splits verified:", json.dumps(split_summary))
    if args.build_splits_only:
        return

    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    m_cfg = cfg["model"]
    t_cfg = cfg["training"]
    out_dir = REPO_ROOT / t_cfg["output_dir"] / args.model_tag
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mlp_dim = int(args.mlp_dim if args.mlp_dim is not None else m_cfg["mlp_dim"])
    num_layers = int(m_cfg["num_layers"])
    dropout = float(args.dropout if args.dropout is not None else m_cfg["dropout"])
    kl_temp = float(args.kl_temp if args.kl_temp is not None else t_cfg.get("kl_temp", 2.0))
    lambda_kl = float(args.lambda_kl if args.lambda_kl is not None else t_cfg.get("ablation_lambda_kl", [0.5])[0])
    s1_epochs = int(args.stage1_epochs if args.stage1_epochs is not None else t_cfg["stage1"]["epochs"])
    s2_epochs = int(args.stage2_epochs if args.stage2_epochs is not None else t_cfg["stage2"]["epochs"])

    # Pre-cache frozen Track A encoder outputs once for Train & Probing
    base_model, sp, audit_cfg = load_backbone_model(
        model_tag=args.model_tag,
        track="track_a",
        device=dev,
    )
    set_batch_count(base_model, 100000.0)
    fbank = get_fbank_extractor(dev)

    train_rows = prepare_tokenized_items(load_split(split_paths["train"]), sp, audit_cfg)
    probing_rows = load_split(split_paths["probing"])
    print(f"[{args.model_tag}] Pre-caching frozen encoder outputs for {len(train_rows)} train + {len(probing_rows)} probing utts on {dev}...")
    t_cache = time.perf_counter()
    cached_train_enc = precompute_frozen_encoders(base_model, fbank, train_rows, dev)
    cached_probing_enc = precompute_frozen_encoders(base_model, fbank, probing_rows, dev)
    baseline_probe = evaluate_probing_set(
        base_model, fbank, probing_rows, sp, audit_cfg, dev, cached_encoders=cached_probing_enc
    )
    del base_model
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[{args.model_tag}] Cached in {time.perf_counter() - t_cache:.1f}s | Step-0 Track A Probing: {json.dumps(baseline_probe)}")

    if args.ablate:
        kl_grid = [float(v) for v in t_cfg.get("ablation_lambda_kl", [0.5, 1.0])]
        dim_grid = [int(d) for d in t_cfg.get("ablation_mlp_dims", [1024, 2048])]
        ablation_runs = []
        best_winner = None
        best_winner_score = None

        for dim_val in dim_grid:
            for kl_val in kl_grid:
                tag_slug = f"ablate_dim{dim_val}_kl{str(kl_val).replace('.', 'p')}"
                res = train_single_config(
                    model_tag=args.model_tag,
                    cfg=cfg,
                    device=dev,
                    mlp_dim=dim_val,
                    num_layers=num_layers,
                    dropout=dropout,
                    lambda_kl=kl_val,
                    kl_temp=kl_temp,
                    stage1_epochs=s1_epochs,
                    stage2_epochs=0,
                    train_rows=train_rows,
                    probing_rows=probing_rows,
                    cached_train_enc=cached_train_enc,
                    cached_probing_enc=cached_probing_enc,
                    baseline_probe=baseline_probe,
                    best_ckpt_path=ckpt_dir / f"{tag_slug}_best.pt",
                    stage1_ckpt_path=ckpt_dir / f"{tag_slug}_last.pt",
                    train_log_path=out_dir / f"train_log_{tag_slug}.json",
                )
                ablation_runs.append(
                    {
                        "mlp_dim": dim_val,
                        "lambda_kl": kl_val,
                        "checkpoint": res["checkpoint"],
                        "best_gated": res["best_gated"],
                        "best_any": res["best_any"],
                    }
                )
                gated = res["best_gated"]
                if gated is not None:
                    sc = float(gated["selection_score"])
                    if best_winner_score is None or sc < best_winner_score:
                        best_winner_score = sc
                        best_winner = res

        best_path = ckpt_dir / "deep_joiner_best.pt"
        if best_winner is not None:
            src_ckpt = REPO_ROOT / best_winner["checkpoint"]
            shutil.copy2(str(src_ckpt), str(best_path))
            (out_dir / "train_log.json").write_text(
                json.dumps(best_winner["history"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            winner_summary = {
                "mlp_dim": best_winner["mlp_dim"],
                "lambda_kl": best_winner["lambda_kl"],
                "best_gated": best_winner["best_gated"],
            }
        else:
            winner_summary = None
            print(f"[{args.model_tag}] WARNING: No ablation run satisfied the VI_Macro <= +{t_cfg.get('probing_vi_max_regression_pct', 0.30)}% gate!")

        summary_payload = {
            "model_tag": args.model_tag,
            "baseline_probing": baseline_probe,
            "runs": ablation_runs,
            "winner": winner_summary,
        }
        summary_path = out_dir / "ablation_summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[{args.model_tag}] Ablation complete -> {summary_path} | Winner={json.dumps(winner_summary)}")
    elif args.sweep_delta_vi:
        delta_grid = [0.05, 0.2, 0.5]
        sweep_runs = []
        best_winner = None
        best_winner_score = None
        eff_max_vi = float(args.max_vi_reg if args.max_vi_reg is not None else t_cfg.get("probing_vi_max_regression_pct", 0.30))

        for dvi in delta_grid:
            tag_slug = f"delta_vi_{str(dvi).replace('.', 'p')}{args.log_suffix}"
            res = train_single_config(
                model_tag=args.model_tag,
                cfg=cfg,
                device=dev,
                mlp_dim=mlp_dim,
                num_layers=num_layers,
                dropout=dropout,
                lambda_kl=lambda_kl,
                kl_temp=kl_temp,
                stage1_epochs=s1_epochs,
                stage2_epochs=0,
                train_rows=train_rows,
                probing_rows=probing_rows,
                cached_train_enc=cached_train_enc,
                cached_probing_enc=cached_probing_enc,
                baseline_probe=baseline_probe,
                best_ckpt_path=ckpt_dir / f"{tag_slug}_best.pt",
                stage1_ckpt_path=ckpt_dir / f"{tag_slug}_last.pt",
                train_log_path=out_dir / f"train_log_{tag_slug}.json",
                lambda_delta_vi=float(dvi),
                max_vi_reg_override=eff_max_vi,
            )
            sweep_runs.append(
                {
                    "lambda_delta_vi": float(dvi),
                    "checkpoint": res["checkpoint"],
                    "best_gated": res["best_gated"],
                    "best_any": res["best_any"],
                }
            )
            gated = res["best_gated"]
            if gated is not None:
                sc = float(gated["selection_score"])
                if best_winner_score is None or sc < best_winner_score:
                    best_winner_score = sc
                    best_winner = res

        best_path = ckpt_dir / args.output_ckpt_name
        if best_winner is not None:
            shutil.copy2(str(REPO_ROOT / best_winner["checkpoint"]), str(best_path))
            (out_dir / f"train_log{args.log_suffix}.json").write_text(
                json.dumps(best_winner["history"], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
            winner_summary = {
                "mlp_dim": best_winner["mlp_dim"],
                "lambda_kl": best_winner["lambda_kl"],
                "lambda_delta_vi": best_winner["lambda_delta_vi"],
                "best_gated": best_winner["best_gated"],
            }
        else:
            winner_summary = None
            print(f"[{args.model_tag}] WARNING: No delta_vi run satisfied VI_Macro <= +{eff_max_vi}% gate!")

        summary_payload = {
            "model_tag": args.model_tag,
            "max_vi_reg": eff_max_vi,
            "baseline_probing": baseline_probe,
            "runs": sweep_runs,
            "winner": winner_summary,
        }
        summary_path = out_dir / "delta_vi_sweep_summary.json"
        summary_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[{args.model_tag}] Delta-VI sweep complete -> {summary_path} | Winner={json.dumps(winner_summary)}")
    else:
        res = train_single_config(
            model_tag=args.model_tag,
            cfg=cfg,
            device=dev,
            mlp_dim=mlp_dim,
            num_layers=num_layers,
            dropout=dropout,
            lambda_kl=lambda_kl,
            kl_temp=kl_temp,
            stage1_epochs=s1_epochs,
            stage2_epochs=s2_epochs,
            train_rows=train_rows,
            probing_rows=probing_rows,
            cached_train_enc=cached_train_enc,
            cached_probing_enc=cached_probing_enc,
            baseline_probe=baseline_probe,
            best_ckpt_path=ckpt_dir / args.output_ckpt_name,
            stage1_ckpt_path=ckpt_dir / f"deep_joiner_stage1{args.log_suffix}.pt",
            train_log_path=out_dir / f"train_log{args.log_suffix}.json",
            lambda_delta_vi=float(args.lambda_delta_vi),
            max_vi_reg_override=args.max_vi_reg,
        )
        print(
            f"[{args.model_tag}] Training complete. Best gated: {json.dumps(res['best_gated'])}; "
            f"Best any: {json.dumps(res['best_any'])}"
        )


if __name__ == "__main__":
    main()
