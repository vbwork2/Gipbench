"""Isolated training script for ViP-VL zero-overhead ablation (M1 MLWS, M2 Dialect Sampler, M3 RF-Mask)."""

import argparse
import json
from pathlib import Path
import random
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import k2
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.vipvl_ablation.dialect_sampler import DialectBalancedSampler, load_cluster_assignments
from experiments.vipvl_ablation.mlws import (
    DEFAULT_TAP_STACKS,
    MultiLayerWeightedSum,
    extract_multilayer_offline,
    get_mlws_layer_dims,
)
from experiments.vipvl_ablation.rf_mask import PreSubsamplingRFMask, StructuredTimeBlockMask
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
    jittered = sorted(items, key=lambda x: float(x.get("duration", 4.0)) + rng.uniform(-0.8, 0.8))
    batches = [jittered[i : i + batch_size] for i in range(0, len(jittered), batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def precompute_encoder_cache(
    model,
    fbank,
    rows: List[Dict[str, Any]],
    device: torch.device,
    use_mlws: bool = False,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
    max_batch_sec: float = 16.0,
) -> Dict[str, Tuple[List[torch.Tensor], int]]:
    """Cache fp16 encoder layer outputs on CPU once for Stage 1 training & probing."""
    model.eval()
    sorted_rows = sorted(rows, key=lambda r: float(r.get("duration", 0.0)))
    cache: Dict[str, Tuple[List[torch.Tensor], int]] = {}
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
        if use_mlws:
            tapped, _, enc_lens = extract_multilayer_offline(
                model, x.to(device), x_lens.to(device), tap_stacks=tap_stacks
            )
            for i, item in enumerate(batch):
                L = int(enc_lens[i].item())
                cache[item["id"]] = ([t[i, :L].detach().half().cpu() for t in tapped], L)
            del tapped, enc_lens
        else:
            enc_out, enc_lens = model.forward_encoder(x.to(device), x_lens.to(device))
            for i, item in enumerate(batch):
                L = int(enc_lens[i].item())
                cache[item["id"]] = ([enc_out[i, :L].detach().half().cpu()], L)
            del enc_out, enc_lens
        del x, x_lens
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return cache


def _pad_cached_layers(
    batch: List[Dict[str, Any]],
    cached_encoders: Dict[str, Tuple[List[torch.Tensor], int]],
    device: torch.device,
) -> Tuple[List[torch.Tensor], torch.Tensor]:
    n_layers = len(cached_encoders[batch[0]["id"]][0])
    lens = [cached_encoders[item["id"]][1] for item in batch]
    max_t = max(lens)
    bsz = len(batch)
    padded_layers: List[torch.Tensor] = []
    for k in range(n_layers):
        dim_k = int(cached_encoders[batch[0]["id"]][0][k].shape[-1])
        buf = torch.zeros((bsz, max_t, dim_k), dtype=torch.float32, device=device)
        for i, item in enumerate(batch):
            L = lens[i]
            buf[i, :L] = cached_encoders[item["id"]][0][k].to(device=device, dtype=torch.float32)
        padded_layers.append(buf)
    lens_t = torch.tensor(lens, dtype=torch.int64, device=device)
    return padded_layers, lens_t


def compute_ablation_batch_losses(
    model,
    fbank,
    batch: List[Dict[str, Any]],
    device: torch.device,
    *,
    prune_range: int,
    simple_loss_scale: float,
    lambda_l1: float,
    lambda_kl: float,
    kl_temp: float,
    lambda_delta_vi: float,
    encoder_frozen: bool,
    cached_train_enc: Optional[Dict[str, Tuple[List[torch.Tensor], int]]] = None,
    mlws: Optional[MultiLayerWeightedSum] = None,
    rf_mask: Optional[StructuredTimeBlockMask] = None,
    pre_rf_mask: Optional[PreSubsamplingRFMask] = None,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
    mlws_alpha_l2: float = 0.0,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    from icefall.utils import add_sos

    y = k2.RaggedTensor([item["tokens"] for item in batch])
    blank_id = model.decoder.blank_id

    if encoder_frozen:
        with torch.no_grad():
            if cached_train_enc is not None:
                h_layers, encoder_out_lens = _pad_cached_layers(batch, cached_train_enc, device)
            else:
                waves = [torch.from_numpy(load_audio_16k(REPO_ROOT / item["audio"])) for item in batch]
                x, x_lens = fbank(waves)
                if mlws is not None:
                    h_layers, _, encoder_out_lens = extract_multilayer_offline(
                        model, x.to(device), x_lens.to(device), tap_stacks=tap_stacks
                    )
                else:
                    enc_out, encoder_out_lens = model.forward_encoder(x.to(device), x_lens.to(device))
                    h_layers = [enc_out]

            h_last_clean = h_layers[-1]
            sos_y = add_sos(y, sos_id=blank_id)
            sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id).to(device)
            decoder_out = model.decoder(sos_y_padded)
            y_padded = y.pad(mode="constant", padding_value=0).to(torch.int64).to(device)
            row_splits = y.shape.row_splits(1)
            y_lens = (row_splits[1:] - row_splits[:-1]).to(device)

            boundary = torch.zeros((h_last_clean.size(0), 4), dtype=torch.int64, device=device)
            boundary[:, 2] = y_lens
            boundary[:, 3] = encoder_out_lens

            # Anchor simple_loss, pruning coordinates, and VI_MONO teacher strictly on clean h_last.
            lm_simple = model.simple_lm_proj(decoder_out)
            am_simple = model.simple_am_proj(h_last_clean)
            simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
                lm=lm_simple.float(),
                am=am_simple.float(),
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
            am_base_pruned, lm_base_pruned = k2.do_rnnt_pruning(
                am=model.joiner.encoder_proj(h_last_clean),
                lm=model.joiner.decoder_proj(decoder_out),
                ranges=ranges,
            )
            z0_anchor = torch.tanh(am_base_pruned + lm_base_pruned)
            logits_teacher = model.joiner.output_linear(z0_anchor)

        # Student path: M1 MLWS -> M3 RF-Mask -> Joiner encoder_proj -> DeepJoinerMLP.
        h_student = mlws(h_layers) if mlws is not None else h_last_clean
        if rf_mask is not None:
            h_student, _ = rf_mask(h_student, encoder_out_lens)

        if mlws is not None or rf_mask is not None:
            am_pruned, lm_pruned = k2.do_rnnt_pruning(
                am=model.joiner.encoder_proj(h_student),
                lm=model.joiner.decoder_proj(decoder_out),
                ranges=ranges,
            )
        else:
            am_pruned, lm_pruned = am_base_pruned, lm_base_pruned

        logits_student, z0_student, delta_mlp = model.joiner.forward_with_base(
            am_pruned, lm_pruned, project_input=False
        )
        pruned_loss = k2.rnnt_loss_pruned(
            logits=logits_student.float(),
            symbols=y_padded,
            ranges=ranges,
            termination_symbol=blank_id,
            boundary=boundary,
            reduction="sum",
        )
    else:
        # Unfrozen encoder path (Stage 2 if enabled): clean anchor on frozen copy is omitted here,
        # pre-subsampling RF-Mask applies 80-160ms spans before encoder.
        waves = [torch.from_numpy(load_audio_16k(REPO_ROOT / item["audio"])) for item in batch]
        x, x_lens = fbank(waves)
        x = x.to(device)
        x_lens = x_lens.to(device)
        if pre_rf_mask is not None:
            x, _ = pre_rf_mask(x, x_lens)
        if mlws is not None:
            h_layers, h_last_clean, encoder_out_lens = extract_multilayer_offline(
                model, x, x_lens, tap_stacks=tap_stacks
            )
            h_student = mlws(h_layers)
        else:
            h_last_clean, encoder_out_lens = model.forward_encoder(x, x_lens)
            h_student = h_last_clean
        if rf_mask is not None:
            h_student, _ = rf_mask(h_student, encoder_out_lens)

        sos_y = add_sos(y, sos_id=blank_id)
        sos_y_padded = sos_y.pad(mode="constant", padding_value=blank_id).to(device)
        decoder_out = model.decoder(sos_y_padded)
        y_padded = y.pad(mode="constant", padding_value=0).to(torch.int64).to(device)
        row_splits = y.shape.row_splits(1)
        y_lens = (row_splits[1:] - row_splits[:-1]).to(device)
        boundary = torch.zeros((h_last_clean.size(0), 4), dtype=torch.int64, device=device)
        boundary[:, 2] = y_lens
        boundary[:, 3] = encoder_out_lens

        simple_loss, (px_grad, py_grad) = k2.rnnt_loss_smoothed(
            lm=model.simple_lm_proj(decoder_out).float(),
            am=model.simple_am_proj(h_last_clean.detach()).float(),
            symbols=y_padded,
            termination_symbol=blank_id,
            lm_only_scale=0.0,
            am_only_scale=0.0,
            boundary=boundary,
            reduction="sum",
            return_grad=True,
        )
        ranges = k2.get_rnnt_prune_ranges(px_grad=px_grad, py_grad=py_grad, boundary=boundary, s_range=prune_range)
        am_pruned, lm_pruned = k2.do_rnnt_pruning(
            am=model.joiner.encoder_proj(h_student),
            lm=model.joiner.decoder_proj(decoder_out),
            ranges=ranges,
        )
        logits_student, z0_student, delta_mlp = model.joiner.forward_with_base(
            am_pruned, lm_pruned, project_input=False
        )
        pruned_loss = k2.rnnt_loss_pruned(
            logits=logits_student.float(),
            symbols=y_padded,
            ranges=ranges,
            termination_symbol=blank_id,
            boundary=boundary,
            reduction="sum",
        )
        with torch.no_grad():
            am_b, lm_b = k2.do_rnnt_pruning(
                am=model.joiner.encoder_proj(h_last_clean.detach()),
                lm=model.joiner.decoder_proj(decoder_out),
                ranges=ranges,
            )
            z0_anchor = torch.tanh(am_b + lm_b)
            logits_teacher = model.joiner.output_linear(z0_anchor)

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
        t_kd = float(kl_temp)
        log_p_s = F.log_softmax(logits_student[vi_mask].float() / t_kd, dim=-1)
        p_t = F.softmax(logits_teacher[vi_mask].detach().float() / t_kd, dim=-1)
        kl_tok = (t_kd ** 2) * F.kl_div(log_p_s, p_t, reduction="none").sum(dim=-1)
        loss_kl = (kl_tok * valid_mask_3d[vi_mask]).sum() / (valid_mask_3d[vi_mask].sum() + 1e-6)
    else:
        loss_kl = logits_student.new_tensor(0.0)

    # Anchor VI_MONO Residual Delta-L2 strictly against unmodified base Joiner z0_anchor on clean h_last.
    if mlws is None and rf_mask is None:
        effective_delta = delta_mlp
    else:
        effective_delta = (z0_student + delta_mlp) - z0_anchor.detach()

    if lambda_delta_vi > 0.0 and has_vi:
        delta_sq = (effective_delta[vi_mask].float() ** 2).sum(dim=-1)
        loss_delta_vi = (delta_sq * valid_mask_3d[vi_mask]).sum() / (valid_mask_3d[vi_mask].sum() + 1e-6)
    else:
        loss_delta_vi = logits_student.new_tensor(0.0)

    delta_l2 = effective_delta.detach().float().norm(dim=-1)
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

    num_tokens = float(sum(len(item["tokens"]) for item in batch))
    norm_denom = max(1.0, num_tokens)
    l1_loss = model.joiner.get_l1_sparsity_loss()
    mlws_reg = mlws.l2_regularization() if (mlws is not None and mlws_alpha_l2 > 0.0) else logits_student.new_tensor(0.0)

    rnnt_norm = (pruned_loss + simple_loss_scale * simple_loss) / norm_denom
    total_loss = (
        rnnt_norm
        + lambda_kl * loss_kl
        + lambda_delta_vi * loss_delta_vi
        + lambda_l1 * l1_loss
        + mlws_alpha_l2 * mlws_reg
    )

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


def _configure_stage1_optimizer(
    model,
    *,
    lr: float,
    out_linear_scale: float,
    weight_decay: float,
    freeze_output_linear: bool = True,
    mlws: Optional[MultiLayerWeightedSum] = None,
    mlws_gate_lr_scale: float = 2.0,
    mlws_alpha_lr_scale: float = 2.0,
    rf_mask: Optional[StructuredTimeBlockMask] = None,
) -> torch.optim.AdamW:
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

    param_groups: List[Dict[str, Any]] = [
        {"params": main_params, "lr": lr, "weight_decay": weight_decay}
    ]
    if out_params:
        param_groups.append(
            {"params": out_params, "lr": lr * out_linear_scale, "weight_decay": weight_decay}
        )
    if mlws is not None:
        mlws.train()
        proj_params = [p for n, p in mlws.named_parameters() if n not in ("beta", "alpha")]
        if proj_params:
            param_groups.append({"params": proj_params, "lr": lr, "weight_decay": weight_decay})
        param_groups.append(
            {"params": [mlws.beta], "lr": lr * mlws_gate_lr_scale, "weight_decay": 0.0}
        )
        param_groups.append(
            {"params": [mlws.alpha], "lr": lr * mlws_alpha_lr_scale, "weight_decay": 0.0}
        )
    if rf_mask is not None:
        rf_mask.train()
        if rf_mask.mask_embed is not None:
            param_groups.append({"params": [rf_mask.mask_embed], "lr": lr, "weight_decay": 0.0})

    return torch.optim.AdamW(param_groups)


@torch.no_grad()
def evaluate_probing_set(
    model,
    fbank,
    probing_rows: List[Dict[str, Any]],
    sp,
    audit_cfg: Dict[str, Any],
    device: torch.device,
    cached_encoders: Dict[str, Tuple[List[torch.Tensor], int]],
    mlws: Optional[MultiLayerWeightedSum] = None,
    decode_batch_size: int = 32,
) -> Dict[str, Any]:
    model.eval()
    if mlws is not None:
        mlws.eval()
    blank_id = int(audit_cfg["blank_id"])
    ctx_size = int(audit_cfg["context_size"])
    token_taxonomy = audit_cfg.get("token_taxonomy")

    enc_list: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for r in probing_rows:
        layers_cpu, L = cached_encoders[r["id"]]
        if mlws is not None:
            layers_dev = [t.to(device=device, dtype=torch.float32).unsqueeze(0) for t in layers_cpu]
            fused = mlws(layers_dev)
        else:
            fused = layers_cpu[-1].to(device=device, dtype=torch.float32).unsqueeze(0)
        enc_list.append((fused, torch.tensor([L], dtype=torch.int64, device=device)))

    hyp_texts: List[str] = []
    for start in range(0, len(probing_rows), decode_batch_size):
        end = min(len(probing_rows), start + decode_batch_size)
        texts, _ = greedy_decode_batch(
            model, enc_list[start:end], sp, device, blank_id=blank_id, context_size=ctx_size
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


def _save_ablation_checkpoint(
    path: Path,
    model,
    mlws: Optional[MultiLayerWeightedSum],
    rf_mask: Optional[StructuredTimeBlockMask],
    meta: Dict[str, Any],
    ablation_config: Dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "mlws": mlws.state_dict() if mlws is not None else None,
            "rf_mask": rf_mask.state_dict() if rf_mask is not None else None,
            "meta": meta,
            "ablation_config": ablation_config,
        },
        str(path),
    )


def train_ablation_run(
    *,
    model_tag: str,
    run_id: str,
    seed: int,
    cfg: Dict[str, Any],
    device: torch.device,
    output_root: Path,
    use_mlws: bool = False,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
    mlws_gate_lr_scale: float = 2.0,
    mlws_alpha_lr_scale: float = 2.0,
    mlws_alpha_l2: float = 0.0,
    use_dialect_sampling: bool = False,
    cluster_assignments_path: Optional[Path] = None,
    dialect_gamma: float = 0.5,
    use_rf_mask: bool = False,
    rf_mask_ratio: float = 0.175,
    rf_mask_min_frames: int = 2,
    rf_mask_max_frames: int = 3,
    rf_mask_replacement: str = "learnable",
    rf_mask_naive_400ms: bool = False,
    mlp_dim: int = 2048,
    num_layers: int = 2,
    dropout: float = 0.15,
    modality_dropout: float = 0.1,
    lambda_kl: float = 1.0,
    kl_temp: float = 2.0,
    lambda_delta_vi: float = 0.05,
    max_vi_reg: float = 0.15,
    max_epochs: int = 8,
    batch_size: int = 4,
    grad_accum: int = 4,
    lr: float = 5e-4,
    weight_decay: float = 1e-2,
    max_train_utts: Optional[int] = None,
    max_probe_utts: Optional[int] = None,
    cached_train_enc: Optional[Dict[str, Tuple[List[torch.Tensor], int]]] = None,
    cached_probing_enc: Optional[Dict[str, Tuple[List[torch.Tensor], int]]] = None,
    baseline_probe: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    rng = random.Random(seed)

    split_paths = ensure_disjoint_splits(cfg, force_rebuild=False)
    t_cfg = cfg["training"]
    lambda_l1 = float(t_cfg["lambda_l1"])
    simple_scale = float(t_cfg["simple_loss_scale"])
    prune_range = int(t_cfg["prune_range"])
    clip_norm = float(t_cfg["grad_clip_norm"])
    freeze_out = bool(t_cfg.get("freeze_output_linear_stage1", True))
    out_linear_scale = float(t_cfg["stage1"].get("output_linear_lr_scale", 0.0))

    model, sp, audit_cfg = load_backbone_model(
        model_tag=model_tag,
        track="track_b",
        device=device,
        mlp_dim=mlp_dim,
        num_layers=num_layers,
        dropout=dropout,
        modality_dropout=modality_dropout,
        warm_start_from_track_a=True,
    )
    set_batch_count(model, 100000.0)
    fbank = get_fbank_extractor(device)

    train_rows = prepare_tokenized_items(load_split(split_paths["train"]), sp, audit_cfg)
    probing_rows = load_split(split_paths["probing"])
    if max_train_utts is not None:
        # Preserve both VI_MONO and CS items in smoke subset
        vi_sub = [r for r in train_rows if r.get("stratum") == "S_VI_ACCENT"][: max(1, max_train_utts // 2)]
        cs_sub = [r for r in train_rows if r.get("stratum") != "S_VI_ACCENT"][: max(1, max_train_utts - len(vi_sub))]
        train_rows = vi_sub + cs_sub
    if max_probe_utts is not None:
        vi_p = [r for r in probing_rows if r.get("stratum") == "S_VI_ACCENT"][: max(1, max_probe_utts // 2)]
        cs_p = [r for r in probing_rows if r.get("stratum") != "S_VI_ACCENT"][: max(1, max_probe_utts - len(vi_p))]
        probing_rows = vi_p + cs_p

    if cached_train_enc is None:
        cached_train_enc = precompute_encoder_cache(
            model, fbank, train_rows, device, use_mlws=use_mlws, tap_stacks=tap_stacks
        )
    if cached_probing_enc is None:
        cached_probing_enc = precompute_encoder_cache(
            model, fbank, probing_rows, device, use_mlws=use_mlws, tap_stacks=tap_stacks
        )
    if baseline_probe is None:
        baseline_probe = evaluate_probing_set(
            model, fbank, probing_rows, sp, audit_cfg, device, cached_probing_enc, mlws=None
        )

    mlws: Optional[MultiLayerWeightedSum] = None
    if use_mlws:
        layer_dims = get_mlws_layer_dims(model, tap_stacks=tap_stacks)
        mlws = MultiLayerWeightedSum(
            layer_dims=layer_dims,
            out_dim=int(audit_cfg["encoder_dim"]),
            option="B",
        ).to(device)

    rf_mask: Optional[StructuredTimeBlockMask] = None
    if use_rf_mask:
        rf_mask = StructuredTimeBlockMask(
            dim=int(audit_cfg["encoder_dim"]),
            mask_ratio=rf_mask_ratio,
            min_frames=rf_mask_min_frames,
            max_frames=rf_mask_max_frames,
            replacement=rf_mask_replacement,
            naive_400ms=rf_mask_naive_400ms,
        ).to(device)

    sampler: Optional[DialectBalancedSampler] = None
    if use_dialect_sampling:
        cpath = cluster_assignments_path or (
            REPO_ROOT / "outputs/vipvl_ablation/clusters/cluster_assignments_train.json"
        )
        if not cpath.is_file():
            raise FileNotFoundError(
                f"M2 cluster assignments not found at {cpath}. Run extract_vipvl_embeddings.py and build_dialect_clusters.py first."
            )
        cluster_map = load_cluster_assignments(cpath)
        sampler = DialectBalancedSampler(
            train_rows=train_rows,
            cluster_map=cluster_map,
            batch_size=batch_size,
            gamma=dialect_gamma,
            seed=seed,
        )

    run_dir = output_root / "runs" / model_tag / run_id / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt = run_dir / "best.pt"
    last_ckpt = run_dir / "last.pt"
    log_path = run_dir / "train_log.json"

    ablation_config = {
        "model_tag": model_tag,
        "run_id": run_id,
        "seed": seed,
        "use_mlws": bool(use_mlws),
        "tap_stacks": list(tap_stacks),
        "mlws_gate_lr_scale": float(mlws_gate_lr_scale),
        "mlws_alpha_lr_scale": float(mlws_alpha_lr_scale),
        "use_dialect_sampling": bool(use_dialect_sampling),
        "dialect_gamma": float(dialect_gamma),
        "use_rf_mask": bool(use_rf_mask),
        "rf_mask_ratio": float(rf_mask.mask_ratio if rf_mask else 0.0),
        "rf_mask_min_frames": int(rf_mask.min_frames if rf_mask else 0),
        "rf_mask_max_frames": int(rf_mask.max_frames if rf_mask else 0),
        "rf_mask_replacement": rf_mask_replacement,
        "rf_mask_naive_400ms": bool(rf_mask_naive_400ms),
        "mlp_dim": int(mlp_dim),
        "num_layers": int(num_layers),
        "dropout": float(dropout),
        "modality_dropout": float(modality_dropout),
        "lambda_kl": float(lambda_kl),
        "kl_temp": float(kl_temp),
        "lambda_delta_vi": float(lambda_delta_vi),
        "max_vi_reg": float(max_vi_reg),
        "max_epochs": int(max_epochs),
        "lr": float(lr),
        "batch_size": int(batch_size),
        "grad_accum": int(grad_accum),
    }

    base_score = 0.5 * baseline_probe["Overall_WER"] + 0.5 * baseline_probe["CS_EN_WER"]
    best_gated_score: Optional[float] = None
    best_gated_entry: Optional[Dict[str, Any]] = None
    step0_entry: Dict[str, Any] = {
        "model_tag": model_tag,
        "run_id": run_id,
        "seed": seed,
        "epoch": 0,
        "stage": "warm_start",
        "passed_vi_gate": True,
        "probing": baseline_probe,
        "selection_score": round(base_score, 4),
        "mlws_diagnostics": mlws.diagnostics() if mlws is not None else None,
    }
    _save_ablation_checkpoint(best_ckpt, model, mlws, rf_mask, step0_entry, ablation_config)
    history: List[Dict[str, Any]] = [step0_entry]

    optimizer = _configure_stage1_optimizer(
        model,
        lr=lr,
        out_linear_scale=out_linear_scale,
        weight_decay=weight_decay,
        freeze_output_linear=freeze_out,
        mlws=mlws,
        mlws_gate_lr_scale=mlws_gate_lr_scale,
        mlws_alpha_lr_scale=mlws_alpha_lr_scale,
        rf_mask=rf_mask,
    )
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if mlws is not None:
        trainable_params.extend([p for p in mlws.parameters() if p.requires_grad])
    if rf_mask is not None:
        trainable_params.extend([p for p in rf_mask.parameters() if p.requires_grad])

    for ep in range(1, max_epochs + 1):
        t0 = time.perf_counter()
        model.encoder_embed.eval()
        model.encoder.eval()
        model.decoder.eval()
        model.joiner.train()
        if mlws is not None:
            mlws.train()
        if rf_mask is not None:
            rf_mask.train()

        if sampler is not None:
            batches = sampler.sample_epoch_batches(ep)
        else:
            batches = make_duration_batches(train_rows, batch_size, rng)

        optimizer.zero_grad(set_to_none=True)
        agg = {"pruned_loss": 0.0, "simple_loss": 0.0, "kl_loss": 0.0, "delta_vi_loss": 0.0, "l1_loss": 0.0, "total_loss": 0.0}
        steps = 0
        vi_norms: List[float] = []
        cs_norms: List[float] = []

        for idx, batch in enumerate(batches):
            loss, stats = compute_ablation_batch_losses(
                model,
                fbank,
                batch,
                device,
                prune_range=prune_range,
                simple_loss_scale=simple_scale,
                lambda_l1=lambda_l1,
                lambda_kl=lambda_kl,
                kl_temp=kl_temp,
                lambda_delta_vi=lambda_delta_vi,
                encoder_frozen=True,
                cached_train_enc=cached_train_enc,
                mlws=mlws,
                rf_mask=rf_mask,
                tap_stacks=tap_stacks,
                mlws_alpha_l2=mlws_alpha_l2,
            )
            (loss / float(grad_accum)).backward()

            for k in agg:
                agg[k] += float(stats[k])
            if stats["vi_delta_norm"] is not None:
                vi_norms.append(float(stats["vi_delta_norm"]))
            if stats["cs_delta_norm"] is not None:
                cs_norms.append(float(stats["cs_delta_norm"]))
            steps += 1

            if (idx + 1) % grad_accum == 0 or (idx + 1) == len(batches):
                torch.nn.utils.clip_grad_norm_(trainable_params, clip_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

        train_stats = {k: round(v / max(1, steps), 5) for k, v in agg.items()}
        mean_vi = float(np.mean(vi_norms)) if vi_norms else 0.0
        mean_cs = float(np.mean(cs_norms)) if cs_norms else 0.0
        train_stats["mean_delta_norm_vi"] = round(mean_vi, 5)
        train_stats["mean_delta_norm_cs"] = round(mean_cs, 5)

        probe_metrics = evaluate_probing_set(
            model, fbank, probing_rows, sp, audit_cfg, device, cached_probing_enc, mlws=mlws
        )
        vi_delta = probe_metrics["VI_Accent_Macro_WER"] - baseline_probe["VI_Accent_Macro_WER"]
        passed_gate = vi_delta <= max_vi_reg
        score = 0.5 * probe_metrics["Overall_WER"] + 0.5 * probe_metrics["CS_EN_WER"]
        dt = time.perf_counter() - t0
        mlws_diag = mlws.diagnostics() if mlws is not None else None

        entry = {
            "model_tag": model_tag,
            "run_id": run_id,
            "seed": seed,
            "stage": "stage1",
            "epoch": ep,
            "elapsed_s": round(dt, 1),
            "train": train_stats,
            "probing": probe_metrics,
            "vi_macro_delta": round(vi_delta, 4),
            "passed_vi_gate": passed_gate,
            "selection_score": round(score, 4),
            "mlws_diagnostics": mlws_diag,
        }
        history.append(entry)
        gate_str = "PASS" if passed_gate else f"FAIL(+{vi_delta:.2f}%)"
        mlws_str = (
            f" gate={mlws_diag['mlws_gate']:+.4f} w={mlws_diag['mlws_stack_weights']}"
            if mlws_diag is not None
            else ""
        )
        print(
            f"[{model_tag} {run_id} seed={seed} Ep {ep}/{max_epochs}] {dt:.1f}s | "
            f"loss={train_stats['total_loss']:.4f} | "
            f"Probe WER={probe_metrics['Overall_WER']:.2f}% CS_EN={probe_metrics['CS_EN_WER']:.2f}% "
            f"VI_Macro={probe_metrics['VI_Accent_Macro_WER']:.2f}% [{gate_str}]{mlws_str}"
        )

        if passed_gate and (best_gated_score is None or score < best_gated_score):
            best_gated_score = score
            best_gated_entry = entry
            _save_ablation_checkpoint(best_ckpt, model, mlws, rf_mask, entry, ablation_config)

    _save_ablation_checkpoint(last_ckpt, model, mlws, rf_mask, history[-1], ablation_config)
    log_path.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return {
        "run_dir": str(run_dir),
        "best_ckpt": str(best_ckpt),
        "best_gated": best_gated_entry,
        "history": history,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--model-tag", choices=["vietnote78", "gipformer15"], default="vietnote78")
    parser.add_argument("--run-id", type=str, default="E0_baseline")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "outputs/vipvl_ablation")
    parser.add_argument("--device", type=str, default="cuda")

    # Method 1 (MLWS)
    parser.add_argument("--use-mlws", action="store_true", default=False)
    parser.add_argument("--mlws-tap-stacks", type=str, default="2,3,4")
    parser.add_argument("--mlws-gate-lr-scale", type=float, default=2.0)
    parser.add_argument("--mlws-alpha-lr-scale", type=float, default=2.0)
    parser.add_argument("--mlws-alpha-l2", type=float, default=0.0)

    # Method 2 (Dialect-stratified sampling)
    parser.add_argument("--use-dialect-sampling", action="store_true", default=False)
    parser.add_argument("--cluster-assignments", type=Path, default=None)
    parser.add_argument("--dialect-gamma", type=float, default=0.5)

    # Method 3 (RF-Mask)
    parser.add_argument("--use-rf-mask", action="store_true", default=False)
    parser.add_argument("--rf-mask-ratio", type=float, default=0.175)
    parser.add_argument("--rf-mask-min-frames", type=int, default=2)
    parser.add_argument("--rf-mask-max-frames", type=int, default=3)
    parser.add_argument("--rf-mask-replacement", choices=["learnable", "zero_rescale"], default="learnable")
    parser.add_argument("--rf-mask-naive-400ms", action="store_true", default=False)

    # Iter 2.5 baseline parity hyperparameters
    parser.add_argument("--mlp-dim", type=int, default=2048)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--modality-dropout", type=float, default=0.1)
    parser.add_argument("--lambda-kl", type=float, default=1.0)
    parser.add_argument("--kl-temp", type=float, default=2.0)
    parser.add_argument("--lambda-delta-vi", type=float, default=0.05)
    parser.add_argument("--max-vi-reg", type=float, default=0.15)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--max-train-utts", type=int, default=None)
    parser.add_argument("--max-probe-utts", type=int, default=None)
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    cfg = load_experiment_config(args.config)
    dev = torch.device(args.device if (args.device != "cuda" or torch.cuda.is_available()) else "cpu")
    tap_stacks = tuple(int(x) for x in args.mlws_tap_stacks.split(",") if x.strip())

    train_ablation_run(
        model_tag=args.model_tag,
        run_id=args.run_id,
        seed=args.seed,
        cfg=cfg,
        device=dev,
        output_root=args.output_root,
        use_mlws=args.use_mlws,
        tap_stacks=tap_stacks,
        mlws_gate_lr_scale=args.mlws_gate_lr_scale,
        mlws_alpha_lr_scale=args.mlws_alpha_lr_scale,
        mlws_alpha_l2=args.mlws_alpha_l2,
        use_dialect_sampling=args.use_dialect_sampling,
        cluster_assignments_path=args.cluster_assignments,
        dialect_gamma=args.dialect_gamma,
        use_rf_mask=args.use_rf_mask,
        rf_mask_ratio=args.rf_mask_ratio,
        rf_mask_min_frames=args.rf_mask_min_frames,
        rf_mask_max_frames=args.rf_mask_max_frames,
        rf_mask_replacement=args.rf_mask_replacement,
        rf_mask_naive_400ms=args.rf_mask_naive_400ms,
        mlp_dim=args.mlp_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        modality_dropout=args.modality_dropout,
        lambda_kl=args.lambda_kl,
        kl_temp=args.kl_temp,
        lambda_delta_vi=args.lambda_delta_vi,
        max_vi_reg=args.max_vi_reg,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_train_utts=args.max_train_utts,
        max_probe_utts=args.max_probe_utts,
    )


if __name__ == "__main__":
    main()
