"""Method 1 (M1): Streaming-Safe Multi-Layer Weighted Sum (MLWS) for Zipformer2 -> Joiner.

Per pre-implementation audit, Zipformer2's final stack (encoder.encoders[5]) has only L=2 blocks
and hidden dim 256 != 512. Therefore Option B is used:
- Tap stacks (2, 3, 4) of Zipformer2 (dims 384, 512, 384), all sharing the exact 50 Hz rate,
  downsampled to 40 ms (25 Hz) using the frozen pairwise `downsample_output.bias.softmax(0)`
  weights (strictly pair-local, zero chunk-boundary leakage for chunk_size=16).
- Decoupled Residual-Gated MLWS over final `encoder_out` (dim 512):
  `h_fused = h_last + tanh(beta) * sum_{k in {2,3,4}} softmax(alpha)_k * proj_k(LN_k(h_k))`
- Warm-started with `beta = 1e-5` (gives `max(|logits_E1 - logits_E0|) < 1e-3` despite the joiner's ~60x logit amplification while keeping non-zero gradients well above AdamW `eps=1e-8` from Step 0)
  and `alpha = [0.0, 0.0, 0.0]` (maximum softmax entropy over stacks 2, 3, 4).

NOTE: Never imports ViP-VL / ChunkFormer offline dependencies.
"""

import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import warnings

import numpy as np
import torch
import torch.nn as nn

from models.backbone_loader import DecodeOutput, DecodeTraceStep

DEFAULT_TAP_STACKS: Tuple[int, ...] = (2, 3, 4)


def downsample_50hz_to_25hz(x_tbc: torch.Tensor, downsample_bias: torch.Tensor) -> torch.Tensor:
    """Apply Zipformer2's pairwise SimpleDownsample (stride=2) to a (T_50hz, B, C) tensor."""
    seq_len, batch_size, in_channels = x_tbc.shape
    ds = 2
    d_seq_len = (seq_len + ds - 1) // ds
    pad = d_seq_len * ds - seq_len
    if pad > 0:
        src_extra = x_tbc[seq_len - 1 :].expand(pad, batch_size, in_channels)
        x_tbc = torch.cat((x_tbc, src_extra), dim=0)
    reshaped = x_tbc.reshape(d_seq_len, ds, batch_size, in_channels)
    weights = downsample_bias.to(device=x_tbc.device, dtype=x_tbc.dtype).softmax(dim=0).view(1, ds, 1, 1)
    return (reshaped * weights).sum(dim=1)


def get_mlws_layer_dims(model, tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS) -> List[int]:
    """Return channel dimensions of the tapped stacks followed by final encoder_out dim."""
    enc = model.encoder
    dims = [int(enc.encoder_dim[s]) for s in tap_stacks]
    dims.append(int(max(enc.encoder_dim)))
    return dims


def extract_multilayer_offline(
    model,
    x: torch.Tensor,
    x_lens: torch.Tensor,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Run encoder_embed + Zipformer2 forward and return aligned 40ms (B, T', D_k) layers + encoder_out."""
    from icefall.utils import make_pad_mask
    from scaling import convert_num_channels

    x_emb, x_emb_lens = model.encoder_embed(x, x_lens)
    src_key_padding_mask = make_pad_mask(x_emb_lens)
    x_tbc = x_emb.permute(1, 0, 2)  # (T_50hz, B, C)

    enc = model.encoder
    if enc.training:
        feature_masks = enc.get_feature_masks(x_tbc)
    else:
        feature_masks = [1.0] * len(enc.encoder_dim)

    chunk_size, left_context_chunks = enc.get_chunk_info()
    attn_mask = enc._get_attn_mask(x_tbc, chunk_size, left_context_chunks)

    outputs: List[torch.Tensor] = []
    cur = x_tbc
    for i, module in enumerate(enc.encoders):
        ds = enc.downsampling_factor[i]
        cur = convert_num_channels(cur, enc.encoder_dim[i])
        cur = module(
            cur,
            chunk_size=chunk_size,
            feature_mask=feature_masks[i],
            src_key_padding_mask=None if src_key_padding_mask is None else src_key_padding_mask[..., ::ds],
            attn_mask=attn_mask,
        )
        outputs.append(cur)

    full_tbc = enc._get_full_dim_output(outputs)
    encoder_out_tbc = enc.downsample_output(full_tbc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        encoder_out_lens = (x_emb_lens + 1) // 2

    ds_bias = enc.downsample_output.bias.detach()
    tapped_btc: List[torch.Tensor] = [
        downsample_50hz_to_25hz(outputs[s], ds_bias).permute(1, 0, 2) for s in tap_stacks
    ]
    encoder_out_btc = encoder_out_tbc.permute(1, 0, 2)
    tapped_btc.append(encoder_out_btc)
    return tapped_btc, encoder_out_btc, encoder_out_lens


def init_streaming_states(model, batch_size: int = 1, device: torch.device = torch.device("cpu")) -> List[torch.Tensor]:
    """Initialize Zipformer2 + Conv2dSubsampling streaming state list (matching icefall streaming_decode)."""
    states = model.encoder.get_init_states(batch_size=batch_size, device=device)
    embed_states = model.encoder_embed.get_init_states(batch_size=batch_size, device=device)
    states.append(embed_states)
    processed_lens = torch.zeros(batch_size, dtype=torch.int32, device=device)
    states.append(processed_lens)
    return states


def extract_multilayer_streaming_chunk(
    model,
    fbank_chunk: torch.Tensor,
    fbank_chunk_lens: torch.Tensor,
    states: List[torch.Tensor],
    chunk_size_50hz: int = 16,
    left_context_50hz: int = 128,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor, List[torch.Tensor]]:
    """Run one causal streaming chunk through encoder_embed + Zipformer2 stacks, tapping layers."""
    from icefall.utils import make_pad_mask
    from scaling import convert_num_channels

    cached_embed_left_pad = states[-2]
    x_emb, x_emb_lens, new_cached_embed_left_pad = model.encoder_embed.streaming_forward(
        x=fbank_chunk,
        x_lens=fbank_chunk_lens,
        cached_left_pad=cached_embed_left_pad,
    )
    assert x_emb.size(1) == chunk_size_50hz, (x_emb.size(1), chunk_size_50hz)

    src_key_padding_mask = make_pad_mask(x_emb_lens)
    processed_mask = torch.arange(left_context_50hz, device=x_emb.device).expand(
        x_emb.size(0), left_context_50hz
    )
    processed_lens = states[-1]
    processed_mask = (processed_lens.unsqueeze(1) <= processed_mask).flip(1)
    new_processed_lens = processed_lens + x_emb_lens
    src_key_padding_mask = torch.cat([processed_mask, src_key_padding_mask], dim=1)

    x_tbc = x_emb.permute(1, 0, 2)
    encoder_states = states[:-2]
    enc = model.encoder

    outputs: List[torch.Tensor] = []
    new_encoder_states: List[torch.Tensor] = []
    layer_offset = 0
    cur = x_tbc
    for i, module in enumerate(enc.encoders):
        num_layers = module.num_layers
        ds = enc.downsampling_factor[i]
        cur = convert_num_channels(cur, enc.encoder_dim[i])
        cur, new_layer_states = module.streaming_forward(
            cur,
            states=encoder_states[layer_offset * 6 : (layer_offset + num_layers) * 6],
            left_context_len=enc.left_context_frames[0] // ds,
            src_key_padding_mask=src_key_padding_mask[..., ::ds],
        )
        layer_offset += num_layers
        outputs.append(cur)
        new_encoder_states += new_layer_states

    full_tbc = enc._get_full_dim_output(outputs)
    encoder_out_tbc = enc.downsample_output(full_tbc)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        encoder_out_lens = (x_emb_lens + 1) // 2

    ds_bias = enc.downsample_output.bias.detach()
    tapped_btc: List[torch.Tensor] = [
        downsample_50hz_to_25hz(outputs[s], ds_bias).permute(1, 0, 2) for s in tap_stacks
    ]
    encoder_out_btc = encoder_out_tbc.permute(1, 0, 2)
    tapped_btc.append(encoder_out_btc)

    new_states = new_encoder_states + [new_cached_embed_left_pad, new_processed_lens]
    return tapped_btc, encoder_out_btc, encoder_out_lens, new_states


@torch.inference_mode()
def extract_multilayer_streaming_utterance(
    model,
    fbank_full: torch.Tensor,
    fbank_len: int,
    chunk_size_50hz: int = 16,
    left_context_50hz: int = 128,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
) -> Tuple[List[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Process a single utterance (1, T_fbank, 80) chunk-by-chunk using causal streaming_forward."""
    device = fbank_full.device
    pad_length = 7 + 2 * 3  # Conv2dSubsampling lookahead (13 frames at 10ms)
    fbank_step = chunk_size_50hz * 2
    chunk_length = fbank_step + pad_length
    log_eps = math.log(1e-10)

    feat = fbank_full[0, :fbank_len]
    # Pad tail so total valid frames cleanly align to chunks.
    n_chunks = max(1, math.ceil(max(1, (fbank_len - 7) // 2) / chunk_size_50hz))
    needed_total = n_chunks * fbank_step + pad_length
    if feat.size(0) < needed_total:
        feat = torch.nn.functional.pad(
            feat, (0, 0, 0, needed_total - feat.size(0)), mode="constant", value=log_eps
        )

    states = init_streaming_states(model, batch_size=1, device=device)
    all_tapped: Optional[List[List[torch.Tensor]]] = None
    all_enc_out: List[torch.Tensor] = []
    total_out_frames = 0

    for c_idx in range(n_chunks):
        start = c_idx * fbank_step
        chunk = feat[start : start + chunk_length].unsqueeze(0)  # (1, chunk_length, 80)
        chunk_len_t = torch.tensor([chunk.size(1)], dtype=torch.int64, device=device)

        tapped_c, enc_c, enc_len_c, states = extract_multilayer_streaming_chunk(
            model,
            chunk,
            chunk_len_t,
            states,
            chunk_size_50hz=chunk_size_50hz,
            left_context_50hz=left_context_50hz,
            tap_stacks=tap_stacks,
        )
        if all_tapped is None:
            all_tapped = [[] for _ in range(len(tapped_c))]
        for k, t_k in enumerate(tapped_c):
            all_tapped[k].append(t_k)
        all_enc_out.append(enc_c)
        total_out_frames += int(enc_len_c[0].item())

    # Trim to exact expected offline length (fbank_len - 7) // 2 -> (T_50 + 1) // 2
    expected_50hz = max(1, (fbank_len - 7) // 2)
    expected_25hz = min(total_out_frames, (expected_50hz + 1) // 2)

    assert all_tapped is not None
    tapped_full = [torch.cat(chunks_k, dim=1)[:, :expected_25hz, :] for chunks_k in all_tapped]
    enc_full = torch.cat(all_enc_out, dim=1)[:, :expected_25hz, :]
    out_lens = torch.tensor([expected_25hz], dtype=torch.int64, device=device)
    return tapped_full, enc_full, out_lens


class MultiLayerWeightedSum(nn.Module):
    """Decoupled Residual-Gated MLWS over tapped stacks (2, 3, 4) on top of final encoder_out."""

    def __init__(
        self,
        layer_dims: Sequence[int],
        out_dim: int = 512,
        init_beta: float = 1e-5,
        proj_init_std: float = 0.02,
        option: str = "B",
    ) -> None:
        super().__init__()
        if len(layer_dims) < 2:
            raise ValueError(f"Expected >= 2 layers for MLWS, got {len(layer_dims)}")
        if int(layer_dims[-1]) != int(out_dim):
            raise ValueError(f"Final layer dim {layer_dims[-1]} must equal out_dim {out_dim}")

        self.layer_dims = [int(d) for d in layer_dims]
        self.out_dim = int(out_dim)
        self.num_layers = len(self.layer_dims)
        self.num_tap_layers = self.num_layers - 1
        self.option = str(option)

        # Lightweight LayerNorm + Linear projections only for tapped intermediate stacks.
        projs: List[nn.Module] = []
        for dim_k in self.layer_dims[:-1]:
            ln = nn.LayerNorm(dim_k)
            lin = nn.Linear(dim_k, self.out_dim)
            nn.init.normal_(lin.weight, mean=0.0, std=float(proj_init_std))
            nn.init.zeros_(lin.bias)
            projs.append(nn.Sequential(ln, lin))
        self.projections = nn.ModuleList(projs)

        self.beta = nn.Parameter(torch.tensor(float(init_beta), dtype=torch.float32))
        self.alpha = nn.Parameter(torch.zeros(self.num_tap_layers, dtype=torch.float32))

    def gate(self) -> torch.Tensor:
        return torch.tanh(self.beta)

    def weights(self) -> torch.Tensor:
        return torch.softmax(self.alpha, dim=0)

    def forward(self, tapped_layers: Sequence[torch.Tensor]) -> torch.Tensor:
        if len(tapped_layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} layers, got {len(tapped_layers)}")
        h_last = tapped_layers[-1]
        g = torch.tanh(self.beta.to(device=h_last.device, dtype=torch.float32))
        w = torch.softmax(self.alpha.to(device=h_last.device, dtype=torch.float32), dim=0)
        mixed = torch.zeros_like(h_last, dtype=torch.float32)
        for k in range(self.num_tap_layers):
            proj_k = self.projections[k](tapped_layers[k].to(dtype=h_last.dtype))
            mixed = mixed + w[k] * proj_k.float()
        return (h_last.float() + g * mixed).to(dtype=h_last.dtype)

    def l2_regularization(self) -> torch.Tensor:
        """No artificial L2 regularization on beta/alpha; movement is 100% task-loss driven."""
        return self.beta.new_tensor(0.0)

    @torch.no_grad()
    def diagnostics(self) -> Dict[str, Any]:
        g = float(self.gate().detach().cpu().item())
        b = float(self.beta.detach().cpu().item())
        w = self.weights().detach().cpu()
        a = self.alpha.detach().cpu()
        w_clamped = w.clamp(min=1e-12)
        entropy = float(-(w_clamped * w_clamped.log()).sum().item())
        stack_weights = [round(float(x), 6) for x in w.tolist()]
        return {
            "mlws_gate": round(g, 6),
            "beta": round(b, 6),
            "mlws_stack_weights": stack_weights,
            "weights": stack_weights,
            "alpha": [round(float(x), 4) for x in a.tolist()],
            "entropy": round(entropy, 5),
            "effective_layers": round(float(math.exp(entropy)), 4),
        }


@torch.inference_mode()
def greedy_decode_utterance_mlws(
    model,
    fbank,
    waveform: np.ndarray,
    sp,
    device: str | torch.device,
    mlws: Optional[MultiLayerWeightedSum] = None,
    tap_stacks: Sequence[int] = DEFAULT_TAP_STACKS,
    blank_id: int = 0,
    context_size: int = 2,
    return_logits: bool = False,
    return_trace: bool = False,
    chunk_frames: int = 16,
    streaming: bool = False,
    chunk_size_50hz: int = 16,
    left_context_50hz: int = 128,
    measure_latency: bool = True,
) -> DecodeOutput:
    """Greedy RNN-T decoding supporting optional MLWS and optional causal streaming."""
    dev = torch.device(device)
    t_enc_start = time.perf_counter()
    wav_t = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
    x, x_lens = fbank([wav_t])
    x = x.to(dev)
    x_lens = x_lens.to(dev)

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
        tapped, _, enc_lens = extract_multilayer_offline(model, x, x_lens, tap_stacks=tap_stacks)
        enc = mlws(tapped)
    else:
        enc, enc_lens = model.forward_encoder(x, x_lens)

    if measure_latency and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

    t_len = int(enc_lens[0].item())
    ctx = [-1] * (context_size - 1) + [blank_id]
    dec_in = torch.tensor([ctx], dtype=torch.int64, device=dev)
    dec_out = model.decoder(dec_in, need_pad=False)

    token_ids: List[int] = []
    token_frames: List[int] = []
    logits_list: List[torch.Tensor] = []
    trace: List[DecodeTraceStep] = []
    chunk_latencies_ms: List[float] = []

    u = 0
    t_dec_start = time.perf_counter()
    chunk_t0 = t_dec_start
    for t in range(t_len):
        logits = model.joiner(enc[:, t : t + 1, :], dec_out, project_input=True).squeeze(0).squeeze(0)
        if return_logits:
            logits_list.append(logits.detach().cpu())
        y = int(logits.argmax(dim=-1).item())
        if return_trace:
            top2_vals, top2_ids = torch.topk(logits, k=2, dim=-1)
            trace.append(
                DecodeTraceStep(
                    t=t,
                    u=u,
                    emitted_id=y,
                    ctx=tuple(ctx),
                    blank_logit=float(logits[blank_id].item()),
                    top_token_id=int(top2_ids[0].item()),
                    top_logit=float(top2_vals[0].item()),
                    second_logit=float(top2_vals[1].item()),
                )
            )
        if y != blank_id:
            token_ids.append(y)
            token_frames.append(t)
            u += 1
            ctx = ctx[1:] + [y]
            dec_in = torch.tensor([ctx], dtype=torch.int64, device=dev)
            dec_out = model.decoder(dec_in, need_pad=False)

        if measure_latency and ((t + 1) % chunk_frames == 0 or t == t_len - 1):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            now = time.perf_counter()
            n_frames_in_chunk = (t % chunk_frames) + 1
            chunk_encode_share = encode_ms * (n_frames_in_chunk / max(1, t_len))
            chunk_latencies_ms.append(chunk_encode_share + (now - chunk_t0) * 1000.0)
            chunk_t0 = now

    if measure_latency and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    decode_ms = (time.perf_counter() - t_dec_start) * 1000.0
    step_logits = torch.stack(logits_list, dim=0) if logits_list else None
    return DecodeOutput(
        token_ids=token_ids,
        token_frames=token_frames,
        text=sp.decode(token_ids),
        step_logits=step_logits,
        trace=trace,
        encode_ms=encode_ms,
        decode_ms=decode_ms,
        chunk_latencies_ms=chunk_latencies_ms,
    )
