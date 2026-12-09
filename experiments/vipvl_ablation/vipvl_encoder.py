"""Offline-only ViP-VL ChunkFormer 12-block SSL encoder (khanhld/vip-vl-base-vie).

Pure PyTorch implementation matching `khanhld/vip-vl-base-vie/pytorch_model.pt` (`strict=True`),
`config.yaml`, and `global_cmvn` (Kaldi 80-dim log-Mel fbank on PCM16-scaled audio).
Used STRICTLY offline for dialect embedding extraction & post-hoc error auditing.
Never imported by inference or decoding entrypoints.
"""

import json
import math
from pathlib import Path
import sys
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from gipbench.infer.zipformer_lite.fbank import Fbank


class GlobalCMVN(nn.Module):
    def __init__(self, mean: torch.Tensor, istd: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("mean", mean.float())
        self.register_buffer("istd", istd.float())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) * self.istd


class DepthwiseStridingSubsampling8x(nn.Module):
    """8x Conv2d depthwise-striding subsampling matching ChunkFormer `dw_striding`."""

    def __init__(self, idim: int = 80, odim: int = 512) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, odim, kernel_size=3, stride=2),
            nn.ReLU(),
            nn.Conv2d(odim, odim, kernel_size=3, stride=2, groups=odim),
            nn.Conv2d(odim, odim, kernel_size=1, stride=1),
            nn.ReLU(),
            nn.Conv2d(odim, odim, kernel_size=3, stride=2, groups=odim),
            nn.Conv2d(odim, odim, kernel_size=1, stride=1),
            nn.ReLU(),
        )
        # (((idim - 1) // 2 - 1) // 2 - 1) // 2 == 9 for idim=80 -> 512 * 9 = 4608
        f_out = (((idim - 1) // 2 - 1) // 2 - 1) // 2
        self.out = nn.Linear(odim * f_out, odim)

    def forward(self, x: torch.Tensor, x_lens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x: (B, T, 80)
        x = x.unsqueeze(1)  # (B, 1, T, 80)
        x = self.conv(x)
        b, c, t, f = x.size()
        x = self.out(x.transpose(1, 2).contiguous().view(b, t, c * f))
        out_lens = x_lens
        for _ in range(3):
            out_lens = torch.div(out_lens - 1, 2, rounding_mode="floor")
        return x, out_lens.clamp(min=1)


class RelPositionalEncoding(nn.Module):
    """ESPnet/WeNet sinusoidal relative positional encoding returning (pos_emb[1, 2T-1, D])."""

    def __init__(self, d_model: int = 512, max_len: int = 5000) -> None:
        super().__init__()
        self.d_model = int(d_model)
        self.xscale = math.sqrt(self.d_model)
        self.register_buffer("pe", self._build_pe(max_len, d_model), persistent=False)

    @staticmethod
    def _build_pe(length: int, d_model: int) -> torch.Tensor:
        pe_pos = torch.zeros(length, d_model, dtype=torch.float32)
        pe_neg = torch.zeros(length, d_model, dtype=torch.float32)
        pos = torch.arange(0, length, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * -(math.log(10000.0) / d_model))
        pe_pos[:, 0::2] = torch.sin(pos * div)
        pe_pos[:, 1::2] = torch.cos(pos * div)
        pe_neg[:, 0::2] = torch.sin(-pos * div)
        pe_neg[:, 1::2] = torch.cos(-pos * div)
        pe_pos = torch.flip(pe_pos, dims=[0]).unsqueeze(0)
        pe_neg = pe_neg[1:].unsqueeze(0)
        return torch.cat([pe_pos, pe_neg], dim=1)  # (1, 2*length - 1, d_model)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        t = x.size(1)
        if t * 2 - 1 > self.pe.size(1):
            self.pe = self._build_pe(t + 256, self.d_model).to(device=x.device, dtype=x.dtype)
        center = self.pe.size(1) // 2
        pos_emb = self.pe[:, center - t + 1 : center + t].to(device=x.device, dtype=x.dtype)
        return x * self.xscale, pos_emb


class RelPositionMultiHeadAttention(nn.Module):
    """Transformer-XL / WeNet relative-position multi-head attention."""

    def __init__(self, n_head: int = 8, n_feat: int = 512) -> None:
        super().__init__()
        assert n_feat % n_head == 0
        self.h = n_head
        self.d_k = n_feat // n_head
        self.linear_q = nn.Linear(n_feat, n_feat)
        self.linear_k = nn.Linear(n_feat, n_feat)
        self.linear_v = nn.Linear(n_feat, n_feat)
        self.linear_out = nn.Linear(n_feat, n_feat)
        self.linear_pos = nn.Linear(n_feat, n_feat, bias=False)
        self.pos_bias_u = nn.Parameter(torch.Tensor(self.h, self.d_k))
        self.pos_bias_v = nn.Parameter(torch.Tensor(self.h, self.d_k))

    @staticmethod
    def _rel_shift(x: torch.Tensor) -> torch.Tensor:
        # x: (B, H, T, 2T-1) -> (B, H, T, T)
        bsz, nh, t_len, pos_len = x.shape
        zero_pad = torch.zeros((bsz, nh, t_len, 1), device=x.device, dtype=x.dtype)
        x_padded = torch.cat([zero_pad, x], dim=-1)
        x_padded = x_padded.view(bsz, nh, pos_len + 1, t_len)
        x_shifted = x_padded[:, :, 1:].view_as(x)
        return x_shifted[:, :, :, :t_len]

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        pos_emb: torch.Tensor,
        key_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        bsz, t_len, _ = query.size()
        q = self.linear_q(query).view(bsz, t_len, self.h, self.d_k)
        k = self.linear_k(key).view(bsz, t_len, self.h, self.d_k).transpose(1, 2)
        v = self.linear_v(value).view(bsz, t_len, self.h, self.d_k).transpose(1, 2)

        p = self.linear_pos(pos_emb).view(1, pos_emb.size(1), self.h, self.d_k).transpose(1, 2)
        q_with_u = (q + self.pos_bias_u).transpose(1, 2)
        q_with_v = (q + self.pos_bias_v).transpose(1, 2)

        matrix_ac = torch.matmul(q_with_u, k.transpose(-2, -1))
        matrix_bd = self._rel_shift(torch.matmul(q_with_v, p.transpose(-2, -1)))
        scores = (matrix_ac + matrix_bd) / math.sqrt(self.d_k)

        if key_pad_mask is not None:
            scores = scores.masked_fill(key_pad_mask.unsqueeze(1).unsqueeze(2), -1e9)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(bsz, t_len, self.h * self.d_k)
        return self.linear_out(out)


class PositionwiseFeedForward(nn.Module):
    def __init__(self, d_model: int = 512, d_ff: int = 2048) -> None:
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_2(F.silu(self.w_1(x)))


class ConformerConvolutionModule(nn.Module):
    def __init__(self, channels: int = 512, kernel_size: int = 15) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, kernel_size=1)
        self.depthwise_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=(kernel_size - 1) // 2,
            groups=channels,
        )
        self.norm = nn.LayerNorm(channels)
        self.pointwise_conv2 = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, T, C)
        x_c = x.transpose(1, 2)
        if pad_mask is not None:
            x_c = x_c.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x_c = F.glu(self.pointwise_conv1(x_c), dim=1)
        if pad_mask is not None:
            x_c = x_c.masked_fill(pad_mask.unsqueeze(1), 0.0)
        x_c = self.depthwise_conv(x_c)
        x_c = self.norm(x_c.transpose(1, 2)).transpose(1, 2)
        x_c = F.silu(x_c)
        x_c = self.pointwise_conv2(x_c)
        return x_c.transpose(1, 2)


class ViPVLConformerBlock(nn.Module):
    def __init__(self, d_model: int = 512, n_head: int = 8, d_ff: int = 2048, cnn_kernel: int = 15) -> None:
        super().__init__()
        self.norm_ff_macaron = nn.LayerNorm(d_model)
        self.feed_forward_macaron = PositionwiseFeedForward(d_model, d_ff)
        self.norm_mha = nn.LayerNorm(d_model)
        self.self_attn = RelPositionMultiHeadAttention(n_head, d_model)
        self.norm_conv = nn.LayerNorm(d_model)
        self.conv_module = ConformerConvolutionModule(d_model, cnn_kernel)
        self.norm_ff = nn.LayerNorm(d_model)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff)
        self.norm_final = nn.LayerNorm(d_model)

    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = x + 0.5 * self.feed_forward_macaron(self.norm_ff_macaron(x))
        x_mha = self.norm_mha(x)
        x = x + self.self_attn(x_mha, x_mha, x_mha, pos_emb, key_pad_mask=pad_mask)
        x = x + self.conv_module(self.norm_conv(x), pad_mask=pad_mask)
        x = x + 0.5 * self.feed_forward(self.norm_ff(x))
        return self.norm_final(x)


class _ChunkFormerInner(nn.Module):
    """Matches state_dict prefix `encoder.*` in `khanhld/vip-vl-base-vie/pytorch_model.pt`."""

    def __init__(
        self,
        idim: int = 80,
        d_model: int = 512,
        n_head: int = 8,
        d_ff: int = 2048,
        num_blocks: int = 12,
        cnn_kernel: int = 15,
    ) -> None:
        super().__init__()
        self.global_cmvn = GlobalCMVN(torch.zeros(idim), torch.ones(idim))
        self.embed = DepthwiseStridingSubsampling8x(idim=idim, odim=d_model)
        self.rel_pos = RelPositionalEncoding(d_model=d_model)
        self.encoders = nn.ModuleList(
            [ViPVLConformerBlock(d_model, n_head, d_ff, cnn_kernel) for _ in range(num_blocks)]
        )
        self.after_norm = nn.LayerNorm(d_model)

    def forward_layers(
        self,
        fbank: torch.Tensor,
        fbank_lens: torch.Tensor,
        upper_layers: Sequence[int] = (9, 10, 11, 12),
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.global_cmvn(fbank)
        x, out_lens = self.embed(x, fbank_lens)
        x, pos_emb = self.rel_pos(x)
        t_out = x.size(1)
        pad_mask = torch.arange(t_out, device=x.device)[None, :] >= out_lens[:, None]

        wanted = {int(l) for l in upper_layers}
        captured: list[torch.Tensor] = []
        n_blocks = len(self.encoders)
        for idx, block in enumerate(self.encoders):
            x = block(x, pos_emb, pad_mask=pad_mask)
            layer_num = idx + 1
            if layer_num == n_blocks:
                x_out = self.after_norm(x)
                if layer_num in wanted:
                    captured.append(x_out)
            elif layer_num in wanted:
                captured.append(x)

        if not captured:
            captured.append(self.after_norm(x))
        # Average selected upper layers -> (B, T_out, 512)
        agg = torch.stack(captured, dim=0).mean(dim=0)
        return agg, out_lens


class ViPVLChunkFormerEncoder(nn.Module):
    """Offline wrapper extracting 1024-dim Statistics-Pooled embeddings from `khanhld/vip-vl-base-vie`."""

    def __init__(
        self,
        config_dict: Dict,
        device: str | torch.device = "cpu",
        upper_layers: Sequence[int] = (9, 10, 11, 12),
    ) -> None:
        super().__init__()
        ec = config_dict["encoder_conf"]
        self.encoder = _ChunkFormerInner(
            idim=int(config_dict.get("input_dim", 80)),
            d_model=int(ec["output_size"]),
            n_head=int(ec["attention_heads"]),
            d_ff=int(ec["linear_units"]),
            num_blocks=int(ec["num_blocks"]),
            cnn_kernel=int(ec["cnn_module_kernel"]),
        )
        self.upper_layers = tuple(int(x) for x in upper_layers)
        self.dev = torch.device(device)
        self.fbank = Fbank(device=self.dev)

    def compute_fbank_pcm16(self, waveform: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        # WeNet/ChunkFormer global_cmvn expects int16-scaled PCM waveforms.
        pcm16 = np.asarray(waveform, dtype=np.float32) * 32768.0
        wav_t = torch.from_numpy(pcm16)
        return self.fbank([wav_t])

    @torch.inference_mode()
    def compute_cmvn_fbank(self, waveform: np.ndarray) -> torch.Tensor:
        fb, _ = self.compute_fbank_pcm16(waveform)
        return self.encoder.global_cmvn(fb.to(self.dev))[0]

    @torch.inference_mode()
    def extract_utterance_embedding(self, waveform: np.ndarray) -> np.ndarray:
        self.eval()
        fb, fb_lens = self.compute_fbank_pcm16(waveform)
        fb = fb.to(self.dev)
        fb_lens = fb_lens.to(self.dev)
        # Ensure minimum frames for 8x dw_striding conv (needs >= 15 frames)
        if fb.size(1) < 16:
            pad_n = 16 - fb.size(1)
            fb = F.pad(fb, (0, 0, 0, pad_n), mode="replicate")
            fb_lens = fb_lens + pad_n
        hidden, out_lens = self.encoder.forward_layers(fb, fb_lens, upper_layers=self.upper_layers)
        t_valid = int(out_lens[0].item())
        h = hidden[0, :t_valid, :].float()  # (T', 512)
        mean = h.mean(dim=0)
        std = h.std(dim=0, unbiased=False) if t_valid > 1 else torch.zeros_like(mean)
        emb = torch.cat([mean, std], dim=0)  # (1024,)
        return emb.detach().cpu().numpy().astype(np.float32)


def load_vipvl_encoder(
    repo_id: str = "khanhld/vip-vl-base-vie",
    local_dir: Optional[Path] = None,
    device: str | torch.device = "cuda",
    upper_layers: Sequence[int] = (9, 10, 11, 12),
) -> ViPVLChunkFormerEncoder:
    from huggingface_hub import hf_hub_download

    if local_dir is not None:
        cfg_p = Path(local_dir) / "config.yaml"
        ckpt_p = Path(local_dir) / "pytorch_model.pt"
        cmvn_p = Path(local_dir) / "global_cmvn"
    else:
        try:
            cfg_p = Path(hf_hub_download(repo_id, "config.yaml", local_files_only=True))
            ckpt_p = Path(hf_hub_download(repo_id, "pytorch_model.pt", local_files_only=True))
            cmvn_p = Path(hf_hub_download(repo_id, "global_cmvn", local_files_only=True))
        except Exception:
            cfg_p = Path(hf_hub_download(repo_id, "config.yaml"))
            ckpt_p = Path(hf_hub_download(repo_id, "pytorch_model.pt"))
            cmvn_p = Path(hf_hub_download(repo_id, "global_cmvn"))

    cfg = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    model = ViPVLChunkFormerEncoder(cfg, device=dev, upper_layers=upper_layers)

    sd = torch.load(str(ckpt_p), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "model" in sd:
        sd = sd["model"]
    model.load_state_dict(sd, strict=True)

    # Also cross-check global_cmvn JSON if present
    if cmvn_p.is_file():
        cmvn = json.loads(cmvn_p.read_text(encoding="utf-8"))
        n = float(cmvn["frame_num"])
        mean_j = torch.tensor(cmvn["mean_stat"], dtype=torch.float32) / n
        if not torch.allclose(mean_j, model.encoder.global_cmvn.mean.cpu(), atol=1e-3):
            raise AssertionError("Mismatch between pytorch_model.pt global_cmvn and global_cmvn JSON")

    model.to(dev)
    model.eval()
    return model
