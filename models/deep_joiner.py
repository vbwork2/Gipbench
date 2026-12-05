"""DeepJoinerMLP and hook-instrumented TrackAJoiner for VietNote-Zipformer-78M."""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


class SwiGLUBlock(nn.Module):
    """Residual SwiGLU MLP block with deterministic hook_act point and L1 tracking."""

    def __init__(self, dim: int, hidden_dim: int = 2048, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = RMSNorm(dim)
        self.gate_up_proj = nn.Linear(dim, 2 * hidden_dim)
        self.hook_act = nn.Identity()
        self.dropout = nn.Dropout(dropout)
        self.down_proj = nn.Linear(hidden_dim, dim)
        self._last_l1: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u, v = self.gate_up_proj(self.norm(x)).chunk(2, dim=-1)
        act = self.hook_act(F.silu(u) * v)
        if self.training:
            self._last_l1 = act.abs().mean()
        else:
            self._last_l1 = None
        return x + self.down_proj(self.dropout(act))


class TrackAJoiner(nn.Module):
    """Track A Joiner matching Icefall Joiner state_dict and math bit-for-bit with hook points."""

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        joiner_dim: int,
        vocab_size: int,
    ) -> None:
        super().__init__()
        self.encoder_proj = nn.Linear(encoder_dim, joiner_dim)
        self.decoder_proj = nn.Linear(decoder_dim, joiner_dim)
        self.output_linear = nn.Linear(joiner_dim, vocab_size)
        self.hook_am = nn.Identity()
        self.hook_lm = nn.Identity()
        self.hook_base_tanh = nn.Identity()

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_out: torch.Tensor,
        project_input: bool = True,
    ) -> torch.Tensor:
        assert encoder_out.ndim == decoder_out.ndim, (
            encoder_out.shape,
            decoder_out.shape,
        )
        if project_input:
            am = self.encoder_proj(encoder_out)
            lm = self.decoder_proj(decoder_out)
        else:
            am = encoder_out
            lm = decoder_out
        am = self.hook_am(am)
        lm = self.hook_lm(lm)
        z0 = self.hook_base_tanh(torch.tanh(am + lm))
        return self.output_linear(z0)


class DeepJoinerMLP(nn.Module):
    """Dual-Stream Arbitration Residual Joiner initialized with Residual Warm-Start."""

    def __init__(
        self,
        encoder_dim: int,
        decoder_dim: int,
        joiner_dim: int,
        vocab_size: int,
        mlp_dim: int = 2048,
        num_layers: int = 2,
        dropout: float = 0.1,
        modality_dropout: float = 0.0,
        init_res_scale: float = 1.0,
    ) -> None:
        super().__init__()
        self.encoder_dim = encoder_dim
        self.decoder_dim = decoder_dim
        self.joiner_dim = joiner_dim
        self.vocab_size = vocab_size
        self.mlp_dim = mlp_dim
        self.num_layers = num_layers
        self.modality_dropout = float(modality_dropout)

        # Base projections matching Icefall Joiner state_dict keys.
        self.encoder_proj = nn.Linear(encoder_dim, joiner_dim)
        self.decoder_proj = nn.Linear(decoder_dim, joiner_dim)
        self.output_linear = nn.Linear(joiner_dim, vocab_size)
        self.hook_am = nn.Identity()
        self.hook_lm = nn.Identity()
        self.hook_base_tanh = nn.Identity()

        # Dual-stream arbitration residual branch.
        self.fusion_in = nn.Linear(joiner_dim * 3, joiner_dim)
        self.mlp_blocks = nn.ModuleList(
            [SwiGLUBlock(dim=joiner_dim, hidden_dim=mlp_dim, dropout=dropout) for _ in range(num_layers)]
        )
        self.out_proj = nn.Linear(joiner_dim, joiner_dim)
        nn.init.zeros_(self.out_proj.weight)
        nn.init.zeros_(self.out_proj.bias)
        self.res_scale = nn.Parameter(torch.tensor(float(init_res_scale)))
        self.last_delta: Optional[torch.Tensor] = None

    def train(self, mode: bool = True) -> "DeepJoinerMLP":
        super().train(mode)
        if not mode:
            self.last_delta = None
            for block in self.mlp_blocks:
                block._last_l1 = None
        return self

    def forward_with_base(
        self,
        encoder_out: torch.Tensor,
        decoder_out: torch.Tensor,
        project_input: bool = True,
    ):
        """Return (logits, z0, delta) so Stage 1 KL and Delta-L2 reuse z0/delta at zero extra Encoder cost."""
        assert encoder_out.ndim == decoder_out.ndim, (
            encoder_out.shape,
            decoder_out.shape,
        )
        if project_input:
            am = self.encoder_proj(encoder_out)
            lm = self.decoder_proj(decoder_out)
        else:
            am = encoder_out
            lm = decoder_out

        if self.training and self.modality_dropout > 0.0:
            keep_shape = (lm.shape[0],) + (1,) * (lm.ndim - 1)
            keep_mask = (
                torch.rand(keep_shape, device=lm.device, dtype=lm.dtype) >= self.modality_dropout
            ).to(lm.dtype)
            lm = lm * keep_mask

        am = self.hook_am(am)
        lm = self.hook_lm(lm)
        z0 = self.hook_base_tanh(torch.tanh(am + lm))

        am_b, lm_b = torch.broadcast_tensors(am, lm)
        fused = torch.cat([am_b, lm_b, am_b * lm_b], dim=-1)
        h = self.fusion_in(fused)
        for block in self.mlp_blocks:
            h = block(h)

        delta = self.res_scale * self.out_proj(h)
        self.last_delta = delta
        z_out = z0 + delta
        return self.output_linear(z_out), z0, delta

    def forward(
        self,
        encoder_out: torch.Tensor,
        decoder_out: torch.Tensor,
        project_input: bool = True,
    ) -> torch.Tensor:
        logits, _, _ = self.forward_with_base(encoder_out, decoder_out, project_input=project_input)
        return logits

    def get_l1_sparsity_loss(self) -> torch.Tensor:
        """Return mean L1 sparsity across SwiGLU activations during training, else 0."""
        device = self.out_proj.weight.device
        if not self.training:
            for block in self.mlp_blocks:
                block._last_l1 = None
            return torch.zeros((), device=device, dtype=torch.float32)

        terms = []
        for block in self.mlp_blocks:
            if block._last_l1 is not None:
                terms.append(block._last_l1)
                block._last_l1 = None
        if not terms:
            return torch.zeros((), device=device, dtype=torch.float32)
        return torch.stack(terms).mean()
