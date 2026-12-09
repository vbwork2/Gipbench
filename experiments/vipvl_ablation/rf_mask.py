"""Method 3 (M3): Receptive-Field-Aligned Structured Masking (RF-Mask).

Aligned to Zipformer2's 4x (40 ms/frame) subsampling receptive field:
- Frozen-encoder default: contiguous spans of 2-3 frames (80-120 ms) with target ratio 0.15-0.20,
  keeping single-syllable English CS words (~200-350 ms) partially observable.
- Negative control (--rf-mask-naive-400ms): 10-frame (400 ms) spans at 0.45 masking ratio.
- Unfrozen-encoder pre-subsampling mode: 8-16 frames (80-160 ms) at 10 ms fbank rate.
"""

import math
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


def extract_contiguous_spans(mask_1d: torch.Tensor) -> List[Tuple[int, int]]:
    """Return list of (start_idx, span_length) for contiguous True segments in a 1-D bool tensor."""
    m = mask_1d.detach().cpu().tolist()
    spans: List[Tuple[int, int]] = []
    i = 0
    n = len(m)
    while i < n:
        if m[i]:
            j = i
            while j < n and m[j]:
                j += 1
            spans.append((i, j - i))
            i = j
        else:
            i += 1
    return spans


def sample_structured_time_mask(
    lengths: torch.Tensor,
    max_len: int,
    mask_ratio: float = 0.175,
    min_frames: int = 2,
    max_frames: int = 3,
    min_utt_frames: int = 6,
    max_utt_mask_ratio: float = 0.35,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Sample gap-separated contiguous time-block masks of length in [min_frames, max_frames].

    Every placed span maintains at least 1 unmasked frame gap on both sides so adjacent spans
    never merge into a span longer than `max_frames`.
    """
    bsz = int(lengths.size(0))
    device = lengths.device
    mask = torch.zeros((bsz, max_len), dtype=torch.bool, device="cpu")
    lengths_cpu = lengths.detach().cpu().tolist()

    for b, t_len in enumerate(lengths_cpu):
        t_len = int(t_len)
        if t_len < min_utt_frames or t_len < min_frames or mask_ratio <= 0.0:
            continue

        cap = min(t_len, int(math.floor(t_len * max_utt_mask_ratio)))
        if cap < min_frames:
            continue
        target_f = min(float(cap), float(t_len) * float(mask_ratio))
        masked_count = 0
        row_mask = mask[b]

        # Bounded greedy placement with 1-frame non-merging buffer.
        max_attempts = max(16, t_len * 2)
        for _ in range(max_attempts):
            rem = target_f - float(masked_count)
            if rem <= 0.0 or masked_count + min_frames > cap:
                break

            if min_frames == max_frames:
                span_len = min_frames
            else:
                span_len = int(
                    torch.randint(min_frames, max_frames + 1, (1,), generator=generator).item()
                )

            if masked_count + span_len > cap:
                # Try minimum span if it fits within cap.
                if masked_count + min_frames <= cap:
                    span_len = min_frames
                else:
                    break

            # If remaining budget is smaller than span_len, accept probabilistically so expected
            # effective ratio over utterances matches `mask_ratio` without exceeding `cap`.
            if rem < float(span_len):
                prob = max(0.0, rem / float(span_len))
                u = float(torch.rand((1,), generator=generator).item())
                if u >= prob:
                    break

            # Collect valid start indices where [max(0, s-1) : min(t_len, s+span_len+1)] is unmasked.
            valid_starts: List[int] = []
            max_s = t_len - span_len
            for s in range(0, max_s + 1):
                left = max(0, s - 1)
                right = min(t_len, s + span_len + 1)
                if not bool(row_mask[left:right].any().item()):
                    valid_starts.append(s)

            if not valid_starts:
                break

            pick_idx = int(torch.randint(0, len(valid_starts), (1,), generator=generator).item())
            start = valid_starts[pick_idx]
            row_mask[start : start + span_len] = True
            masked_count += span_len

    return mask.to(device=device)


class StructuredTimeBlockMask(nn.Module):
    """Training-only RF-aligned contiguous time-block masking on 40 ms encoder features."""

    def __init__(
        self,
        dim: int = 512,
        mask_ratio: float = 0.175,
        min_frames: int = 2,
        max_frames: int = 3,
        min_utt_frames: int = 6,
        max_utt_mask_ratio: float = 0.35,
        replacement: str = "learnable",
        naive_400ms: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.naive_400ms = bool(naive_400ms)
        if self.naive_400ms:
            self.mask_ratio = 0.45
            self.min_frames = 10
            self.max_frames = 10
            self.min_utt_frames = 12
            self.max_utt_mask_ratio = 0.60
        else:
            self.mask_ratio = float(mask_ratio)
            self.min_frames = int(min_frames)
            self.max_frames = int(max_frames)
            self.min_utt_frames = int(min_utt_frames)
            self.max_utt_mask_ratio = float(max_utt_mask_ratio)

        if replacement not in ("learnable", "zero_rescale"):
            raise ValueError(f"Unsupported replacement mode: {replacement}")
        self.replacement = replacement
        if self.replacement == "learnable":
            self.mask_embed = nn.Parameter(torch.zeros(self.dim))
        else:
            self.register_parameter("mask_embed", None)

    def forward(
        self,
        x: torch.Tensor,
        lengths: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Apply contiguous time-block masking during training; no-op in eval."""
        if not self.training:
            return x, None

        bsz, t_max, _ = x.shape
        mask = sample_structured_time_mask(
            lengths=lengths,
            max_len=t_max,
            mask_ratio=self.mask_ratio,
            min_frames=self.min_frames,
            max_frames=self.max_frames,
            min_utt_frames=self.min_utt_frames,
            max_utt_mask_ratio=self.max_utt_mask_ratio,
            generator=generator,
        )
        if not bool(mask.any().item()):
            return x, mask

        mask_exp = mask.unsqueeze(-1)
        if self.replacement == "learnable":
            fill = self.mask_embed.to(dtype=x.dtype, device=x.device).view(1, 1, self.dim)
            x_masked = torch.where(mask_exp, fill.expand_as(x), x)
        else:
            # Zero out masked frames and rescale per utterance by observed frame fraction.
            valid = (torch.arange(t_max, device=x.device)[None, :] < lengths[:, None])
            n_valid = valid.sum(dim=1).clamp(min=1).to(x.dtype)
            n_kept = (valid & (~mask)).sum(dim=1).clamp(min=1).to(x.dtype)
            scale = (n_valid / n_kept).view(bsz, 1, 1)
            x_masked = torch.where(mask_exp, torch.zeros_like(x), x) * scale

        return x_masked, mask


class PreSubsamplingRFMask(nn.Module):
    """Training-only RF-aligned SpecAugment time-masking on 10 ms log-Mel inputs (8-16 frames = 80-160 ms)."""

    def __init__(
        self,
        mask_ratio: float = 0.175,
        min_frames: int = 8,
        max_frames: int = 16,
        min_utt_frames: int = 24,
        max_utt_mask_ratio: float = 0.35,
        naive_400ms: bool = False,
    ) -> None:
        super().__init__()
        self.naive_400ms = bool(naive_400ms)
        if self.naive_400ms:
            self.mask_ratio = 0.45
            self.min_frames = 40
            self.max_frames = 40
            self.min_utt_frames = 48
            self.max_utt_mask_ratio = 0.60
        else:
            self.mask_ratio = float(mask_ratio)
            self.min_frames = int(min_frames)
            self.max_frames = int(max_frames)
            self.min_utt_frames = int(min_utt_frames)
            self.max_utt_mask_ratio = float(max_utt_mask_ratio)

    def forward(
        self,
        fbank: torch.Tensor,
        lengths: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if not self.training:
            return fbank, None

        mask = sample_structured_time_mask(
            lengths=lengths,
            max_len=int(fbank.size(1)),
            mask_ratio=self.mask_ratio,
            min_frames=self.min_frames,
            max_frames=self.max_frames,
            min_utt_frames=self.min_utt_frames,
            max_utt_mask_ratio=self.max_utt_mask_ratio,
            generator=generator,
        )
        if not bool(mask.any().item()):
            return fbank, mask
        # Mean-replace per utterance (standard SpecAugment convention on log-Mel).
        bsz, t_max, _ = fbank.shape
        valid = (torch.arange(t_max, device=fbank.device)[None, :] < lengths[:, None]).unsqueeze(-1).to(fbank.dtype)
        utt_mean = (fbank * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        return torch.where(mask.unsqueeze(-1), utt_mean.expand_as(fbank), fbank), mask
