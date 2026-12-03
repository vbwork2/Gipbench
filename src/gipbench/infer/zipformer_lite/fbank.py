"""Batched Kaldi 80-dim log-Mel fbank in PyTorch (GPU or CPU).

Matches kaldi-native-fbank / sherpa-onnx options:
16 kHz, 25 ms window every 10 ms (centred, reflected edges), DC removal,
pre-emphasis 0.97, Povey window, 512-pt FFT, power spectrum, 80 mel bins
from 20 Hz to 7600 Hz, log, padded with log(1e-10).
"""

import math
from typing import Sequence

import torch

SR = 16_000
SHIFT = 160
LENGTH = 400
N_FFT = 512
N_MELS = 80
LOW_HZ = 20.0
HIGH_HZ = SR / 2 - 400.0
PREEMPH = 0.97
PAD = math.log(1e-10)


def num_frames(n_samples: int) -> int:
    """Number of Kaldi centred frames for ``n_samples`` at 16 kHz."""
    return (n_samples + SHIFT // 2) // SHIFT


def mel_banks() -> torch.Tensor:
    """Return ``(256, 80)`` Kaldi triangular mel filterbank over FFT bins 0..255."""
    def mel(f: float) -> float:
        return 1127.0 * math.log(1.0 + f / 700.0)

    lo, hi = mel(LOW_HZ), mel(HIGH_HZ)
    step = (hi - lo) / (N_MELS + 1)
    banks = torch.zeros(N_FFT // 2, N_MELS, dtype=torch.float64)
    for m in range(N_MELS):
        left = lo + m * step
        centre = lo + (m + 1) * step
        right = lo + (m + 2) * step
        for i in range(N_FFT // 2):
            x = mel(i * SR / N_FFT)
            if left < x < right:
                banks[i, m] = (x - left) / (centre - left) if x <= centre else (right - x) / (right - centre)
    return banks.float()


class Fbank:
    """Compute batched Kaldi 80-dim fbank tensors on ``device``."""

    def __init__(self, device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        n = torch.arange(LENGTH, dtype=torch.float64)
        self.window = (0.5 - 0.5 * torch.cos(2 * math.pi * n / (LENGTH - 1))).pow(0.85).float().to(self.device)
        self.banks = mel_banks().to(self.device)
        self.offsets = torch.arange(LENGTH, device=self.device)

    def frame_index(self, n_samples: int, base: int) -> torch.Tensor:
        """Sample indices of every frame of one utterance, reflected at both ends."""
        start = torch.arange(num_frames(n_samples), device=self.device) * SHIFT + SHIFT // 2 - LENGTH // 2
        s = start[:, None] + self.offsets
        s = torch.where(s < 0, -s - 1, s)
        s = torch.where(s >= n_samples, 2 * n_samples - 1 - s, s)
        return s.clamp(0, max(0, n_samples - 1)) + base

    @torch.no_grad()
    def __call__(self, waves: Sequence[torch.Tensor]):
        """Convert 1-D float waveforms in ``[-1, 1]`` into ``(B, T_max, 80)`` and ``(B,)`` lengths."""
        if not waves:
            return (
                torch.empty((0, 0, N_MELS), dtype=torch.float32, device=self.device),
                torch.empty((0,), dtype=torch.int64, device=self.device),
            )
        lengths = [num_frames(len(w)) for w in waves]
        bases = [0]
        for w in waves[:-1]:
            bases.append(bases[-1] + len(w))
        flat = torch.cat([w.to(self.device, torch.float32) for w in waves])
        idx = torch.cat([self.frame_index(len(w), b) for w, b in zip(waves, bases)])
        x = flat[idx]
        x = x - x.mean(dim=1, keepdim=True)
        x = torch.cat([x[:, :1] * (1 - PREEMPH), x[:, 1:] - PREEMPH * x[:, :-1]], dim=1) * self.window
        spec = torch.fft.rfft(x, n=N_FFT)
        power = (spec.real.square() + spec.imag.square())[:, : N_FFT // 2]
        feats = (power @ self.banks).clamp_min(torch.finfo(torch.float32).eps).log()
        out = torch.full((len(waves), max(lengths), N_MELS), PAD, dtype=torch.float32, device=self.device)
        for i, part in enumerate(feats.split(lengths)):
            out[i, : lengths[i]] = part
        return out, torch.tensor(lengths, dtype=torch.int64, device=self.device)
