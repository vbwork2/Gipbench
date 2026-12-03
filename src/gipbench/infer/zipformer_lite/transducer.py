"""Zipformer offline transducer wrapper for VietNote-78M and GipFormer-68M.

Supports both full GPU zero-copy IO-Binding (when ONNX Runtime CUDAExecutionProvider
is present) and hybrid/CPU fallback (PyTorch fbank + decoder/joiner on ``device``,
ONNX encoder on CPUExecutionProvider).
"""

import re
from typing import Dict, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from gipbench.infer.zipformer_lite.fbank import Fbank

FRAME_S = 0.04
START = (-1, 0)
REQUIRED_DEC_WEIGHTS = (
    "decoder.embedding.weight",
    "decoder.conv.weight",
    "decoder_proj.weight",
    "decoder_proj.bias",
)
REQUIRED_JOIN_WEIGHTS = ("output_linear.weight", "output_linear.bias")


def out_frames(feature_frames: int) -> int:
    """Zipformer Conv2dSubsampling output length matching ``encoder_out_lens``."""
    return ((feature_frames - 7) // 2 + 1) // 2


def onnx_weights(path: str, device: torch.device) -> Dict[str, torch.Tensor]:
    """Load ONNX graph initializers directly into PyTorch tensors on ``device``."""
    import onnx
    from onnx import numpy_helper

    model = onnx.load(str(path))
    weights = {
        t.name: torch.from_numpy(numpy_helper.to_array(t).copy()).to(device)
        for t in model.graph.initializer
    }
    if any(k.endswith("_quantized") for k in weights):
        raise ValueError(
            f"Quantized ONNX weights detected in {path}; zipformer_lite requires FP32 decoder/joiner ONNX files."
        )
    return weights


def _validate_weights(weights: Dict[str, torch.Tensor], required: Sequence[str], kind: str, path: str) -> None:
    missing = [k for k in required if k not in weights]
    if missing:
        raise ValueError(f"{kind} ONNX {path} missing required FP32 initializers: {missing}")


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested for LiteTransducer but torch.cuda.is_available() is False")
    return dev


class LiteTransducer:
    """Offline Zipformer transducer with dynamic model dims and ORT provider fallback."""

    def __init__(
        self,
        paths: Dict[str, str],
        device: str = "auto",
        gpu_mem_gb: Optional[float] = None,
        num_threads: int = 2,
        release_gb: float = 0.0,
    ):
        import onnxruntime as ort

        self.device = resolve_device(device)
        self.fbank = Fbank(self.device)
        self.dec_w = onnx_weights(paths["decoder"], self.device)
        self.join_w = onnx_weights(paths["joiner"], self.device)
        _validate_weights(self.dec_w, REQUIRED_DEC_WEIGHTS, "decoder", paths["decoder"])
        _validate_weights(self.join_w, REQUIRED_JOIN_WEIGHTS, "joiner", paths["joiner"])

        emb_w = self.dec_w["decoder.embedding.weight"]
        conv_w = self.dec_w["decoder.conv.weight"]
        self.vocab_size, self.enc_dim = int(emb_w.shape[0]), int(emb_w.shape[1])
        self.conv_groups = int(conv_w.shape[0] // conv_w.shape[1])
        self.context_size = int(conv_w.shape[2])

        self.symbols: Dict[int, str] = {}
        with open(paths["tokens"], encoding="utf-8") as handle:
            for line in handle:
                line = line.rstrip("\n")
                if not line:
                    continue
                sym, idx = line.rsplit(" ", 1)
                self.symbols[int(idx)] = sym.replace("▁", " ")
        self.blank = next((i for i, s in self.symbols.items() if s == "<blk>"), 0)
        self.unk = next((i for i, s in self.symbols.items() if s == "<unk>"), 2)

        available = ort.get_available_providers()
        self.use_ort_cuda = self.device.type == "cuda" and "CUDAExecutionProvider" in available
        self.stream = torch.cuda.Stream(self.device) if self.device.type == "cuda" else None

        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = num_threads
        so.log_severity_level = 3

        providers = ["CPUExecutionProvider"]
        if self.use_ort_cuda:
            if hasattr(ort, "preload_dlls"):
                ort.preload_dlls()
            cuda_opts = {
                "device_id": self.device.index or 0,
                "cudnn_conv_algo_search": "HEURISTIC",
                "arena_extend_strategy": "kSameAsRequested",
                "has_user_compute_stream": "1",
                "user_compute_stream": str(self.stream.cuda_stream),
            }
            if gpu_mem_gb:
                cuda_opts["gpu_mem_limit"] = str(int(gpu_mem_gb * 2**30))
            providers.insert(0, ("CUDAExecutionProvider", cuda_opts))

        self.encoder = ort.InferenceSession(str(paths["encoder"]), so, providers=providers)
        self.ort_provider = self.encoder.get_providers()[0]
        self.use_ort_cuda = self.ort_provider == "CUDAExecutionProvider"

        self.run_options = ort.RunOptions()
        self.release_options = ort.RunOptions()
        if self.use_ort_cuda:
            self.release_options.add_run_config_entry(
                "memory.enable_memory_arena_shrinkage", f"gpu:{self.device.index or 0}"
            )
        self.release_bytes = int(release_gb * 2**30) if (self.use_ort_cuda and release_gb > 0) else 0
        self.releases = 0

    @torch.no_grad()
    def prefill(self, waves: Sequence[np.ndarray]):
        """Run batched fbank + ONNX encoder -> ``(enc (G, T', D), lens (G,), ready_event)``."""
        wave_tensors = [torch.from_numpy(np.asarray(w, dtype=np.float32)) for w in waves]
        if not self.use_ort_cuda:
            x, x_lens = self.fbank(wave_tensors)
            out, lens = self.encoder.run(
                None,
                {"x": x.cpu().numpy(), "x_lens": x_lens.cpu().numpy()},
            )
            return (
                torch.from_numpy(out).to(self.device),
                torch.from_numpy(lens).to(self.device),
                None,
            )

        with torch.cuda.stream(self.stream):
            x, x_lens = self.fbank(wave_tensors)
            g, t, _ = x.shape
            out = torch.empty(g, max(1, out_frames(t)), self.enc_dim, dtype=torch.float32, device=self.device)
            lens = torch.empty(g, dtype=torch.int64, device=self.device)
            io, d = self.encoder.io_binding(), self.device.index or 0
            io.bind_input("x", "cuda", d, np.float32, list(x.shape), x.contiguous().data_ptr())
            io.bind_input("x_lens", "cuda", d, np.int64, [g], x_lens.contiguous().data_ptr())
            io.bind_output("encoder_out", "cuda", d, np.float32, list(out.shape), out.data_ptr())
            io.bind_output("encoder_out_lens", "cuda", d, np.int64, [g], lens.data_ptr())
            options = self.run_options
            if self.release_bytes:
                free, total = torch.cuda.mem_get_info(self.device)
                if total - free > self.release_bytes:
                    options = self.release_options
                    self.releases += 1
            self.encoder.run_with_iobinding(io, options)
            ready = torch.cuda.Event()
            ready.record(self.stream)
        return out, lens, ready

    def decode(self, ctx: torch.Tensor) -> torch.Tensor:
        """Compute predictor embedding for token context ``(B, context_size)`` where ``-1`` is pad."""
        e = self.dec_w["decoder.embedding.weight"][ctx.clamp_min(0)] * (ctx >= 0).unsqueeze(-1)
        h = F.conv1d(e.transpose(1, 2), self.dec_w["decoder.conv.weight"], groups=self.conv_groups).squeeze(-1).relu()
        return F.linear(h, self.dec_w["decoder_proj.weight"], self.dec_w["decoder_proj.bias"])

    def join(self, enc: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        """Compute joiner logits ``(B, vocab_size)``."""
        return F.linear(
            torch.tanh(enc + dec),
            self.join_w["output_linear.weight"],
            self.join_w["output_linear.bias"],
        )

    def result(self, tokens: np.ndarray, frames: np.ndarray, logps: np.ndarray) -> Dict:
        """Format decoded tokens into GipBench / Hybrid-v2 compatible token-info dict."""
        syms = [self.symbols[int(k)] for k in tokens]
        hyp = re.sub(r"\s+", " ", "".join(syms)).strip()
        return {
            "hyp": hyp,
            "text": hyp,
            "tokens": syms,
            "timestamps": [round(float(f) * FRAME_S, 3) for f in frames],
            "ys_log_probs": [round(float(p), 4) for p in logps],
        }
