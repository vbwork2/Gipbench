"""Unit tests for gipbench.infer.zipformer_lite (CPU mock transducer, no ONNX files required)."""

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from gipbench.infer.adapters import build_adapter
from gipbench.infer.hybrid import vn_words
from gipbench.infer.zipformer_lite.engine import Busy, LiteEngine, TooLong, VRAM_PROFILES
from gipbench.infer.zipformer_lite.fbank import N_MELS, PAD, SR, Fbank, num_frames
from gipbench.infer.zipformer_lite.transducer import FRAME_S, out_frames


class MockTransducer:
    """Deterministic mock transducer emitting token 3 at frame index 100 (t=4.0s) and token 4 near end."""

    def __init__(self, enc_dim: int = 16, vocab_size: int = 8):
        self.device = torch.device("cpu")
        self.enc_dim = enc_dim
        self.vocab_size = vocab_size
        self.blank = 0
        self.unk = 2
        self.releases = 0
        self.symbols = {0: "<blk>", 1: "<sos/eos>", 2: "<unk>", 3: " xin", 4: " chào", 5: " bạn"}

    def prefill(self, waves):
        lengths = [max(1, out_frames(num_frames(len(w)))) for w in waves]
        t_max = max(lengths)
        enc = torch.zeros(len(waves), t_max, self.enc_dim, dtype=torch.float32)
        for i, n_fr in enumerate(lengths):
            if n_fr > 2:
                # Frame 1 (0.04s): kept in single/first window, dropped in window 1 (< 2.0s)
                enc[i, 1, 0] = 1.0
                # Middle frame: safely inside [2.0s, 28.0s] for 23s-30s windows
                enc[i, n_fr // 2, 1] = 1.0
                # Last frame: dropped in non-final 30s window (>= 28.0s), kept in single/last window
                enc[i, n_fr - 1, 2] = 1.0
        return enc, torch.tensor(lengths, dtype=torch.int64), None

    def decode(self, ctx: torch.Tensor) -> torch.Tensor:
        return torch.zeros(ctx.shape[0], self.enc_dim, dtype=torch.float32)

    def join(self, enc: torch.Tensor, dec: torch.Tensor) -> torch.Tensor:
        b = enc.shape[0]
        logits = torch.zeros(b, self.vocab_size, dtype=torch.float32)
        logits[:, 0] = 2.0
        logits[enc[:, 0] > 0.5, 3] = 5.0
        logits[enc[:, 1] > 0.5, 4] = 5.0
        logits[enc[:, 2] > 0.5, 5] = 5.0
        return logits

    def result(self, tokens, frames, logps):
        syms = [self.symbols[int(k)] for k in tokens]
        hyp = "".join(syms).strip()
        return {
            "hyp": hyp,
            "text": hyp,
            "tokens": syms,
            "timestamps": [round(float(f) * FRAME_S, 3) for f in frames],
            "ys_log_probs": [round(float(p), 4) for p in logps],
        }


class TestZipformerLite(unittest.TestCase):
    def test_fbank_shape_padding_and_determinism(self):
        fb = Fbank("cpu")
        w1 = torch.linspace(-0.2, 0.2, SR)
        w2 = torch.linspace(-0.2, 0.2, SR // 2)
        feats, lens = fb([w1, w2])
        self.assertEqual(tuple(feats.shape), (2, 100, N_MELS))
        self.assertEqual(lens.tolist(), [100, 50])
        self.assertTrue(torch.allclose(feats[1, 50:], torch.full((50, N_MELS), PAD)))
        feats2, _ = fb([w1, w2])
        self.assertTrue(torch.equal(feats, feats2))
        empty_f, empty_l = fb([])
        self.assertEqual(tuple(empty_f.shape), (0, 0, N_MELS))
        self.assertEqual(empty_l.numel(), 0)

    def test_windows_tiling(self):
        eng = LiteEngine(MockTransducer(), num_slots=2, admit_max=2, window_s=30.0, extra_s=2.0, cuda_graph=False)
        try:
            self.assertEqual(eng.windows(5 * SR), [(0, 5 * SR, (0.0, math.inf))])
            self.assertEqual(eng.windows(30 * SR), [(0, 30 * SR, (0.0, math.inf))])
            w49 = eng.windows(49 * SR)
            self.assertEqual(len(w49), 2)
            self.assertEqual(w49[0], (0, 30 * SR, (0.0, 28.0)))
            self.assertEqual(w49[1], (26 * SR, 49 * SR, (2.0, math.inf)))
            w100 = eng.windows(100 * SR)
            self.assertEqual(len(w100), 4)
        finally:
            eng.close()

    def test_continuous_batching_sliding_window_and_vn_words(self):
        asr = MockTransducer()
        eng = LiteEngine(asr, num_slots=4, admit_max=2, window_s=30.0, extra_s=2.0, max_pending_s=200.0, cuda_graph=False)
        try:
            # Empty audio resolves immediately
            t0, f0, l0 = eng.submit(np.zeros(0, dtype=np.float32)).result(timeout=5)
            self.assertEqual(len(t0), 0)

            # Short + long (49s -> 2 windows) submitted concurrently
            fut_short = eng.submit(np.zeros(2 * SR, dtype=np.float32))
            fut_long = eng.submit(np.zeros(49 * SR, dtype=np.float32))
            res_short = asr.result(*fut_short.result(timeout=10))
            res_long = asr.result(*fut_long.result(timeout=10))
            self.assertEqual(res_short["hyp"], "xin chào bạn")
            self.assertIsNotNone(vn_words(res_short))
            # Window 0 keeps frame 1 (" xin") and mid (" chào"), drops last (>=28s)
            # Window 1 drops frame 1 (<2s), keeps mid (" chào") and last (" bạn")
            self.assertEqual(res_long["tokens"], [" xin", " chào", " chào", " bạn"])
            self.assertGreater(res_long["timestamps"][-1], 40.0)

            with self.assertRaises(TooLong):
                eng.submit(np.zeros(int(301 * SR), dtype=np.float32))
        finally:
            eng.close()

    def test_blank_penalty_suppresses_emission_and_busy_limit(self):
        asr = MockTransducer()
        # With blank_penalty = -10.0 (boosts blank by +10), emissions are suppressed
        eng = LiteEngine(asr, num_slots=2, admit_max=1, max_pending_s=5.0, blank_penalty=-10.0, cuda_graph=False)
        try:
            toks, _, _ = eng.submit(np.zeros(2 * SR, dtype=np.float32)).result(timeout=10)
            self.assertEqual(len(toks), 0)

            # Busy check when pending_s + seconds > max_pending_s
            eng_busy = LiteEngine(asr, num_slots=1, admit_max=1, max_pending_s=1.5, cuda_graph=False)
            try:
                with self.assertRaises(Busy):
                    eng_busy.submit(np.zeros(2 * SR, dtype=np.float32))
            finally:
                eng_busy.close()
        finally:
            eng.close()

    def test_adapter_factory_and_profiles(self):
        self.assertIn("rtx3050_4gb", VRAM_PROFILES)
        self.assertEqual(VRAM_PROFILES["rtx3050_4gb"]["num_slots"], 4)
        with tempfile.TemporaryDirectory() as td:
            ad = build_adapter(
                {
                    "engine": "zipformer_lite",
                    "system": "vn_lite",
                    "model": {"id": "VietNote-Zipformer-78M", "dir": td},
                    "inference_mode": "open_vocab",
                    "decode": {"profile": "rtx3050_4gb", "device": "cpu"},
                },
                Path(td),
            )
            self.assertEqual(ad.info.engine, "zipformer_lite")
            self.assertEqual(ad.info.sample_rate, SR)


if __name__ == "__main__":
    unittest.main()
