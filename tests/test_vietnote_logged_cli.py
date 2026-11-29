"""Unit tests for vietnote_logged_cli.py freezing, differential LR, speed-suffix stripping, and compact checkpoints."""

import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/diagnostics"))
import vietnote_logged_cli as cli  # noqa: E402


class _TinyAsr(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder_embed = nn.Linear(4, 4)
        self.encoder = nn.ModuleDict({"encoders": nn.ModuleList([nn.Linear(4, 4), nn.Linear(4, 4)])})
        self.decoder = nn.Linear(4, 4)
        self.joiner = nn.Linear(4, 4)


class _AttrDict(dict):
    def __getattr__(self, k):
        return self[k]


class TestVietNoteLoggedCli(unittest.TestCase):
    def test_strip_speed_suffix(self):
        self.assertEqual(cli.strip_speed_suffix("utt_001_sp0.9"), "utt_001")
        self.assertEqual(cli.strip_speed_suffix("utt_001_sp1.1"), "utt_001")
        self.assertEqual(cli.strip_speed_suffix("utt_001"), "utt_001")

    def test_freeze_modules_and_encoder_lr_scale(self):
        model = _TinyAsr()

        def fake_groups(m, lr, include_names=False):
            return [
                {"named_params": [(n, p) for n, p in m.named_parameters() if n.startswith(("encoder.", "encoder_embed.")) and p.requires_grad], "params": [], "lr": lr},
                {"named_params": [(n, p) for n, p in m.named_parameters() if not n.startswith(("encoder.", "encoder_embed.")) and p.requires_grad], "params": [], "lr": lr},
            ]

        fake_ft = types.SimpleNamespace(get_parameter_groups_with_lrs=fake_groups)
        with tempfile.TemporaryDirectory() as tmp:
            exp = Path(tmp)
            cli._install_adaptation_hooks(fake_ft, "encoder_embed.,encoder.encoders.0.", 0.25, exp)
            groups = fake_ft.get_parameter_groups_with_lrs(model, lr=0.001, include_names=False)
            self.assertFalse(model.encoder_embed.weight.requires_grad)
            self.assertFalse(model.encoder["encoders"][0].weight.requires_grad)
            self.assertTrue(model.encoder["encoders"][1].weight.requires_grad)
            self.assertTrue(model.joiner.weight.requires_grad)
            self.assertAlmostEqual(groups[0]["lr"], 0.00025)
            self.assertAlmostEqual(groups[1]["lr"], 0.001)
            self.assertNotIn("named_params", groups[0])
            summary = json.loads((exp / "adaptation-summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["frozen_params"], 40)
            self.assertEqual(summary["trainable_params"], 60)

    def test_freeze_modules_zero_match_raises(self):
        model = _TinyAsr()
        fake_ft = types.SimpleNamespace(get_parameter_groups_with_lrs=lambda m, lr, include_names=False: [])
        with tempfile.TemporaryDirectory() as tmp:
            cli._install_adaptation_hooks(fake_ft, "nonexistent_prefix.", 1.0, Path(tmp))
            with self.assertRaises(ValueError):
                fake_ft.get_parameter_groups_with_lrs(model, lr=0.001)

    def test_compact_weights_and_prune_full_ckpts(self):
        model = _TinyAsr()
        model_avg = _TinyAsr().to(torch.float64)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exp = root / "exp"
            exp.mkdir()
            compact = root / "weights"

            def fake_save(**kwargs):
                p = kwargs["params"].exp_dir / f"epoch-{kwargs['params'].cur_epoch}.pt"
                torch.save({"model": kwargs["model"].state_dict()}, p)
                (kwargs["params"].exp_dir / "best-train-loss.pt").write_text("x", encoding="utf-8")
                (kwargs["params"].exp_dir / "best-valid-loss.pt").write_text("x", encoding="utf-8")

            fake_ft = types.SimpleNamespace(
                save_checkpoint=fake_save,
                save_checkpoint_with_global_batch_idx=lambda **kwargs: None,
                load_checkpoint_if_available=lambda **kwargs: None,
                scan_pessimistic_batches_for_oom=lambda **kwargs: None,
            )
            cli._install_checkpoint_hooks(fake_ft, compact, prune_full_ckpts=True, save_rng_state=False)
            for ep, step in ((1, 250), (2, 500)):
                params = _AttrDict(exp_dir=exp, cur_epoch=ep, batch_idx_train=step, average_period=200)
                fake_ft.save_checkpoint(params=params, model=model, model_avg=model_avg, rank=0)

            self.assertFalse((exp / "best-train-loss.pt").exists())
            self.assertFalse((exp / "epoch-1.pt").exists())
            self.assertTrue((exp / "epoch-2.pt").exists())
            self.assertTrue((compact / "epoch-1_model.pt").is_file())
            self.assertTrue((compact / "epoch-1_avg.pt").is_file())
            self.assertTrue((compact / "epoch-2_avg.pt").is_file())
            loaded_avg = torch.load(compact / "epoch-2_avg.pt", map_location="cpu", weights_only=False)
            self.assertTrue(loaded_avg["is_model_avg"])
            self.assertEqual(loaded_avg["model"]["joiner.weight"].dtype, torch.float32)

    def test_require_cuda_fails_when_unavailable(self):
        orig = torch.cuda.is_available
        torch.cuda.is_available = lambda: False
        try:
            old_argv = sys.argv
            sys.argv = ["vietnote_logged_cli.py", "--require-cuda", "dummy.py", "--bpe-model", "bpe.model"]
            with self.assertRaises(RuntimeError):
                cli.main()
        finally:
            torch.cuda.is_available = orig
            sys.argv = old_argv


if __name__ == "__main__":
    unittest.main()
