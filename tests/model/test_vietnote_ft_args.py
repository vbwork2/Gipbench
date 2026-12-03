"""Golden: vietnote_ft_args.finetune_cmd dựng ĐÚNG dòng lệnh mà run_vietnote_cs_ft.cmd_train dựng inline trước 01/12
(chép nguyên văn dưới đây), cho các cấu hình thí nghiệm thật, có và không có --max-steps. Runner Colab dùng cùng hàm."""
import sys
import unittest
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts/dataset"))
from vietnote_ft_args import finetune_cmd  # noqa: E402


def old_cmd(cfg, max_steps, p):  # chép nguyên văn từ cmd_train cũ (bỏ tiền tố wsl / env)
    tr = cfg["train"]
    dur_f = tr.get("duration_filter", {})
    use_fp16 = "1" if tr.get("use_fp16", True) else "0"
    freeze_modules = str(tr.get("freeze_modules") or "")
    encoder_lr_scale = float(tr.get("encoder_lr_scale", 1.0))
    warm_step = int(tr.get("warm_step", 0))
    num_epochs = 1 if max_steps else int(tr.get("num_epochs", 3))
    save_every_n = 999999 if max_steps else int(tr.get("save_every_n", 450))
    log_interval = 1 if max_steps else 50
    return [
        p["python"], p["logged_cli"], "--require-cuda",
        "--min-utt-duration", str(dur_f.get("min_utt_duration", 1.0)),
        "--max-utt-duration", str(dur_f.get("max_utt_duration", 32.0)),
        "--warm-step", str(warm_step), "--log-interval", str(log_interval),
        "--encoder-lr-scale", str(encoder_lr_scale), "--compact-weights-dir", p["weights_dir"], "--prune-full-ckpts",
        *(["--freeze-modules", freeze_modules] if freeze_modules else []),
        *(["--max-steps", str(max_steps)] if max_steps else []),
        p["finetune_py"], "--world-size", "1", "--seed", str(tr.get("seed", 0)), "--exp-dir", p["exp_dir"],
        "--manifest-dir", p["manifest_dir"], "--bpe-model", p["bpe_model"], "--num-epochs", str(num_epochs),
        "--start-epoch", "1", "--do-finetune", "1", "--finetune-ckpt", p["pretrained_pt"],
        "--num-encoder-layers", "2,2,3,4,3,2", "--encoder-dim", "192,256,384,512,384,256",
        "--feedforward-dim", "512,768,1024,1536,1024,768", "--decoder-dim", "512", "--joiner-dim", "512",
        "--causal", "1", "--chunk-size", "16,32,64,-1", "--left-context-frames", "64,128,256,-1",
        "--use-fp16", use_fp16, "--use-mux", "0", "--bucketing-sampler", "1",
        "--num-buckets", str(tr.get("num_buckets", 8)), "--drop-last", "0", "--num-workers", str(tr.get("num_workers", 2)),
        "--max-duration", str(tr.get("max_duration", 48)), "--on-the-fly-feats", "1", "--enable-spec-aug", "1",
        "--enable-musan", "0", "--tensorboard", "0", "--save-every-n", str(save_every_n), "--keep-last-k", "1",
        "--base-lr", str(tr.get("base_lr", 0.0005)), "--lr-batches", str(tr.get("lr_batches", 100000)),
        "--lr-epochs", str(tr.get("lr_epochs", 100)),
    ]


P = {"python": "/py", "logged_cli": "/x/cli.py", "finetune_py": "/x/finetune.py", "exp_dir": "/w/exp",
     "manifest_dir": "/w/manifests", "weights_dir": "/w/weights", "bpe_model": "/m/bpe.model",
     "pretrained_pt": "/m/pretrained.pt"}
CONFIGS = ["vietnote_ve05w_fused.yaml", "vietnote_ve05w_fused_20h.yaml", "vietnote_ve03a_freeze_low_enc.yaml",
           "vietnote_ve02_real_cs.yaml"]


class TestFinetuneArgs(unittest.TestCase):
    def test_matches_old_inline_command(self):
        n = 0
        for name in CONFIGS:
            path = REPO / "configs/model/experiments" / name
            if not path.is_file():
                continue
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            for ms in (None, 20):
                self.assertEqual(finetune_cmd(cfg, max_steps=ms, **P), old_cmd(cfg, ms, P), f"{name} max_steps={ms}")
                n += 1
        self.assertGreaterEqual(n, 4)

    def test_seed_override(self):
        cfg = yaml.safe_load((REPO / "configs/model/experiments" / CONFIGS[0]).read_text(encoding="utf-8"))
        cmd = finetune_cmd(cfg, seed=2, **P)
        self.assertEqual(cmd[cmd.index("--seed") + 1], "2")


if __name__ == "__main__":
    unittest.main()
