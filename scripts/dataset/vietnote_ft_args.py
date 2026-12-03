"""Dựng dòng lệnh fine-tune VietNote (logged CLI + recipe Icefall) từ cấu hình thí nghiệm. Dùng chung cho runner cục bộ
(run_vietnote_cs_ft.py, qua WSL) và runner Colab (scripts/colab/vietnote_colab_train.py), để hai nơi train cùng một lệnh.
Chỉ dùng thư viện chuẩn; mọi đường dẫn truyền vào dưới dạng chuỗi đã đúng hệ (WSL hoặc Linux của Colab).
"""
from typing import Dict, List, Optional


def finetune_cmd(cfg: Dict, *, python: str, logged_cli: str, finetune_py: str, exp_dir: str, manifest_dir: str,
                 weights_dir: str, bpe_model: str, pretrained_pt: str, max_steps: Optional[int] = None,
                 seed: Optional[int] = None) -> List[str]:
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
        python, logged_cli,
        "--require-cuda",
        "--min-utt-duration", str(dur_f.get("min_utt_duration", 1.0)),
        "--max-utt-duration", str(dur_f.get("max_utt_duration", 32.0)),
        "--warm-step", str(warm_step),
        "--log-interval", str(log_interval),
        "--encoder-lr-scale", str(encoder_lr_scale),
        "--compact-weights-dir", weights_dir,
        "--prune-full-ckpts",
        *(["--freeze-modules", freeze_modules] if freeze_modules else []),
        *(["--max-steps", str(max_steps)] if max_steps else []),
        finetune_py,
        "--world-size", "1",
        "--seed", str(tr.get("seed", 0) if seed is None else seed),
        "--exp-dir", exp_dir,
        "--manifest-dir", manifest_dir,
        "--bpe-model", bpe_model,
        "--num-epochs", str(num_epochs),
        "--start-epoch", "1",
        "--do-finetune", "1",
        "--finetune-ckpt", pretrained_pt,
        "--num-encoder-layers", "2,2,3,4,3,2",
        "--encoder-dim", "192,256,384,512,384,256",
        "--feedforward-dim", "512,768,1024,1536,1024,768",
        "--decoder-dim", "512", "--joiner-dim", "512",
        "--causal", "1", "--chunk-size", "16,32,64,-1",
        "--left-context-frames", "64,128,256,-1",
        "--use-fp16", use_fp16,
        "--use-mux", "0",
        "--bucketing-sampler", "1",
        "--num-buckets", str(tr.get("num_buckets", 8)),
        "--drop-last", "0",
        "--num-workers", str(tr.get("num_workers", 2)),
        "--max-duration", str(tr.get("max_duration", 48)),
        "--on-the-fly-feats", "1",
        "--enable-spec-aug", "1",
        "--enable-musan", "0",
        "--tensorboard", "0",
        "--save-every-n", str(save_every_n),
        "--keep-last-k", "1",
        "--base-lr", str(tr.get("base_lr", 0.0005)),
        "--lr-batches", str(tr.get("lr_batches", 100000)),
        "--lr-epochs", str(tr.get("lr_epochs", 100)),
    ]
