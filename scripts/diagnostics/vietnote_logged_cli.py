"""Run Icefall's CLI with exposure logging, duration filtering, freezing/LR hooks, compact checkpoints, and RNG resume."""

import argparse
import json
import random
import re
import sys
from pathlib import Path

UPSTREAM_MIN_DURATION = 1.0
UPSTREAM_MAX_DURATION = 20.0
_SP_SUFFIX_RE = re.compile(r"_sp\d+(?:\.\d+)?$")


def strip_speed_suffix(recording_id: str) -> str:
    return _SP_SUFFIX_RE.sub("", str(recording_id))


class LoggedBatches:
    def __init__(self, loader, log, params, max_steps=None):
        self.loader = loader
        self.sampler = loader.sampler
        self.log = log
        self.params = params
        self.max_steps = max_steps

    def __iter__(self):
        for idx, batch in enumerate(self.loader):
            if self.max_steps is not None and idx >= self.max_steps:
                break
            cuts = batch["supervisions"]["cut"]
            rows = [
                {
                    "id": cut.id,
                    "recording_id": cut.recording_id,
                    "base_recording_id": strip_speed_suffix(cut.recording_id),
                    "seconds": cut.duration,
                }
                for cut in cuts
            ]
            yield batch
            self.log.write(
                json.dumps(dict(epoch=self.params.cur_epoch, step=self.params.batch_idx_train, cuts=rows)) + "\n"
            )
            self.log.flush()


def _duration_summary(durations):
    if not durations:
        return {"count": 0, "hours": 0.0, "min": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0}
    ordered = sorted(durations)
    n = len(ordered)

    def pct(p):
        idx = min(n - 1, max(0, int(round((p / 100.0) * (n - 1)))))
        return round(ordered[idx], 4)

    return {
        "count": n,
        "hours": round(sum(ordered) / 3600.0, 6),
        "min": round(ordered[0], 4),
        "p50": pct(50),
        "p90": pct(90),
        "p99": pct(99),
        "max": round(ordered[-1], 4),
    }


def _install_duration_policy(finetune, min_dur, max_dur, exp_dir, bpe_model):
    import sentencepiece as spm
    from lhotse import CutSet

    sp = spm.SentencePieceProcessor()
    sp.load(str(bpe_model))
    orig_train_cuts = finetune.LibriSpeechAsrDataModule.train_cuts

    def wrapped_train_cuts(self):
        raw_cuts = list(orig_train_cuts(self))
        raw_durs = [float(c.duration) for c in raw_cuts]

        class _PolicyCutSet:
            def __init__(self, items):
                self._items = items

            def __str__(self):
                return f"CutSet(len={len(self._items)})"

            def __len__(self):
                return len(self._items)

            def __iter__(self):
                return iter(self._items)

            def filter(self, predicate):
                # Replace upstream hardcoded 1.0..20.0 filter with explicit policy and record stats.
                kept, kept_durs = [], []
                dropped_short = dropped_long = dropped_t_lt_s = 0
                for c in self._items:
                    d = float(c.duration)
                    if d < min_dur:
                        dropped_short += 1
                        continue
                    if d > max_dur:
                        dropped_long += 1
                        continue
                    frames_sub = ((int(d * 100) - 7) // 2 + 1) // 2
                    tokens = sp.encode(c.supervisions[0].text, out_type=str)
                    if frames_sub < len(tokens):
                        dropped_t_lt_s += 1
                        continue
                    kept.append(c)
                    kept_durs.append(d)
                stats = {
                    "policy": {
                        "min_utt_duration": min_dur,
                        "max_utt_duration": max_dur,
                        "is_upstream_control": (min_dur == UPSTREAM_MIN_DURATION and max_dur == UPSTREAM_MAX_DURATION),
                    },
                    "before": _duration_summary(raw_durs),
                    "after": _duration_summary(kept_durs),
                    "dropped": {
                        "below_min": dropped_short,
                        "above_max": dropped_long,
                        "frames_lt_tokens": dropped_t_lt_s,
                    },
                    "before_gt_20s": sum(1 for d in raw_durs if d > 20.0),
                    "after_gt_20s": sum(1 for d in kept_durs if d > 20.0),
                }
                Path(exp_dir).mkdir(parents=True, exist_ok=True)
                (Path(exp_dir) / "duration-filter.json").write_text(
                    json.dumps(stats, indent=2) + "\n", encoding="utf-8"
                )
                return CutSet.from_cuts(kept)

        return _PolicyCutSet(raw_cuts)

    finetune.LibriSpeechAsrDataModule.train_cuts = wrapped_train_cuts


def _install_adaptation_hooks(finetune, freeze_modules: str, encoder_lr_scale: float, exp_dir: Path):
    """Freeze selected module prefixes (ScaledAdam skips grad=None) and optionally scale encoder LR."""
    orig_get_groups = finetune.get_parameter_groups_with_lrs
    prefixes = [x.strip() for x in (freeze_modules or "").split(",") if x.strip()]

    def wrapped_get_groups(model, lr, include_names=False, **kwargs):
        frozen_n = 0
        total_n = 0
        matched_prefixes = set()
        for name, p in model.named_parameters():
            total_n += p.numel()
            if prefixes:
                hits = [pref for pref in prefixes if name.startswith(pref)]
                if hits:
                    p.requires_grad_(False)
                    frozen_n += p.numel()
                    matched_prefixes.update(hits)
        if prefixes and frozen_n == 0:
            raise ValueError(f"--freeze-modules {prefixes} matched 0 parameters")

        groups = orig_get_groups(model, lr=lr, include_names=True, **kwargs)
        scaled_groups = 0
        if encoder_lr_scale != 1.0:
            for g in groups:
                names = g.get("named_params") or []
                if names and all(n.startswith(("encoder.", "encoder_embed.")) for n, _ in names):
                    g["lr"] = g["lr"] * float(encoder_lr_scale)
                    scaled_groups += 1
        if not include_names:
            for g in groups:
                g.pop("named_params", None)

        Path(exp_dir).mkdir(parents=True, exist_ok=True)
        (Path(exp_dir) / "adaptation-summary.json").write_text(
            json.dumps(
                {
                    "freeze_prefixes": prefixes,
                    "matched_prefixes": sorted(matched_prefixes),
                    "frozen_params": frozen_n,
                    "trainable_params": total_n - frozen_n,
                    "total_params": total_n,
                    "trainable_ratio": round((total_n - frozen_n) / max(1, total_n), 4),
                    "encoder_lr_scale": float(encoder_lr_scale),
                    "encoder_lr_scaled_groups": scaled_groups,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        return groups

    finetune.get_parameter_groups_with_lrs = wrapped_get_groups


def _extract_fp32_state_dict(module) -> dict:
    import torch

    raw = module.module if hasattr(module, "module") else module
    out = {}
    for k, v in raw.state_dict().items():
        t = v.detach().cpu()
        if t.is_floating_point() and t.dtype != torch.float32:
            t = t.to(torch.float32)
        out[k] = t.clone()
    return out


def _install_checkpoint_hooks(finetune, compact_dir: Path | None, prune_full_ckpts: bool, save_rng_state: bool):
    import numpy as np
    import torch

    orig_save = finetune.save_checkpoint
    orig_save_batch = finetune.save_checkpoint_with_global_batch_idx
    orig_load = finetune.load_checkpoint_if_available
    orig_scan = finetune.scan_pessimistic_batches_for_oom

    def _rng_path(exp_dir, tag):
        return Path(exp_dir) / f"rng-{tag}.pt"

    def _post_save(params, model, model_avg, tag: str, keep_filename: str):
        exp_dir = Path(params.exp_dir)
        if prune_full_ckpts:  # best-*.pt là bản chép của checkpoint vừa lưu: xoá TRƯỚC khi ghi trọng số gọn (01/12,
            for extra in ("best-train-loss.pt", "best-valid-loss.pt"):  # D: từng đầy ở đây với 3 file 1,16 GB)
                p = exp_dir / extra
                if p.is_file():
                    p.unlink()
        if compact_dir is not None:
            compact_dir.mkdir(parents=True, exist_ok=True)
            m_payload = {
                "model": _extract_fp32_state_dict(model),
                "cur_epoch": int(getattr(params, "cur_epoch", 0)),
                "batch_idx_train": int(getattr(params, "batch_idx_train", 0)),
                "is_model_avg": False,
            }
            tmp_m = compact_dir / f"{tag}_model.tmp"
            dst_m = compact_dir / f"{tag}_model.pt"
            torch.save(m_payload, tmp_m)
            tmp_m.replace(dst_m)

            avg_period = int(getattr(params, "average_period", 200))
            if model_avg is not None and int(getattr(params, "batch_idx_train", 0)) >= avg_period:
                a_payload = {
                    "model": _extract_fp32_state_dict(model_avg),
                    "cur_epoch": int(getattr(params, "cur_epoch", 0)),
                    "batch_idx_train": int(getattr(params, "batch_idx_train", 0)),
                    "is_model_avg": True,
                }
                tmp_a = compact_dir / f"{tag}_avg.tmp"
                dst_a = compact_dir / f"{tag}_avg.pt"
                torch.save(a_payload, tmp_a)
                tmp_a.replace(dst_a)

        if prune_full_ckpts:
            for extra in ("best-train-loss.pt", "best-valid-loss.pt"):
                p = exp_dir / extra
                if p.is_file():
                    p.unlink()
            for pat in ("epoch-*.pt", "checkpoint-*.pt"):
                for p in exp_dir.glob(pat):
                    if p.name != keep_filename and p.is_file():
                        p.unlink()

        if save_rng_state:
            state = {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch_cpu": torch.get_rng_state(),
                "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            }
            torch.save(state, _rng_path(exp_dir, tag))

    def wrapped_save(*args, **kwargs):
        orig_save(*args, **kwargs)
        rank = kwargs["rank"] if "rank" in kwargs else (args[7] if len(args) > 7 else 0)
        if rank != 0:
            return
        params = kwargs["params"] if "params" in kwargs else args[0]
        model = kwargs["model"] if "model" in kwargs else args[1]
        model_avg = kwargs["model_avg"] if "model_avg" in kwargs else (args[2] if len(args) > 2 else None)
        tag = f"epoch-{params.cur_epoch}"
        _post_save(params, model, model_avg, tag=tag, keep_filename=f"{tag}.pt")

    def wrapped_save_batch(*args, **kwargs):
        orig_save_batch(*args, **kwargs)
        rank = kwargs["rank"] if "rank" in kwargs else (args[9] if len(args) > 9 else 0)
        if rank != 0:
            return
        params = kwargs["params"] if "params" in kwargs else args[4]
        global_batch_idx = kwargs["global_batch_idx"] if "global_batch_idx" in kwargs else args[1]
        model = kwargs["model"] if "model" in kwargs else args[2]
        model_avg = kwargs["model_avg"] if "model_avg" in kwargs else args[3]
        _post_save(
            params,
            model,
            model_avg,
            tag=f"step-{global_batch_idx}",
            keep_filename=f"checkpoint-{global_batch_idx}.pt",
        )

    finetune.save_checkpoint = wrapped_save
    finetune.save_checkpoint_with_global_batch_idx = wrapped_save_batch

    if save_rng_state:
        def load_with_rng(*args, **kwargs):
            result = orig_load(*args, **kwargs)
            params = kwargs.get("params") if "params" in kwargs else args[0]
            tag = f"checkpoint-{params.start_batch}" if params.start_batch > 0 else f"epoch-{params.start_epoch - 1}"
            path = _rng_path(params.exp_dir, tag)
            if path.is_file():
                state = torch.load(path, map_location="cpu", weights_only=False)
                random.setstate(state["python"])
                np.random.set_state(state["numpy"])
                torch.set_rng_state(state["torch_cpu"])
                if state.get("torch_cuda") and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(state["torch_cuda"])
            return result

        def safe_scan(*args, **kwargs):
            params = kwargs.get("params") if "params" in kwargs else args[4]
            if params.start_batch > 0:
                return
            return orig_scan(*args, **kwargs)

        finetune.load_checkpoint_if_available = load_with_rng
        finetune.scan_pessimistic_batches_for_oom = safe_scan


def _install_warm_step_override(finetune, warm_step: int | None = None, log_interval: int | None = None):
    orig_get_params = finetune.get_params

    def wrapped_get_params():
        params = orig_get_params()
        if warm_step is not None:
            params["warm_step"] = int(warm_step)
        if log_interval is not None:
            params["log_interval"] = int(log_interval)
        return params

    finetune.get_params = wrapped_get_params


def main():
    wrapper = argparse.ArgumentParser(add_help=False)
    wrapper.add_argument("--min-utt-duration", type=float, default=UPSTREAM_MIN_DURATION)
    wrapper.add_argument("--max-utt-duration", type=float, default=UPSTREAM_MAX_DURATION)
    wrapper.add_argument("--save-rng-state", action="store_true")
    wrapper.add_argument("--warm-step", type=int, default=None)
    wrapper.add_argument("--log-interval", type=int, default=None)
    wrapper.add_argument("--max-steps", type=int, default=None)
    wrapper.add_argument("--require-cuda", action="store_true")
    wrapper.add_argument("--freeze-modules", type=str, default="")
    wrapper.add_argument("--encoder-lr-scale", type=float, default=1.0)
    wrapper.add_argument("--compact-weights-dir", type=Path, default=None)
    wrapper.add_argument("--prune-full-ckpts", action="store_true")
    wargs, rest = wrapper.parse_known_args(sys.argv[1:])

    if wargs.require_cuda:
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required by --require-cuda but torch.cuda.is_available() is False")

    if not rest:
        raise ValueError("Expected Icefall recipe script path")
    recipe_script = Path(rest[0]).resolve()
    sys.argv = [str(recipe_script), *rest[1:]]
    sys.path.insert(0, str(recipe_script.parent))
    import finetune

    if Path(finetune.__file__).resolve() != recipe_script:
        raise ValueError("Unexpected Icefall training module")

    peek = argparse.ArgumentParser(add_help=False)
    peek.add_argument("--exp-dir", type=Path, default=Path("zipformer/exp"))
    peek.add_argument("--bpe-model", type=Path, required=True)
    pargs, _ = peek.parse_known_args(sys.argv[1:])

    _install_duration_policy(finetune, wargs.min_utt_duration, wargs.max_utt_duration, pargs.exp_dir, pargs.bpe_model)
    if wargs.warm_step is not None or wargs.log_interval is not None:
        _install_warm_step_override(finetune, wargs.warm_step, wargs.log_interval)
    _install_adaptation_hooks(finetune, wargs.freeze_modules, wargs.encoder_lr_scale, pargs.exp_dir)
    if wargs.compact_weights_dir is not None or wargs.prune_full_ckpts or wargs.save_rng_state:
        _install_checkpoint_hooks(finetune, wargs.compact_weights_dir, wargs.prune_full_ckpts, wargs.save_rng_state)

    epoch_loop = finetune.train_one_epoch

    def logged_epoch(**kwargs):
        params = kwargs["params"]
        from tempfile import NamedTemporaryFile

        with NamedTemporaryFile(
            mode="w",
            dir=params.exp_dir,
            prefix=f"exposure-epoch-{params.cur_epoch}-",
            suffix=".jsonl",
            delete=False,
            encoding="utf-8",
        ) as log:
            kwargs["train_dl"] = LoggedBatches(kwargs["train_dl"], log, params, max_steps=wargs.max_steps)
            res = epoch_loop(**kwargs)
        import torch

        if torch.cuda.is_available():
            mem = {
                "max_memory_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                "max_memory_reserved_bytes": int(torch.cuda.max_memory_reserved()),
                "total_memory_bytes": int(torch.cuda.get_device_properties(0).total_memory),
            }
            (Path(params.exp_dir) / "cuda-memory.json").write_text(json.dumps(mem, indent=2) + "\n", encoding="utf-8")
        return res

    finetune.train_one_epoch = logged_epoch
    finetune.main()


if __name__ == "__main__":
    main()
