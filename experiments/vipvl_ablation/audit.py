"""Pre-implementation & environment audit for ViP-VL zero-overhead ablation."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from models.backbone_loader import load_audit_config, load_backbone_model
from probing.data_utils import load_experiment_config, load_split


def inspect_backbone(model_tag: str, chunk_size: int = 16, left_context_frames: int = 128) -> Dict[str, Any]:
    audit_cfg = load_audit_config(model_tag=model_tag)
    causal = bool(audit_cfg.get("causal", False))
    eff_chunk = chunk_size if causal else -1
    eff_left = left_context_frames if causal else -1
    model, _, _ = load_backbone_model(
        model_tag=model_tag,
        track="track_a",
        device="cpu",
        chunk_size=eff_chunk,
        left_context_frames=eff_left,
    )
    enc = model.encoder
    stacks = []
    for i, mod in enumerate(enc.encoders):
        stacks.append(
            {
                "stack_idx": i,
                "module_type": type(mod).__name__,
                "downsampling_factor": int(enc.downsampling_factor[i]),
                "encoder_dim": int(enc.encoder_dim[i]),
                "num_layers": int(enc.num_encoder_layers[i]),
                "cnn_kernel": int(enc.cnn_module_kernel[i]),
            }
        )
    final_stack_layers = int(enc.num_encoder_layers[-1])
    mlws_option = "A" if final_stack_layers >= 3 else "B"

    streaming_info: Dict[str, Any] = {"supported": causal}
    if causal:
        st_enc = enc.get_init_states(batch_size=1, device=torch.device("cpu"))
        st_emb = model.encoder_embed.get_init_states(batch_size=1, device=torch.device("cpu"))
        streaming_info["num_encoder_state_tensors"] = len(st_enc)
        streaming_info["embed_state_shape"] = list(st_emb.shape)

    total_params = sum(p.numel() for p in model.parameters())
    return {
        "model_tag": model_tag,
        "causal": causal,
        "total_params": int(total_params),
        "encoder_out_dim": int(audit_cfg["encoder_dim"]),
        "decoder_dim": int(audit_cfg["decoder_dim"]),
        "joiner_dim": int(audit_cfg["joiner_dim"]),
        "vocab_size": int(audit_cfg["vocab_size"]),
        "output_downsampling_factor": int(enc.output_downsampling_factor),
        "effective_subsampling_factor": 2 * int(enc.output_downsampling_factor),
        "frame_shift_ms": 10 * 2 * int(enc.output_downsampling_factor),
        "stacks": stacks,
        "final_stack_blocks": final_stack_layers,
        "recommended_mlws_option": mlws_option,
        "streaming": streaming_info,
    }


def inspect_splits(cfg: Dict[str, Any]) -> Dict[str, Any]:
    splits_dir = REPO_ROOT / cfg["splits"]["output_dir"]
    summary_path = splits_dir / "split_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
    spk_sets = {}
    counts = {}
    for name in ("train", "probing", "test"):
        p = splits_dir / f"{name}.jsonl"
        rows = load_split(p) if p.is_file() else []
        counts[name] = len(rows)
        spk_sets[name] = {r["speaker"] for r in rows} | {r["speaker_cluster"] for r in rows}
    overlaps = {
        "train_probing": len(spk_sets["train"] & spk_sets["probing"]),
        "train_test": len(spk_sets["train"] & spk_sets["test"]),
        "probing_test": len(spk_sets["probing"] & spk_sets["test"]),
    }
    return {"splits_dir": str(splits_dir.relative_to(REPO_ROOT)), "counts": counts, "overlaps": overlaps, "summary": summary}


def inspect_vipvl_cache() -> Dict[str, Any]:
    try:
        from huggingface_hub import hf_hub_download

        cfg_p = hf_hub_download("khanhld/vip-vl-base-vie", "config.yaml", local_files_only=True)
        cmvn_p = hf_hub_download("khanhld/vip-vl-base-vie", "global_cmvn", local_files_only=True)
        ckpt_p = hf_hub_download("khanhld/vip-vl-base-vie", "pytorch_model.pt", local_files_only=True)
        return {"cached": True, "config": cfg_p, "global_cmvn": cmvn_p, "pytorch_model": ckpt_p}
    except Exception as exc:
        return {"cached": False, "detail": str(exc)}


def run_audit(config_path: Path = REPO_ROOT / "configs/deepjoiner_experiment.yaml") -> Dict[str, Any]:
    cfg = load_experiment_config(config_path)
    backbones = {tag: inspect_backbone(tag) for tag in ("vietnote78", "gipformer15")}
    splits = inspect_splits(cfg)
    vipvl = inspect_vipvl_cache()
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "backbones": backbones,
        "splits": splits,
        "vipvl_local_cache": vipvl,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    payload = run_audit(args.config)
    txt = json.dumps(payload, indent=2, ensure_ascii=False)
    print(txt)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(txt + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
