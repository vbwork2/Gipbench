"""Phase 0: Multi-Backbone Repository & PyTorch Checkpoint Audit (VietNote-78M & Gipformer 1.5)."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata
from typing import Any, Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ICEFALL = (
    REPO_ROOT
    / "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
)

VI_DIACRITIC_CHARS = set(
    "àáảãạăằắẳẵặâầấẩẫậ"
    "èéẻẽẹêềếểễệ"
    "ìíỉĩị"
    "òóỏõọôồốổỗộơờớởỡợ"
    "ùúủũụưừứửữự"
    "ỳýỷỹỵ"
    "đ"
    "ÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬ"
    "ÈÉẺẼẸÊỀẾỂỄỆ"
    "ÌÍỈĨỊ"
    "ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢ"
    "ÙÚỦŨỤƯỪỨỬỮỰ"
    "ỲÝỶỸỴ"
    "Đ"
)
ASCII_WORD_RE = re.compile(r"^[A-Za-z'-]+$")


def classify_piece(piece: str, token_id: int, blank_id: int) -> str:
    """Classify a SentencePiece token into {BLANK, VI_DIACRITIC, ASCII_LATIN_SHARED, PUNCT_OTHER}."""
    if token_id == blank_id:
        return "BLANK"
    if piece.startswith("<") and piece.endswith(">"):
        return "PUNCT_OTHER"
    clean = unicodedata.normalize("NFC", piece.replace("\u2581", "").strip())
    if not clean:
        return "PUNCT_OTHER"
    if any(ch in VI_DIACRITIC_CHARS for ch in clean):
        return "VI_DIACRITIC"
    if any("a" <= ch.lower() <= "z" for ch in clean) and ASCII_WORD_RE.match(clean):
        return "ASCII_LATIN_SHARED"
    return "PUNCT_OTHER"


def check_pt_checkpoint_exists(model_dir: Path, checkpoint_path: Path) -> None:
    """Halt immediately if only ONNX/sherpa-onnx artifacts exist and no .pt checkpoint is present."""
    if checkpoint_path.is_file():
        return
    pt_files = list(model_dir.rglob("*.pt")) if model_dir.exists() else []
    onnx_files = list(model_dir.rglob("*.onnx")) if model_dir.exists() else []
    if not pt_files:
        msg = (
            f"STOP CONDITION TRIGGERED: No PyTorch .pt checkpoint found at {checkpoint_path} "
            f"or under {model_dir} (found {len(onnx_files)} .onnx files). "
            "Do NOT attach PyTorch forward hooks to ONNX graphs."
        )
        print(msg, file=sys.stderr)
        sys.exit(2)


def infer_vocabulary_case(sp, vocab_size: int, model_dir: Path) -> str:
    cfg_json = model_dir / "config.json"
    if cfg_json.is_file():
        data = json.loads(cfg_json.read_text(encoding="utf-8"))
        if data.get("vocabulary_case") in ("upper", "lower"):
            return str(data["vocabulary_case"])
    upper_cnt = 0
    lower_cnt = 0
    for i in range(vocab_size):
        piece = sp.id_to_piece(i)
        if piece.startswith("<") and piece.endswith(">"):
            continue
        for ch in piece:
            if ch.isalpha():
                if ch.isupper():
                    upper_cnt += 1
                elif ch.islower():
                    lower_cnt += 1
    return "upper" if upper_cnt > lower_cnt else "lower"


def infer_stack_specs(state_dict: Dict[str, Any]) -> Tuple[List[int], List[int], List[int]]:
    """Infer num_encoder_layers, encoder_dim, and feedforward_dim per stack directly from checkpoint."""
    stack_ids = sorted(
        {int(k.split(".")[2]) for k in state_dict if k.startswith("encoder.encoders.") and len(k.split(".")) > 3}
    )
    num_layers: List[int] = []
    enc_dims: List[int] = []
    ffn_dims: List[int] = []
    for s in stack_ids:
        # Stack 0 in Zipformer2 uses encoder.encoders.0.layers.{l}; stacks 1..N use .encoder.layers.{l}
        sub_prefix = f"encoder.encoders.{s}.layers."
        if not any(k.startswith(sub_prefix) for k in state_dict):
            sub_prefix = f"encoder.encoders.{s}.encoder.layers."
        layer_ids = sorted(
            {int(k[len(sub_prefix) :].split(".", 1)[0]) for k in state_dict if k.startswith(sub_prefix)}
        )
        num_layers.append(len(layer_ids))
        ffn2_key = f"{sub_prefix}0.feed_forward2.in_proj.weight"
        w = state_dict[ffn2_key]
        ffn_dims.append(int(w.shape[0]))
        enc_dims.append(int(w.shape[1]))
    return num_layers, enc_dims, ffn_dims


def audit_single_model(
    model_tag: str,
    model_dir: Path,
    checkpoint_path: Path,
    bpe_model_path: Path,
    icefall_dir: Path,
    output_path: Path,
) -> Dict[str, Any]:
    check_pt_checkpoint_exists(model_dir, checkpoint_path)
    if not bpe_model_path.is_file():
        raise FileNotFoundError(f"STOP CONDITION: BPE model not found: {bpe_model_path}")
    if not icefall_dir.is_dir():
        raise FileNotFoundError(f"Icefall directory not found: {icefall_dir}")

    zipformer_dir = str(icefall_dir / "egs/librispeech/ASR/zipformer")
    if zipformer_dir not in sys.path:
        sys.path.insert(0, zipformer_dir)
    if str(icefall_dir) not in sys.path:
        sys.path.insert(0, str(icefall_dir))

    import sentencepiece as spm
    import torch
    from train import get_model, get_params, get_parser

    ckpt = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    if not any(k.startswith("joiner.") for k in state_dict):
        print(
            f"STOP CONDITION TRIGGERED: {model_tag} ({checkpoint_path}) has no joiner.* keys (CTC-only).",
            file=sys.stderr,
        )
        sys.exit(2)

    sp = spm.SentencePieceProcessor(model_file=str(bpe_model_path))
    vocab_size = int(sp.get_piece_size())
    blank_id = int(sp.piece_to_id("<blk>"))
    assert blank_id == 0, f"Expected blank_id == 0, got {blank_id}"
    unk_id = int(sp.unk_id())

    num_layers_list, encoder_dim_list, feedforward_dim_list = infer_stack_specs(state_dict)
    decoder_dim = int(state_dict["decoder.embedding.weight"].shape[1])
    joiner_dim = int(state_dict["joiner.encoder_proj.weight"].shape[0])
    encoder_dim = int(state_dict["joiner.encoder_proj.weight"].shape[1])
    context_size = int(state_dict["decoder.conv.weight"].shape[2]) if "decoder.conv.weight" in state_dict else 1
    causal = any("causal_conv" in k for k in state_dict)
    use_ctc = any(k.startswith("ctc_output.") for k in state_dict)
    vocab_case = infer_vocabulary_case(sp, vocab_size, model_dir)

    model_card_path = model_dir / "model_card.json"
    card = json.loads(model_card_path.read_text(encoding="utf-8")) if model_card_path.is_file() else {}
    cfg_json_path = model_dir / "config.json"
    cfg_json = json.loads(cfg_json_path.read_text(encoding="utf-8")) if cfg_json_path.is_file() else {}

    ip_parser = get_parser()
    params = get_params()
    cli_args = [
        "--num-encoder-layers",
        ",".join(map(str, num_layers_list)),
        "--encoder-dim",
        ",".join(map(str, encoder_dim_list)),
        "--feedforward-dim",
        ",".join(map(str, feedforward_dim_list)),
        "--decoder-dim",
        str(decoder_dim),
        "--joiner-dim",
        str(joiner_dim),
        "--causal",
        "1" if causal else "0",
        "--context-size",
        str(context_size),
        "--use-transducer",
        "1",
        "--use-ctc",
        "1" if use_ctc else "0",
    ]
    if causal:
        arch = card.get("architecture", {})
        chunk_sizes = ",".join(map(str, arch.get("train_chunk_sizes", [16, 32, 64, -1])))
        left_context = ",".join(map(str, arch.get("train_left_context_frames", [64, 128, 256, -1])))
        cli_args += ["--chunk-size", chunk_sizes, "--left-context-frames", left_context]

    parsed = ip_parser.parse_args(cli_args)
    params.update(vars(parsed))
    params.update(vocab_size=vocab_size, blank_id=blank_id)

    model = get_model(params)
    model.load_state_dict(state_dict, strict=True)

    last_stack_idx = len(model.encoder.encoders) - 1
    last_stack_prefix = f"encoder.encoders.{last_stack_idx}"
    last_stack_ffn_modules = [
        name
        for name, _mod in model.named_modules()
        if name.startswith(last_stack_prefix + ".")
        and name.rsplit(".", 1)[-1] in {"feed_forward1", "feed_forward2", "feed_forward3"}
    ]
    last_stack_ffn_hook_points = [f"{name}.hidden_balancer" for name in last_stack_ffn_modules]
    ffn_hidden_dims = {
        f"{name}.hidden_balancer": int(model.get_submodule(f"{name}.in_proj").weight.shape[0])
        for name in last_stack_ffn_modules
    }
    ffn_sample = model.get_submodule(last_stack_ffn_modules[0])
    ffn_in_shape = tuple(ffn_sample.in_proj.weight.shape)

    token_taxonomy = [classify_piece(sp.id_to_piece(i), i, blank_id) for i in range(vocab_size)]
    taxonomy_counts = dict(Counter(token_taxonomy))

    def _rel(p: Path) -> str:
        return (
            str(p.resolve().relative_to(REPO_ROOT.resolve()).as_posix())
            if p.resolve().is_relative_to(REPO_ROOT.resolve())
            else str(p)
        )

    model_name = card.get("model") or cfg_json.get("architectures", [model_tag])[0]
    audit = {
        "model_tag": model_tag,
        "model_name": model_name,
        "revision": card.get("revision"),
        "icefall_commit": card.get("icefall_commit", "9c966762e058bd7ba79d9da71e42fc06b64b703e"),
        "checkpoint_path": _rel(checkpoint_path),
        "bpe_model_path": _rel(bpe_model_path),
        "icefall_dir": _rel(icefall_dir),
        "strict_load": True,
        "causal": causal,
        "use_ctc": use_ctc,
        "vocabulary_case": vocab_case,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "state_dict_key_count": len(state_dict),
        "vocab_size": vocab_size,
        "blank_id": blank_id,
        "unk_id": unk_id,
        "context_size": context_size,
        "encoder_dim": encoder_dim,
        "encoder_dims_per_stack": [int(x) for x in encoder_dim_list],
        "num_encoder_layers": [int(x) for x in num_layers_list],
        "feedforward_dims_per_stack": [int(x) for x in feedforward_dim_list],
        "decoder_dim": decoder_dim,
        "joiner_dim": joiner_dim,
        "sample_rate": int(card.get("sample_rate", cfg_json.get("sample_rate", 16000))),
        "feature_dim": int(card.get("feature_dim", 80)),
        "modules": {
            "last_encoder_stack": last_stack_prefix,
            "last_encoder_ffns": last_stack_ffn_modules,
            "last_encoder_ffn_hook_points": last_stack_ffn_hook_points,
            "last_encoder_ffn_hidden_dims": ffn_hidden_dims,
            "last_encoder_ffn_hidden_dim": int(ffn_in_shape[0]),
            "last_encoder_ffn_embed_dim": int(ffn_in_shape[1]),
            "joiner_encoder_proj": "joiner.encoder_proj",
            "joiner_decoder_proj": "joiner.decoder_proj",
            "joiner_output_linear": "joiner.output_linear",
            "simple_am_proj": "simple_am_proj",
            "simple_lm_proj": "simple_lm_proj",
        },
        "verified_shapes": {
            "joiner.encoder_proj.weight": list(model.joiner.encoder_proj.weight.shape),
            "joiner.decoder_proj.weight": list(model.joiner.decoder_proj.weight.shape),
            "joiner.output_linear.weight": list(model.joiner.output_linear.weight.shape),
            "simple_am_proj.weight": list(model.simple_am_proj.weight.shape),
            "simple_lm_proj.weight": list(model.simple_lm_proj.weight.shape),
            "decoder.embedding.weight": list(model.decoder.embedding.weight.shape),
            "decoder.conv.weight": list(model.decoder.conv.weight.shape),
        },
        "token_taxonomy_counts": taxonomy_counts,
        "token_taxonomy": token_taxonomy,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(audit, indent=2, ensure_ascii=False) + "\n"
    output_path.write_text(text, encoding="utf-8")
    if model_tag == "vietnote78":
        (REPO_ROOT / "configs/model_audit.json").write_text(text, encoding="utf-8")
    print(
        f"[{model_tag}] Audited -> {output_path}: params={audit['num_parameters']:,}, "
        f"vocab={vocab_size}, case={vocab_case}, causal={causal}, ctc={use_ctc}, taxonomy={taxonomy_counts}"
    )
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs/deepjoiner_experiment.yaml")
    parser.add_argument("--model-tag", choices=["vietnote78", "gipformer15"], default="vietnote78")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--bpe-model", type=Path, default=None)
    parser.add_argument("--icefall-dir", type=Path, default=DEFAULT_ICEFALL)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    models_cfg = cfg.get("models", {})
    tags = ["vietnote78", "gipformer15"] if args.all else [args.model_tag]

    for tag in tags:
        m_entry = models_cfg.get(tag, {})
        model_dir = args.model_dir or (REPO_ROOT / m_entry["model_dir"])
        checkpoint = args.checkpoint or (REPO_ROOT / m_entry["checkpoint_path"])
        bpe_model = args.bpe_model or (REPO_ROOT / m_entry["bpe_model_path"])
        icefall_dir = args.icefall_dir if args.icefall_dir != DEFAULT_ICEFALL else (REPO_ROOT / m_entry.get("icefall_dir", DEFAULT_ICEFALL))
        output = args.output or (REPO_ROOT / m_entry["audit_path"])
        audit_single_model(tag, model_dir, checkpoint, bpe_model, icefall_dir, output)


if __name__ == "__main__":
    main()
