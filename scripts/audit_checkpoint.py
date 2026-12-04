"""Phase 0: Repository & PyTorch Checkpoint Audit for VietNote-Zipformer-78M."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
import unicodedata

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
            "Do NOT attach PyTorch forward hooks to ONNX graphs. "
            "Please provide the source Icefall .pt checkpoint path."
        )
        print(msg, file=sys.stderr)
        sys.exit(2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=REPO_ROOT / "models/vietnote78")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=REPO_ROOT / "models/vietnote78/pytorch/pretrained.pt",
    )
    parser.add_argument(
        "--bpe-model",
        type=Path,
        default=REPO_ROOT / "models/vietnote78/bpe.model",
    )
    parser.add_argument("--icefall-dir", type=Path, default=DEFAULT_ICEFALL)
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "configs/model_audit.json",
    )
    args = parser.parse_args()

    check_pt_checkpoint_exists(args.model_dir, args.checkpoint)
    if not args.bpe_model.is_file():
        raise FileNotFoundError(f"BPE model not found: {args.bpe_model}")
    if not args.icefall_dir.is_dir():
        raise FileNotFoundError(f"Icefall directory not found: {args.icefall_dir}")

    zipformer_dir = args.icefall_dir / "egs/librispeech/ASR/zipformer"
    sys.path.insert(0, str(zipformer_dir))
    sys.path.insert(0, str(args.icefall_dir))

    import sentencepiece as spm
    import torch
    from train import get_model, get_params, get_parser

    sp = spm.SentencePieceProcessor(model_file=str(args.bpe_model))
    vocab_size = int(sp.get_piece_size())
    blank_id = int(sp.piece_to_id("<blk>"))
    assert blank_id == 0, f"Expected blank_id == 0, got {blank_id}"
    unk_id = int(sp.unk_id())

    model_card_path = args.model_dir / "model_card.json"
    card = json.loads(model_card_path.read_text(encoding="utf-8")) if model_card_path.is_file() else {}
    arch = card.get("architecture", {})

    num_encoder_layers = ",".join(map(str, arch.get("num_encoder_layers", [2, 2, 3, 4, 3, 2])))
    encoder_dim_list = arch.get("encoder_dim", [192, 256, 384, 512, 384, 256])
    feedforward_dim_list = arch.get("feedforward_dim", [512, 768, 1024, 1536, 1024, 768])
    decoder_dim = int(arch.get("decoder_dim", 512))
    joiner_dim = int(arch.get("joiner_dim", 512))
    context_size = int(card.get("context_size", 2))
    chunk_sizes = ",".join(map(str, arch.get("train_chunk_sizes", [16, 32, 64, -1])))
    left_context = ",".join(map(str, arch.get("train_left_context_frames", [64, 128, 256, -1])))

    ip_parser = get_parser()
    params = get_params()
    parsed = ip_parser.parse_args(
        [
            "--num-encoder-layers",
            num_encoder_layers,
            "--encoder-dim",
            ",".join(map(str, encoder_dim_list)),
            "--feedforward-dim",
            ",".join(map(str, feedforward_dim_list)),
            "--decoder-dim",
            str(decoder_dim),
            "--joiner-dim",
            str(joiner_dim),
            "--causal",
            "1",
            "--chunk-size",
            chunk_sizes,
            "--left-context-frames",
            left_context,
            "--context-size",
            str(context_size),
            "--use-transducer",
            "1",
            "--use-ctc",
            "0",
        ]
    )
    params.update(vars(parsed))
    params.update(vocab_size=vocab_size, blank_id=blank_id)

    model = get_model(params)
    ckpt = torch.load(str(args.checkpoint), map_location="cpu", weights_only=False)
    state_dict = ckpt["model"] if "model" in ckpt else ckpt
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

    ffn_sample = model.get_submodule(last_stack_ffn_modules[0])
    ffn_in_shape = tuple(ffn_sample.in_proj.weight.shape)

    token_taxonomy = [
        classify_piece(sp.id_to_piece(i), i, blank_id) for i in range(vocab_size)
    ]
    taxonomy_counts = dict(Counter(token_taxonomy))

    audit = {
        "model_name": card.get("model", "Kaisye/VietNote-Zipformer-78M-Streaming"),
        "revision": card.get("revision"),
        "icefall_commit": card.get("icefall_commit", "9c966762e058bd7ba79d9da71e42fc06b64b703e"),
        "checkpoint_path": str(args.checkpoint.relative_to(REPO_ROOT).as_posix())
        if args.checkpoint.resolve().is_relative_to(REPO_ROOT.resolve())
        else str(args.checkpoint),
        "bpe_model_path": str(args.bpe_model.relative_to(REPO_ROOT).as_posix())
        if args.bpe_model.resolve().is_relative_to(REPO_ROOT.resolve())
        else str(args.bpe_model),
        "icefall_dir": str(args.icefall_dir.relative_to(REPO_ROOT).as_posix())
        if args.icefall_dir.resolve().is_relative_to(REPO_ROOT.resolve())
        else str(args.icefall_dir),
        "strict_load": True,
        "num_parameters": int(sum(p.numel() for p in model.parameters())),
        "state_dict_key_count": len(state_dict),
        "vocab_size": vocab_size,
        "blank_id": blank_id,
        "unk_id": unk_id,
        "context_size": context_size,
        "encoder_dim": int(max(encoder_dim_list)),
        "encoder_dims_per_stack": [int(x) for x in encoder_dim_list],
        "num_encoder_layers": [int(x) for x in arch.get("num_encoder_layers", [2, 2, 3, 4, 3, 2])],
        "feedforward_dims_per_stack": [int(x) for x in feedforward_dim_list],
        "decoder_dim": decoder_dim,
        "joiner_dim": joiner_dim,
        "sample_rate": int(card.get("sample_rate", 16000)),
        "feature_dim": int(card.get("feature_dim", 80)),
        "modules": {
            "last_encoder_stack": last_stack_prefix,
            "last_encoder_ffns": last_stack_ffn_modules,
            "last_encoder_ffn_hook_points": last_stack_ffn_hook_points,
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

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output}")
    print(
        f"Verified strict load: params={audit['num_parameters']:,}, "
        f"vocab_size={vocab_size}, blank_id={blank_id}, "
        f"taxonomy={taxonomy_counts}"
    )


if __name__ == "__main__":
    main()
