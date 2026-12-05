"""Backbone-agnostic model loader, audio reader, text normalizer, and greedy decoders."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import unicodedata

import numpy as np
import sentencepiece as spm
import soundfile as sf
import torch

from models.deep_joiner import DeepJoinerMLP, TrackAJoiner

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AUDIT_PATH = REPO_ROOT / "configs/model_audit_vietnote78.json"
DEFAULT_ICEFALL_DIR = (
    REPO_ROOT
    / "models/vietnote78/upstream/icefall/icefall-9c966762e058bd7ba79d9da71e42fc06b64b703e"
)

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_TAG_RE = re.compile(r"</?en>")


def resolve_repo_path(path_like: str | Path) -> Path:
    p = Path(path_like)
    if p.is_absolute():
        return p
    return REPO_ROOT / p


def audit_path_for_tag(model_tag: str) -> Path:
    return REPO_ROOT / f"configs/model_audit_{model_tag}.json"


def load_audit_config(audit_path: Optional[str | Path] = None, model_tag: str = "vietnote78") -> Dict[str, Any]:
    path = resolve_repo_path(audit_path) if audit_path is not None else audit_path_for_tag(model_tag)
    if not path.is_file() and model_tag == "vietnote78":
        path = REPO_ROOT / "configs/model_audit.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _ensure_icefall_imports(icefall_dir: Path) -> None:
    zip_dir = str(icefall_dir / "egs/librispeech/ASR/zipformer")
    root_dir = str(icefall_dir)
    if zip_dir not in sys.path:
        sys.path.insert(0, zip_dir)
    if root_dir not in sys.path:
        sys.path.insert(0, root_dir)
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def build_base_asr_model(
    audit_cfg: Dict[str, Any],
    chunk_size: int = -1,
    left_context_frames: int = -1,
):
    """Instantiate Icefall AsrModel matching audited architecture (causal or non-causal, transducer + optional CTC)."""
    icefall_dir = resolve_repo_path(audit_cfg.get("icefall_dir", DEFAULT_ICEFALL_DIR))
    _ensure_icefall_imports(icefall_dir)
    from train import get_model, get_params, get_parser

    causal = bool(audit_cfg.get("causal", True))
    use_ctc = bool(audit_cfg.get("use_ctc", False))

    parser = get_parser()
    params = get_params()
    cli_args = [
        "--num-encoder-layers",
        ",".join(map(str, audit_cfg["num_encoder_layers"])),
        "--encoder-dim",
        ",".join(map(str, audit_cfg["encoder_dims_per_stack"])),
        "--feedforward-dim",
        ",".join(map(str, audit_cfg["feedforward_dims_per_stack"])),
        "--decoder-dim",
        str(audit_cfg["decoder_dim"]),
        "--joiner-dim",
        str(audit_cfg["joiner_dim"]),
        "--causal",
        "1" if causal else "0",
        "--context-size",
        str(audit_cfg["context_size"]),
        "--use-transducer",
        "1",
        "--use-ctc",
        "1" if use_ctc else "0",
    ]
    if causal:
        cli_args += [
            "--chunk-size",
            str(int(chunk_size)),
            "--left-context-frames",
            str(int(left_context_frames)),
        ]
    args = parser.parse_args(cli_args)
    params.update(vars(args))
    params.update(vocab_size=int(audit_cfg["vocab_size"]), blank_id=int(audit_cfg["blank_id"]))
    return get_model(params)


def load_backbone_model(
    model_tag: str = "vietnote78",
    track: str = "track_a",
    checkpoint: Optional[str | Path] = None,
    audit_path: Optional[str | Path] = None,
    device: str | torch.device = "cuda",
    mlp_dim: Optional[int] = None,
    num_layers: Optional[int] = None,
    dropout: Optional[float] = None,
    modality_dropout: float = 0.0,
    warm_start_from_track_a: bool = False,
    native_joiner: bool = False,
    chunk_size: int = -1,
    left_context_frames: int = -1,
):
    """Load Track A or Track B AsrModel dynamically for any audited Zipformer2/Gipformer backbone."""
    audit_cfg = load_audit_config(audit_path=audit_path, model_tag=model_tag)
    ckpt_path = resolve_repo_path(checkpoint or audit_cfg["checkpoint_path"])
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
    meta = raw.get("meta", {}) if isinstance(raw, dict) else {}

    eff_mlp_dim = int(mlp_dim if mlp_dim is not None else meta.get("mlp_dim", 2048))
    eff_num_layers = int(num_layers if num_layers is not None else meta.get("num_layers", 2))
    eff_dropout = float(dropout if dropout is not None else meta.get("dropout", 0.15))

    model = build_base_asr_model(
        audit_cfg, chunk_size=chunk_size, left_context_frames=left_context_frames
    )

    enc_dim = int(audit_cfg["encoder_dim"])
    dec_dim = int(audit_cfg["decoder_dim"])
    join_dim = int(audit_cfg["joiner_dim"])
    vocab_size = int(audit_cfg["vocab_size"])

    if track == "track_a":
        if not native_joiner:
            model.joiner = TrackAJoiner(enc_dim, dec_dim, join_dim, vocab_size)
    elif track == "track_b":
        model.joiner = DeepJoinerMLP(
            encoder_dim=enc_dim,
            decoder_dim=dec_dim,
            joiner_dim=join_dim,
            vocab_size=vocab_size,
            mlp_dim=eff_mlp_dim,
            num_layers=eff_num_layers,
            dropout=eff_dropout,
            modality_dropout=modality_dropout,
        )
    else:
        raise ValueError(f"Unsupported track: {track}")

    if track == "track_b" and not warm_start_from_track_a:
        is_track_a_ckpt = not any(k.startswith("joiner.mlp_blocks.") for k in state_dict)
        if is_track_a_ckpt:
            warm_start_from_track_a = True

    if track == "track_a":
        model.load_state_dict(state_dict, strict=True)
    elif warm_start_from_track_a:
        incompat = model.load_state_dict(state_dict, strict=False)
        assert not incompat.unexpected_keys, f"Unexpected keys: {incompat.unexpected_keys}"
        allowed_prefixes = (
            "joiner.fusion_in.",
            "joiner.mlp_blocks.",
            "joiner.out_proj.",
            "joiner.res_scale",
        )
        bad_missing = [k for k in incompat.missing_keys if not k.startswith(allowed_prefixes)]
        assert not bad_missing, f"Missing non-DeepJoinerMLP keys during warm start: {bad_missing}"
    else:
        model.load_state_dict(state_dict, strict=True)

    sp = spm.SentencePieceProcessor(model_file=str(resolve_repo_path(audit_cfg["bpe_model_path"])))
    dev = torch.device(device if (str(device) != "cuda" or torch.cuda.is_available()) else "cpu")
    model.to(dev)
    return model, sp, audit_cfg


def load_audio_16k(path: str | Path, target_sr: int = 16000) -> np.ndarray:
    """Read an audio file as 1-D float32 mono waveform at 16 kHz."""
    wav, sr = sf.read(str(path), dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if int(sr) != target_sr:
        import soxr

        wav = soxr.resample(wav, int(sr), target_sr).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def normalize_transcript(text: str) -> str:
    """Normalize text for WER/training while stripping <en> tags."""
    s = _TAG_RE.sub("", text or "")
    s = unicodedata.normalize("NFC", s).lower()
    s = s.replace("-", " ").replace("_", " ")
    s = _PUNCT_RE.sub(" ", s)
    return " ".join(s.split())


def encode_text_for_model(sp: spm.SentencePieceProcessor, text: str, audit_cfg: Dict[str, Any]) -> List[int]:
    """Encode normalized text respecting model BPE casing (upper for gipformer15, lower for vietnote78)."""
    norm = normalize_transcript(text)
    if audit_cfg.get("vocabulary_case") == "upper":
        norm = norm.upper()
    return sp.encode(norm)


def get_fbank_extractor(device: str | torch.device):
    src_dir = str(REPO_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    from gipbench.infer.zipformer_lite.fbank import Fbank

    return Fbank(device=device)


@dataclass
class DecodeTraceStep:
    t: int
    u: int
    emitted_id: int
    ctx: Tuple[int, ...]
    blank_logit: float
    top_token_id: int
    top_logit: float
    second_logit: float


@dataclass
class DecodeOutput:
    token_ids: List[int]
    token_frames: List[int]
    text: str
    step_logits: Optional[torch.Tensor] = None
    trace: List[DecodeTraceStep] = field(default_factory=list)
    encode_ms: float = 0.0
    decode_ms: float = 0.0
    chunk_latencies_ms: List[float] = field(default_factory=list)


@torch.inference_mode()
def greedy_decode_utterance(
    model,
    fbank,
    waveform: np.ndarray,
    sp: spm.SentencePieceProcessor,
    device: str | torch.device,
    blank_id: int = 0,
    context_size: int = 2,
    return_logits: bool = False,
    return_trace: bool = False,
    pre_encoder_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    clean_encoder_out: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    hook_manager: Any = None,
    chunk_frames: int = 16,
    measure_latency: bool = True,
) -> DecodeOutput:
    """Greedy RNN-T decoding matching Icefall Decoder(need_pad=True) context [-1, blank_id]."""
    dev = torch.device(device)
    t_enc_start = time.perf_counter()
    if pre_encoder_out is None:
        wav_t = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
        x, x_lens = fbank([wav_t])
        enc, enc_lens = model.forward_encoder(x.to(dev), x_lens.to(dev))
    else:
        enc, enc_lens = pre_encoder_out
    if measure_latency and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    encode_ms = (time.perf_counter() - t_enc_start) * 1000.0

    t_len = int(enc_lens[0].item())
    ctx = [-1] * (context_size - 1) + [blank_id]
    dec_in = torch.tensor([ctx], dtype=torch.int64, device=dev)
    dec_out = model.decoder(dec_in, need_pad=False)

    token_ids: List[int] = []
    token_frames: List[int] = []
    logits_list: List[torch.Tensor] = []
    trace: List[DecodeTraceStep] = []
    chunk_latencies_ms: List[float] = []

    u = 0
    t_dec_start = time.perf_counter()
    chunk_t0 = t_dec_start
    for t in range(t_len):
        if hook_manager is not None and clean_encoder_out is not None:
            clean_enc_t = clean_encoder_out[0][:, t : t + 1, :]
            hook_manager.prepare_clean_blank_logit(model, clean_enc_t, dec_out, blank_id=blank_id)
        elif hook_manager is not None and hook_manager.needs_clean_blank_ref():
            hook_manager.prepare_clean_blank_logit(
                model, enc[:, t : t + 1, :], dec_out, blank_id=blank_id
            )

        logits = model.joiner(enc[:, t : t + 1, :], dec_out, project_input=True).squeeze(0).squeeze(0)
        if return_logits:
            logits_list.append(logits.detach().cpu())

        y = int(logits.argmax(dim=-1).item())
        if return_trace:
            top2_vals, top2_ids = torch.topk(logits, k=2, dim=-1)
            trace.append(
                DecodeTraceStep(
                    t=t,
                    u=u,
                    emitted_id=y,
                    ctx=tuple(ctx),
                    blank_logit=float(logits[blank_id].item()),
                    top_token_id=int(top2_ids[0].item()),
                    top_logit=float(top2_vals[0].item()),
                    second_logit=float(top2_vals[1].item()),
                )
            )
        if y != blank_id:
            token_ids.append(y)
            token_frames.append(t)
            u += 1
            ctx = ctx[1:] + [y]
            dec_in = torch.tensor([ctx], dtype=torch.int64, device=dev)
            dec_out = model.decoder(dec_in, need_pad=False)

        if measure_latency and ((t + 1) % chunk_frames == 0 or t == t_len - 1):
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            now = time.perf_counter()
            n_frames_in_chunk = (t % chunk_frames) + 1
            chunk_encode_share = encode_ms * (n_frames_in_chunk / max(1, t_len))
            chunk_latencies_ms.append(chunk_encode_share + (now - chunk_t0) * 1000.0)
            chunk_t0 = now

    if measure_latency and dev.type == "cuda":
        torch.cuda.synchronize(dev)
    decode_ms = (time.perf_counter() - t_dec_start) * 1000.0

    step_logits = torch.stack(logits_list, dim=0) if logits_list else None
    text = sp.decode(token_ids)
    return DecodeOutput(
        token_ids=token_ids,
        token_frames=token_frames,
        text=text,
        step_logits=step_logits,
        trace=trace,
        encode_ms=encode_ms,
        decode_ms=decode_ms,
        chunk_latencies_ms=chunk_latencies_ms,
    )


@torch.inference_mode()
def greedy_decode_batch(
    model,
    enc_list: List[Tuple[torch.Tensor, torch.Tensor]],
    sp: spm.SentencePieceProcessor,
    device: str | torch.device,
    blank_id: int = 0,
    context_size: int = 2,
    hook_manager: Any = None,
    clean_enc_list: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
) -> Tuple[List[str], List[float]]:
    """Batched greedy RNN-T decode over cached (1, T_i, D) encoder outputs."""
    if not enc_list:
        return [], []
    dev = torch.device(device)
    bsz = len(enc_list)
    lens_list = [int(el[0].item()) for _, el in enc_list]
    t_max = max(lens_list)
    enc_dim = int(enc_list[0][0].shape[-1])

    enc_pad = torch.zeros((bsz, t_max, enc_dim), dtype=enc_list[0][0].dtype, device=dev)
    for i, (e, _) in enumerate(enc_list):
        ti = lens_list[i]
        enc_pad[i, :ti, :] = e[0, :ti, :].to(dev)

    clean_pad = None
    if clean_enc_list is not None:
        clean_pad = torch.zeros_like(enc_pad)
        for i, (e, _) in enumerate(clean_enc_list):
            ti = lens_list[i]
            clean_pad[i, :ti, :] = e[0, :ti, :].to(dev)

    lens_t = torch.tensor(lens_list, dtype=torch.int64, device=dev)
    init_ctx = [-1] * (context_size - 1) + [blank_id]
    ctx = torch.tensor(init_ctx, dtype=torch.int64, device=dev).unsqueeze(0).repeat(bsz, 1)
    dec_out = model.decoder(ctx, need_pad=False)

    emitted_per_item: List[List[int]] = [[] for _ in range(bsz)]
    t0 = time.perf_counter()
    for t in range(t_max):
        enc_t = enc_pad[:, t : t + 1, :]
        if hook_manager is not None and clean_pad is not None:
            hook_manager.prepare_clean_blank_logit(model, clean_pad[:, t : t + 1, :], dec_out, blank_id=blank_id)
        elif hook_manager is not None and hook_manager.needs_clean_blank_ref():
            hook_manager.prepare_clean_blank_logit(model, enc_t, dec_out, blank_id=blank_id)

        logits = model.joiner(enc_t, dec_out, project_input=True).squeeze(1)
        y = logits.argmax(dim=-1)
        live = t < lens_t
        emit = live & (y != blank_id)
        if bool(emit.any().item()):
            emit_idx = emit.nonzero(as_tuple=False).squeeze(1).tolist()
            y_cpu = y[emit].tolist()
            for b_i, tok in zip(emit_idx, y_cpu):
                emitted_per_item[b_i].append(int(tok))
            new_ctx = torch.cat([ctx[:, 1:], y.unsqueeze(1)], dim=1)
            ctx = torch.where(emit.unsqueeze(1), new_ctx, ctx)
            dec_out = model.decoder(ctx, need_pad=False)

    total_ms = (time.perf_counter() - t0) * 1000.0
    per_item_ms = [total_ms / bsz] * bsz
    texts = [sp.decode(toks) for toks in emitted_per_item]
    return texts, per_item_ms
