"""Backward-compatible VietNote-78M loader wrapper delegating to models.backbone_loader."""

from models.backbone_loader import (
    DEFAULT_AUDIT_PATH,
    DEFAULT_ICEFALL_DIR,
    DecodeOutput,
    DecodeTraceStep,
    audit_path_for_tag,
    build_base_asr_model,
    encode_text_for_model,
    get_fbank_extractor,
    greedy_decode_batch,
    greedy_decode_utterance,
    load_audio_16k,
    load_audit_config,
    load_backbone_model,
    normalize_transcript,
    resolve_repo_path,
)


def load_vietnote_model(
    track: str = "track_a",
    checkpoint=None,
    audit_path=DEFAULT_AUDIT_PATH,
    device="cuda",
    mlp_dim=None,
    num_layers=None,
    dropout=None,
    modality_dropout: float = 0.0,
    warm_start_from_track_a: bool = False,
    native_joiner: bool = False,
):
    return load_backbone_model(
        model_tag="vietnote78",
        track=track,
        checkpoint=checkpoint,
        audit_path=audit_path,
        device=device,
        mlp_dim=mlp_dim,
        num_layers=num_layers,
        dropout=dropout,
        modality_dropout=modality_dropout,
        warm_start_from_track_a=warm_start_from_track_a,
        native_joiner=native_joiner,
    )


__all__ = [
    "DEFAULT_AUDIT_PATH",
    "DEFAULT_ICEFALL_DIR",
    "DecodeOutput",
    "DecodeTraceStep",
    "audit_path_for_tag",
    "build_base_asr_model",
    "encode_text_for_model",
    "get_fbank_extractor",
    "greedy_decode_batch",
    "greedy_decode_utterance",
    "load_audio_16k",
    "load_audit_config",
    "load_backbone_model",
    "load_vietnote_model",
    "normalize_transcript",
    "resolve_repo_path",
]
