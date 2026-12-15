"""Adapter PyTorch cho vi-asr-bench: chạy trực tiếp Gipformer 1.5, VietNote-78M và DeepJoinerMLP."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import sentencepiece as spm
import torch

from models.backbone_loader import get_fbank_extractor, load_backbone_model
from vi_asr_bench.adapters.base import SAMPLE_RATE, Adapter
from vi_asr_bench.adapters.sherpa_transducer import split_at_quiet


class GipbenchZipformerAdapter(Adapter):
    """Adapter dùng chung cho các backbone Zipformer2/Gipformer (Track A và Track B DeepJoinerMLP)."""

    model_id: str
    model_tag: str
    track: str
    checkpoint_rel: Optional[str] = None
    supports_streaming: bool = False
    #: Ánh xạ cỡ chunk (giây) -> (chunk_size ở 50 Hz, left_context_frames ở 50 Hz).
    supported_streaming_chunks: Dict[float, Tuple[int, int]] = {}
    beam_size: int = 4
    batch_seconds: float = 64.0
    max_offline_seconds: float = 40.0
    tail_pad_s: float = 0.3

    def __init__(self) -> None:
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._fbank = None
        self._models: Dict[Tuple[int, int], Tuple[torch.nn.Module, spm.SentencePieceProcessor, dict]] = {}
        # Nạp sẵn cấu hình mặc định (offline) để cập nhật chính xác param_count ngay khi khởi tạo.
        model, _, _ = self._get_model(-1, -1)
        self.param_count = sum(p.numel() for p in model.parameters())

    def _get_fbank(self):
        if self._fbank is None:
            self._fbank = get_fbank_extractor(self._device)
        return self._fbank

    def _get_model(
        self, chunk_size: int, left_context_frames: int
    ) -> Tuple[torch.nn.Module, spm.SentencePieceProcessor, dict]:
        key = (int(chunk_size), int(left_context_frames))
        if key not in self._models:
            model, sp, audit_cfg = load_backbone_model(
                model_tag=self.model_tag,
                track=self.track,
                checkpoint=self.checkpoint_rel,
                device=self._device,
                chunk_size=key[0],
                left_context_frames=key[1],
            )
            model.unk_id = int(audit_cfg.get("unk_id", 2))
            model.eval()
            self._models[key] = (model, sp, audit_cfg)
        return self._models[key]

    @torch.inference_mode()
    def _decode_batch(
        self,
        model: torch.nn.Module,
        sp: spm.SentencePieceProcessor,
        waveforms: List[np.ndarray],
    ) -> List[str]:
        from beam_search import modified_beam_search

        fbank = self._get_fbank()
        wav_tensors = [torch.from_numpy(w) for w in waveforms]
        feats, feat_lens = fbank(wav_tensors)
        enc, enc_lens = model.forward_encoder(feats.to(self._device), feat_lens.to(self._device))
        hyps = modified_beam_search(
            model=model,
            encoder_out=enc,
            encoder_out_lens=enc_lens,
            beam=self.beam_size,
        )
        return [sp.decode(ids).strip() for ids in hyps]

    def _decode_batch_oom_safe(
        self,
        model: torch.nn.Module,
        sp: spm.SentencePieceProcessor,
        waveforms: List[np.ndarray],
    ) -> List[str]:
        if not waveforms:
            return []
        try:
            return self._decode_batch(model, sp, waveforms)
        except torch.cuda.OutOfMemoryError:
            if self._device.type == "cuda":
                torch.cuda.empty_cache()
            if len(waveforms) == 1:
                raise
            mid = len(waveforms) // 2
            return self._decode_batch_oom_safe(model, sp, waveforms[:mid]) + self._decode_batch_oom_safe(
                model, sp, waveforms[mid:]
            )

    def _transcribe_offline(self, waveforms: List[np.ndarray]) -> List[str]:
        model, sp, _ = self._get_model(-1, -1)
        flat_pieces: List[np.ndarray] = []
        utt_slices: List[Tuple[int, int]] = []
        for wav in waveforms:
            pieces = split_at_quiet(wav, self.max_offline_seconds)
            start = len(flat_pieces)
            flat_pieces.extend(pieces)
            utt_slices.append((start, len(flat_pieces)))

        piece_texts = self._decode_batch_oom_safe(model, sp, flat_pieces)
        return [
            " ".join(t for t in piece_texts[s:e] if t)
            for s, e in utt_slices
        ]

    def _transcribe_streaming(self, waveforms: List[np.ndarray], chunk_s: float) -> List[str]:
        if chunk_s not in self.supported_streaming_chunks:
            supported = ", ".join(f"{c:g}" for c in sorted(self.supported_streaming_chunks))
            raise ValueError(
                f"{self.model_id}: không hỗ trợ chunk {chunk_s:g}s; hỗ trợ: {supported}"
            )
        chunk_frames, left_ctx = self.supported_streaming_chunks[chunk_s]
        model, sp, _ = self._get_model(chunk_frames, left_ctx)
        tail = np.zeros(round(self.tail_pad_s * SAMPLE_RATE), dtype=np.float32)

        # Thử giải mã theo lô ở chế độ streaming (được kiểm tra lại bằng probe_streaming.py).
        padded = [np.concatenate([wav, tail]) for wav in waveforms]
        return self._decode_batch_oom_safe(model, sp, padded)

    def transcribe_waveforms(
        self,
        waveforms: List[np.ndarray],
        sample_rate: int = SAMPLE_RATE,
        streaming_chunk_s: Optional[float] = None,
    ) -> List[str]:
        self.check_request(sample_rate, streaming_chunk_s)
        clean_wavs: List[np.ndarray] = []
        for wav in waveforms:
            arr = np.ascontiguousarray(wav, dtype=np.float32)
            if arr.ndim != 1 or arr.size == 0:
                raise ValueError(f"{self.model_id}: cần sóng âm mono một chiều, không rỗng")
            clean_wavs.append(arr)

        if streaming_chunk_s is None:
            return self._transcribe_offline(clean_wavs)
        return self._transcribe_streaming(clean_wavs, streaming_chunk_s)


class Gipformer15TrackAPt(GipbenchZipformerAdapter):
    model_id = "gipformer15-track-a-pt"
    model_tag = "gipformer15"
    track = "track_a"
    checkpoint_rel = None
    supports_streaming = False


class Gipformer15DeepJoinerIter2(GipbenchZipformerAdapter):
    model_id = "gipformer15-deepjoiner-iter2"
    model_tag = "gipformer15"
    track = "track_b"
    checkpoint_rel = "exp/deepjoiner/gipformer15/checkpoints/deep_joiner_best.pt"
    supports_streaming = False


class Gipformer15DeepJoinerIter2p5(GipbenchZipformerAdapter):
    model_id = "gipformer15-deepjoiner-iter2p5"
    model_tag = "gipformer15"
    track = "track_b"
    checkpoint_rel = "exp/deepjoiner/gipformer15/checkpoints/deep_joiner_iter2p5_best.pt"
    supports_streaming = False


class VietNote78TrackAPt(GipbenchZipformerAdapter):
    model_id = "vietnote78-track-a-pt"
    model_tag = "vietnote78"
    track = "track_a"
    checkpoint_rel = None
    supports_streaming = True
    supported_streaming_chunks = {0.64: (32, 128), 0.32: (16, 128)}


class VietNote78DeepJoinerIter2(GipbenchZipformerAdapter):
    model_id = "vietnote78-deepjoiner-iter2"
    model_tag = "vietnote78"
    track = "track_b"
    checkpoint_rel = "exp/deepjoiner/vietnote78/checkpoints/deep_joiner_best.pt"
    supports_streaming = False


class VietNote78DeepJoinerIter2p5(GipbenchZipformerAdapter):
    model_id = "vietnote78-deepjoiner-iter2p5"
    model_tag = "vietnote78"
    track = "track_b"
    checkpoint_rel = "exp/deepjoiner/vietnote78/checkpoints/deep_joiner_iter2p5_best.pt"
    supports_streaming = True
    supported_streaming_chunks = {0.64: (32, 128), 0.32: (16, 128)}
