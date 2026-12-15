"""Adapter Cohere Transcribe 2 (CohereLabs/cohere-transcribe-2.0 và cohere-transcribe-2.0-nano).

Dùng tích hợp gốc của Hugging Face `transformers` (`AutoModelForSpeechSeq2Seq`, `AutoProcessor` với
`model_type: cohere_asr_v2`). Yêu cầu Python >= 3.11 và `transformers>=5.27.0` (hoặc nhánh `main`).

Config:
  engine: cohere_transcribe
  model:
    id: CohereLabs/cohere-transcribe-2.0 | CohereLabs/cohere-transcribe-2.0-nano
    revision: <commit sha>   # tuỳ chọn; bỏ qua nếu là "unknown" / "main" / "theo cache local"
    dir: <local path>        # tuỳ chọn; ưu tiên nạp từ thư mục local nếu tồn tại
  inference_mode: open_vocab
  decode:
    device: auto             # auto | cuda | cuda:0 | cpu
    dtype: auto              # auto (cuda: bf16 nếu hỗ trợ else fp16; cpu: fp32) | bf16 | fp16 | fp32
    language: vi             # mã 14 ngôn ngữ hỗ trợ hoặc null để tự nhận dạng
    transcript_mode: verbatim # verbatim (giữ từ đệm/lặp) | clean
    num_beams: 1             # greedy = 1
    max_new_tokens: null     # tuỳ chọn
  batch: 4
"""
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from gipbench.infer.adapters.base import ASRAdapter, AdapterInfo, load_audio

SUPPORTED_LANGUAGES = frozenset({"ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"})
TRANSCRIPT_MODES = ("verbatim", "clean")
DTYPES = ("auto", "bf16", "fp16", "fp32")
_UNPINNED_REVISIONS = frozenset({"", "unknown", "main", "theo cache local"})


class CohereTranscribeAdapter(ASRAdapter):
    """Adapter cho Cohere Transcribe 2 (2B và 450M Nano) qua Hugging Face `transformers`."""

    def __init__(self, cfg: Dict):
        d = cfg.get("decode") or {}
        self.cfg = cfg
        model_cfg = cfg["model"]
        self.model_id: str = model_cfg["id"]
        self.model_dir: Optional[str] = model_cfg.get("dir")
        self.revision: Optional[str] = model_cfg.get("revision")

        language = d.get("language", "vi")
        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError(f"language '{language}' không thuộc {sorted(SUPPORTED_LANGUAGES)} hoặc null")
        self.language: Optional[str] = language

        transcript_mode = d.get("transcript_mode", "verbatim")
        if transcript_mode not in TRANSCRIPT_MODES:
            raise ValueError(f"transcript_mode '{transcript_mode}' không thuộc {TRANSCRIPT_MODES}")
        self.transcript_mode: str = transcript_mode

        dtype_req = d.get("dtype", "auto")
        if dtype_req not in DTYPES:
            raise ValueError(f"dtype '{dtype_req}' không thuộc {DTYPES}")
        self.dtype_req: str = dtype_req

        self.device_req: str = d.get("device", "auto")
        self.num_beams: int = int(d.get("num_beams", 1))
        if self.num_beams < 1:
            raise ValueError(f"num_beams phải >= 1, nhận {self.num_beams}")

        raw_max_tokens = d.get("max_new_tokens")
        self.max_new_tokens: Optional[int] = int(raw_max_tokens) if raw_max_tokens is not None else None

        decoding = {
            "language": self.language,
            "transcript_mode": self.transcript_mode,
            "num_beams": self.num_beams,
        }
        if self.max_new_tokens is not None:
            decoding["max_new_tokens"] = self.max_new_tokens

        self.info = AdapterInfo(
            system=cfg["system"],
            engine="cohere_transcribe",
            model_id=self.model_id,
            revision=self.revision or "unknown",
            inference_mode=cfg["inference_mode"],
            sample_rate=16000,
            decoding=decoding,
            device=self.device_req,
            precision=self.dtype_req,
            batch_size=int(cfg.get("batch", 4)),
            max_chunk_sec=None,  # CohereAsrV2Processor tự cắt audio > 35s và ghép qua audio_chunk_index
        )
        self.processor = None
        self.model = None
        self.torch = None
        self.device: Optional[str] = None
        self.torch_dtype = None

    @staticmethod
    def _resolve_dtype(torch, device: str, dtype_req: str):
        is_cuda = device.startswith("cuda")
        if not is_cuda:
            if dtype_req == "fp16":
                return torch.float16, "fp16"
            if dtype_req == "bf16":
                return torch.bfloat16, "bf16"
            return torch.float32, "fp32"
        if dtype_req == "auto":
            if torch.cuda.is_bf16_supported():
                return torch.bfloat16, "bf16"
            return torch.float16, "fp16"
        return {"bf16": (torch.bfloat16, "bf16"),
                "fp16": (torch.float16, "fp16"),
                "fp32": (torch.float32, "fp32")}[dtype_req]

    def load(self) -> None:
        import torch
        import transformers
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

        use_local = bool(self.model_dir) and Path(self.model_dir).exists()
        source = str(self.model_dir) if use_local else self.model_id
        load_kwargs = {}
        rev = (self.revision or "").strip()
        if not use_local and rev not in _UNPINNED_REVISIONS:
            load_kwargs["revision"] = rev

        if self.device_req == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.device_req

        torch_dtype, precision_name = self._resolve_dtype(torch, device, self.dtype_req)

        try:
            self.processor = AutoProcessor.from_pretrained(source, **load_kwargs)
            try:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(source, dtype=torch_dtype, **load_kwargs)
            except TypeError:
                model = AutoModelForSpeechSeq2Seq.from_pretrained(source, torch_dtype=torch_dtype, **load_kwargs)
        except (KeyError, ValueError) as exc:
            if "cohere_asr_v2" in str(exc):
                raise RuntimeError(
                    f"transformers {transformers.__version__} chưa hỗ trợ model_type 'cohere_asr_v2'. "
                    "Hãy cài bản mới: pip install \"transformers>=5.27.0\" "
                    "(hoặc \"transformers[torch,audio] @ git+https://github.com/huggingface/transformers\")"
                ) from exc
            raise

        self.model = model.to(device).eval()
        self.torch = torch
        self.device = device
        self.torch_dtype = torch_dtype

        self.info.device = device
        self.info.precision = precision_name
        self.info.threads = torch.get_num_threads()
        self.info.extra["transformers"] = transformers.__version__
        self.info.extra["source"] = source

    def transcribe_batch(self, audio_paths: Sequence[str]) -> List[str]:
        if self.model is None or self.processor is None:
            raise RuntimeError("CohereTranscribeAdapter chưa được load() trước khi transcribe_batch()")

        out = [""] * len(audio_paths)
        valid_indices: List[int] = []
        valid_wavs: List[np.ndarray] = []
        for idx, p in enumerate(audio_paths):
            wav, _ = load_audio(p, 16000)
            if len(wav) > 0:
                valid_indices.append(idx)
                valid_wavs.append(wav)

        if not valid_wavs:
            return out

        inputs = self.processor.apply_transcription_request(
            valid_wavs,
            language=self.language,
            transcript_mode=self.transcript_mode,
        )
        audio_chunk_index = inputs.pop("audio_chunk_index", None)
        inputs = inputs.to(self.device, dtype=self.torch_dtype)

        gen_kwargs = {}
        if self.num_beams > 1:
            gen_kwargs["num_beams"] = self.num_beams
        if self.max_new_tokens is not None:
            gen_kwargs["max_new_tokens"] = self.max_new_tokens

        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, **gen_kwargs)

        decode_kwargs = {"skip_special_tokens": True}
        if audio_chunk_index is not None:
            decode_kwargs["audio_chunk_index"] = audio_chunk_index
        texts = self.processor.decode(outputs, **decode_kwargs)
        texts_list = [texts] if isinstance(texts, str) else list(texts)

        if len(texts_list) != len(valid_indices):
            raise RuntimeError(f"processor.decode trả {len(texts_list)} hyp cho {len(valid_indices)} audio hợp lệ")

        for idx, text in zip(valid_indices, texts_list):
            out[idx] = text.strip()
        return out
