"""HTTP client and audio helpers for dotieuthien/vieneu-tts-lite.

Provides concurrent streaming-server requests (matching MAX_STREAMS=16/32 slots),
clipping detection/retry (addressing ~6% clipping noted at high concurrency),
and deterministic 8 kHz narrowband simulation for training augmentation.
"""

import array
import io
import json
import sys
import urllib.error
import urllib.request
import wave
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


def pcm16_bytes_to_floats(raw: bytes) -> List[float]:
    """Decode little-endian mono PCM16 bytes into floats in ``[-1.0, 1.0]``."""
    if len(raw) < 2:
        return []
    usable = len(raw) - (len(raw) % 2)
    arr = array.array("h")
    arr.frombytes(raw[:usable])
    if sys.byteorder == "big":
        arr.byteswap()
    return [val / 32768.0 for val in arr]


def _wav_bytes_to_floats(raw: bytes) -> Tuple[List[float], int]:
    with wave.open(io.BytesIO(raw), "rb") as w:
        nch, sw, sr, nframes = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        frames = w.readframes(nframes)
    if sw != 2:
        raise ValueError(f"Unsupported WAV sample width: {sw * 8}-bit")
    vals = pcm16_bytes_to_floats(frames)
    if nch > 1:
        vals = [sum(vals[i : i + nch]) / nch for i in range(0, len(vals) - nch + 1, nch)]
    return vals, sr


def compute_clip_frac(samples: Sequence[float], threshold: float = 0.995) -> float:
    """Return fraction of samples whose absolute amplitude reaches ``threshold``."""
    n = len(samples)
    if n == 0:
        return 0.0
    clipped = sum(1 for v in samples if abs(v) >= threshold)
    return clipped / n


def apply_bandlimit_8k(samples: Sequence[float], sr: int = 16000) -> List[float]:
    """Simulate 8 kHz narrowband telephony channel (4 kHz LPF + downsample/upsample)."""
    if not samples or sr <= 8000:
        return list(samples)
    try:
        import numpy as np

        x = np.asarray(samples, dtype=np.float64)
        spec = np.fft.rfft(x)
        cut = int(len(spec) * 4000.0 / (sr / 2.0))
        spec[cut:] = 0.0
        lp = np.fft.irfft(spec, n=len(x)).astype(np.float32)
        from gipbench.dataset.synth.backends import resample

        if sr % 8000 == 0:
            step = sr // 8000
            down = lp[::step].tolist()
            up = resample(down, 8000, sr)
        else:
            down = resample(lp.tolist(), sr, 8000)
            up = resample(down, 8000, sr)
        if len(up) < len(samples):
            up.extend([0.0] * (len(samples) - len(up)))
        return [float(max(-1.0, min(1.0, v))) for v in up[: len(samples)]]
    except ImportError:
        from gipbench.dataset.synth.backends import resample

        down = resample(samples, sr, 8000)
        up = resample(down, 8000, sr)
        if len(up) < len(samples):
            up.extend([0.0] * (len(samples) - len(up)))
        return [float(max(-1.0, min(1.0, v))) for v in up[: len(samples)]]


class VieNeuLiteClient:
    """HTTP client for ``vieneu-tts-lite`` OpenAI-compatible ``/v1/audio/speech`` endpoint."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        timeout: float = 60.0,
        response_format: str = "pcm",
        sample_rate: int = 48000,
        max_retries: int = 2,
        clip_threshold: float = 0.995,
        max_clip_frac: float = 0.001,
        speed: float = 1.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.response_format = str(response_format)
        self.sample_rate = int(sample_rate)
        self.max_retries = int(max_retries)
        self.clip_threshold = float(clip_threshold)
        self.max_clip_frac = float(max_clip_frac)
        self.speed = float(speed)

    def health(self) -> Dict:
        req = urllib.request.Request(f"{self.base_url}/health", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def voices(self) -> List[str]:
        """Return available preset voice names from ``GET /v1/voices``."""
        req = urllib.request.Request(f"{self.base_url}/v1/voices", method="GET")
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return list(data.get("voices") or [])

    def _request_audio(self, text: str, voice: str, seed: Optional[int]) -> bytes:
        payload: Dict[str, object] = {
            "input": text,
            "response_format": self.response_format,
        }
        if voice:
            payload["voice"] = voice
        if self.speed != 1.0:
            payload["speed"] = self.speed
        if seed is not None:
            payload["seed"] = int(seed)
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/v1/audio/speech",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def synthesize_samples(
        self, text: str, voice: str = "", seed: Optional[int] = None
    ) -> Tuple[List[float], int, Dict]:
        """Synthesize audio with automatic clipping detection and retry."""
        last_clip = 0.0
        attempts = 0
        for attempt in range(self.max_retries + 1):
            attempts = attempt + 1
            cur_seed = (seed + attempt) if seed is not None else None
            raw = self._request_audio(text, voice, cur_seed)
            if self.response_format == "wav":
                samples, sr = _wav_bytes_to_floats(raw)
            else:
                samples, sr = pcm16_bytes_to_floats(raw), self.sample_rate
            if not samples:
                raise RuntimeError("vieneu-tts-lite returned empty audio")
            clip_frac = compute_clip_frac(samples, self.clip_threshold)
            last_clip = clip_frac
            if self.max_clip_frac <= 0.0 or clip_frac <= self.max_clip_frac:
                return samples, sr, {"clip_frac": round(clip_frac, 6), "attempts": attempts}
        raise RuntimeError(
            f"audio clipped after {attempts} attempts (clip_frac={last_clip:.6f} > {self.max_clip_frac})"
        )

    def synthesize_to_wav(self, text: str, voice: str, out_path: str, seed: Optional[int] = None) -> Dict:
        """Synthesize and write a 16-bit mono PCM WAV to ``out_path``."""
        from gipbench.dataset.synth.backends import write_wav16

        samples, sr, stats = self.synthesize_samples(text, voice=voice, seed=seed)
        write_wav16(out_path, samples, sr)
        return stats

    def synthesize_batch_concurrent(
        self,
        items: Sequence[Tuple[str, str, str, Optional[int]]],
        *,
        max_workers: int = 16,
    ) -> List[Dict]:
        """Concurrently synthesize ``[(text, voice, out_path, seed), ...]`` to saturate GPU slots."""
        def _run(item: Tuple[str, str, str, Optional[int]]) -> Dict:
            text, voice, out_path, seed = item
            try:
                stats = self.synthesize_to_wav(text, voice, out_path, seed=seed)
                return {"ok": True, "out_path": out_path, "stats": stats}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "out_path": out_path, "error": f"{exc.__class__.__name__}: {exc}"}

        workers = max(1, min(int(max_workers), max(1, len(items))))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_run, items))
