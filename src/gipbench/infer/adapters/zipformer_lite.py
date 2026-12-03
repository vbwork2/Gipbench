"""ASRAdapter wrapping the GPU continuous-batching Zipformer-lite engine.

Config example:
  engine: zipformer_lite
  model: {id: VietNote-Zipformer-78M, revision: "...", dir: models/vietnote78/offline/fp32}
  inference_mode: open_vocab
  decode:
    profile: rtx3050_4gb   # rtx3050_4gb | gpu_12gb | cpu
    device: auto           # auto | cuda | cpu
    window_s: 30.0
    extra_s: 2.0
    blank_penalty: 0.0
    threads: 4
    cuda_graph: true
"""

from pathlib import Path
from typing import Dict, List, Sequence

from gipbench.infer.adapters.base import ASRAdapter, AdapterInfo, file_sha256, load_audio
from gipbench.infer.decode import pick
from gipbench.infer.zipformer_lite.engine import LiteEngine, VRAM_PROFILES
from gipbench.infer.zipformer_lite.fbank import SR
from gipbench.infer.zipformer_lite.transducer import LiteTransducer


class ZipformerLiteAdapter(ASRAdapter):
    """Offline Zipformer FP32 adapter using ``LiteTransducer`` + ``LiteEngine``."""

    def __init__(self, cfg: Dict, work_dir: Path):
        self.cfg = cfg
        self.work_dir = Path(work_dir)
        d = cfg.get("decode") or {}
        profile_name = str(d.get("profile", "rtx3050_4gb"))
        if profile_name not in VRAM_PROFILES:
            raise ValueError(f"Unknown zipformer_lite profile '{profile_name}'; choose from {sorted(VRAM_PROFILES)}")
        profile = dict(VRAM_PROFILES[profile_name])

        self.device_req = str(d.get("device", "auto"))
        if self.device_req == "cpu":
            profile = dict(VRAM_PROFILES["cpu"])
            profile_name = "cpu"

        self.profile_name = profile_name
        self.dec = {
            "profile": profile_name,
            "device": self.device_req,
            "num_slots": int(d.get("num_slots", profile["num_slots"])),
            "steps": int(d.get("steps", profile["steps"])),
            "admit_max": int(d.get("admit_max", profile["admit_max"])),
            "admit_max_seconds": float(d.get("admit_max_seconds", profile["admit_max_seconds"])),
            "gpu_mem_gb": d.get("gpu_mem_gb", profile["gpu_mem_gb"]),
            "release_gb": float(d.get("release_gb", profile["release_gb"])),
            "window_s": float(d.get("window_s", profile["window_s"])),
            "extra_s": float(d.get("extra_s", profile["extra_s"])),
            "blank_penalty": float(d.get("blank_penalty", 0.0)),
            "threads": int(d.get("threads", 4)),
            "cuda_graph": bool(d.get("cuda_graph", profile["cuda_graph"])),
            "warm_up": bool(d.get("warm_up", False)),
            "decoding_method": "greedy_search",
        }
        self.model_dir = Path(cfg["model"]["dir"])
        if not self.model_dir.is_absolute():
            from gipbench.core.paths import REPO

            self.model_dir = REPO / self.model_dir

        self.info = AdapterInfo(
            system=cfg["system"],
            engine="zipformer_lite",
            model_id=cfg["model"]["id"],
            revision=cfg["model"].get("revision", "unknown"),
            inference_mode=cfg["inference_mode"],
            sample_rate=SR,
            decoding=self.dec,
            device=self.device_req,
            precision="fp32",
            threads=self.dec["threads"],
            batch_size=int(cfg.get("batch", self.dec["num_slots"])),
            max_chunk_sec=self.dec["window_s"],
        )
        self.asr: LiteTransducer | None = None
        self.engine: LiteEngine | None = None

    def load(self) -> None:
        md = self.model_dir
        paths = {
            "encoder": str(pick(md, "encoder", "fp32")),
            "decoder": str(pick(md, "decoder", "fp32")),
            "joiner": str(pick(md, "joiner", "fp32")),
            "tokens": str(md / "tokens.txt"),
        }
        self.info.extra["model_files"] = {
            k: {"path": paths[k], "sha256": file_sha256(paths[k])}
            for k in ("encoder", "decoder", "joiner", "tokens")
        }
        self.asr = LiteTransducer(
            paths,
            device=self.device_req,
            gpu_mem_gb=self.dec["gpu_mem_gb"],
            num_threads=self.dec["threads"],
            release_gb=self.dec["release_gb"],
        )
        self.info.device = str(self.asr.device)
        self.info.extra["ort_provider"] = self.asr.ort_provider
        self.engine = LiteEngine(
            self.asr,
            num_slots=self.dec["num_slots"],
            steps=self.dec["steps"],
            window_s=self.dec["window_s"],
            extra_s=self.dec["extra_s"],
            admit_max=self.dec["admit_max"],
            admit_max_seconds=self.dec["admit_max_seconds"],
            cuda_graph=self.dec["cuda_graph"],
            blank_penalty=self.dec["blank_penalty"],
        )
        if self.dec["warm_up"]:
            self.engine.warm_up()

    def transcribe_batch_tokens(self, audio_paths: Sequence[str]) -> List[Dict]:
        """Decode a batch of audio files concurrently and return full token-info dicts."""
        if self.engine is None or self.asr is None:
            raise RuntimeError("ZipformerLiteAdapter.load() must be called before transcribe_batch")
        futures = []
        for path in audio_paths:
            samples, sr = load_audio(path, target_sr=SR)
            futures.append(self.engine.submit(samples, sample_rate=sr))
        out = []
        for fut in futures:
            tokens, frames, logps = fut.result()
            out.append(self.asr.result(tokens, frames, logps))
        return out

    def transcribe_batch(self, audio_paths: Sequence[str]) -> List[str]:
        return [item["hyp"] for item in self.transcribe_batch_tokens(audio_paths)]

    def close(self) -> None:
        if self.engine is not None:
            self.engine.close()
            self.engine = None
