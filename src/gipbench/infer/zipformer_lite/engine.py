"""Continuous batching over fixed GPU/CPU slots with sliding-window long-audio support.

Adapted from dotieuthien/zipformer-asr-lite for VietNote-78M and GipFormer-68M,
adding hardware VRAM profiles, ``blank_penalty`` support inside CUDA graphs,
and clean thread shutdown via ``close()``.
"""

import collections
import contextlib
import math
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from gipbench.infer.zipformer_lite.fbank import SR, num_frames
from gipbench.infer.zipformer_lite.transducer import FRAME_S, START, out_frames

VRAM_PROFILES: Dict[str, Dict] = {
    "rtx3050_4gb": {
        "num_slots": 4,
        "steps": 8,
        "admit_max": 2,
        "admit_max_seconds": 45.0,
        "gpu_mem_gb": 2.5,
        "release_gb": 2.2,
        "window_s": 30.0,
        "extra_s": 2.0,
        "cuda_graph": True,
    },
    "gpu_12gb": {
        "num_slots": 32,
        "steps": 8,
        "admit_max": 16,
        "admit_max_seconds": 240.0,
        "gpu_mem_gb": 8.0,
        "release_gb": 7.4,
        "window_s": 30.0,
        "extra_s": 2.0,
        "cuda_graph": True,
    },
    "cpu": {
        "num_slots": 4,
        "steps": 8,
        "admit_max": 2,
        "admit_max_seconds": 60.0,
        "gpu_mem_gb": None,
        "release_gb": 0.0,
        "window_s": 30.0,
        "extra_s": 2.0,
        "cuda_graph": False,
    },
}


class Busy(Exception):
    pass


class TooLong(Exception):
    pass


@dataclass(eq=False)
class Request:
    windows: int
    parts: dict = field(default_factory=dict)
    arrival: float = field(default_factory=time.perf_counter)
    future: Future = field(default_factory=Future)


@dataclass(eq=False)
class Job:
    """One sliding window of an utterance request."""

    samples: np.ndarray
    seconds: float
    request: Request
    index: int
    offset: int
    keep: Tuple[float, float]


class LiteEngine:
    """Two-thread (prefill + greedy) slot engine with optional CUDA graph capture."""

    def __init__(
        self,
        asr,
        *,
        num_slots: int = 4,
        steps: int = 8,
        max_seconds: float = 300.0,
        window_s: float = 30.0,
        extra_s: float = 2.0,
        admit_max: int = 2,
        admit_max_seconds: float = 45.0,
        max_pending_s: float = 120.0,
        cuda_graph: bool = True,
        blank_penalty: float = 0.0,
    ):
        self.asr = asr
        self.steps = steps
        self.admit_max = admit_max
        self.max_seconds = max_seconds
        self.window_s = window_s
        self.extra_s = extra_s
        self.admit_max_seconds = admit_max_seconds
        self.max_pending_s = max_pending_s
        self.blank_penalty = float(blank_penalty)

        cuda = asr.device.type == "cuda"
        self.config = dict(
            num_slots=num_slots,
            steps=steps,
            max_seconds=max_seconds,
            window_s=window_s,
            extra_s=extra_s,
            admit_max=admit_max,
            admit_max_seconds=admit_max_seconds,
            max_pending_s=max_pending_s,
            cuda_graph=bool(cuda_graph and cuda),
            blank_penalty=self.blank_penalty,
        )

        dev, b = asr.device, num_slots
        self.t_max = max(1, out_frames(num_frames(int(window_s * SR))))
        self.enc = torch.zeros(b, self.t_max, asr.enc_dim, device=dev)
        self.length = torch.zeros(b, dtype=torch.int64, device=dev)
        self.t = torch.zeros(b, dtype=torch.int64, device=dev)
        self.n = torch.zeros(b, dtype=torch.int64, device=dev)
        self.active = torch.zeros(b, dtype=torch.bool, device=dev)
        self.ctx = torch.tensor([START], device=dev).repeat(b, 1)
        self.dec = asr.decode(self.ctx)
        self.tokens = torch.zeros(b, self.t_max, dtype=torch.int64, device=dev)
        self.frames = torch.zeros(b, self.t_max, dtype=torch.int64, device=dev)
        self.logps = torch.zeros(b, self.t_max, device=dev)
        self.rows = torch.arange(b, device=dev)
        self.owner: list[Optional[Job]] = [None] * b

        self.pending = collections.deque()
        self.pending_s = 0.0
        self.ready = collections.deque()
        self.free = b
        self.stats = collections.Counter()
        self.lock = threading.Condition()
        self._stop = False

        self.stream = torch.cuda.Stream(dev, priority=-1) if cuda else None
        self.graph = self._capture() if self.config["cuda_graph"] else None
        if cuda:
            torch.cuda.synchronize(dev)

        self._prefill_thread = threading.Thread(target=self._prefill_loop, name="zipformer-lite-prefill", daemon=True)
        self._greedy_thread = threading.Thread(target=self._greedy_loop, name="zipformer-lite-greedy", daemon=True)
        self._prefill_thread.start()
        self._greedy_thread.start()

    def close(self, timeout: float = 5.0) -> None:
        """Stop worker threads cleanly and fail any pending requests."""
        with self.lock:
            self._stop = True
            pending_jobs = list(self.pending)
            self.pending.clear()
            self.pending_s = 0.0
            self.lock.notify_all()
        for j in pending_jobs:
            if not j.request.future.done():
                j.request.future.set_exception(RuntimeError("LiteEngine closed"))
        self._prefill_thread.join(timeout=timeout)
        self._greedy_thread.join(timeout=timeout)

    @torch.no_grad()
    def warm_up(self):
        """Prefill boundary group sizes to lock peak memory before serving."""
        shapes = []
        for g in range(1, self.admit_max + 1):
            seconds = min(self.window_s, self.admit_max_seconds / g)
            wave = torch.randn(int(seconds * SR)).mul_(0.05).numpy()
            self.asr.prefill([wave] * g)
            shapes.append((g, round(seconds, 1)))
        if self.asr.device.type == "cuda":
            torch.cuda.synchronize(self.asr.device)
        return shapes

    def windows(self, n: int):
        """Return ``[(start, end, (keep_from_s, keep_to_s)), ...]`` for ``n`` samples."""
        if n <= 0:
            return []
        win = int(self.window_s * SR)
        hop = int((self.window_s - 2 * self.extra_s) * SR)
        if hop <= 0:
            raise ValueError("window_s must be greater than 2 * extra_s")
        if n <= win:
            return [(0, n, (0.0, math.inf))]
        out, start = [], 0
        while True:
            end = min(start + win, n)
            last = end == n
            keep_from = 0.0 if start == 0 else self.extra_s
            keep_to = math.inf if last else self.window_s - self.extra_s
            out.append((start, end, (keep_from, keep_to)))
            if last:
                return out
            start += hop

    def submit(self, samples: Sequence[float], sample_rate: int = SR) -> Future:
        """Queue one utterance (float32 16 kHz); future resolves to ``(tokens, frames, logps)``."""
        if sample_rate != SR:
            raise ValueError(f"sample rate must be {SR}, got {sample_rate}")
        arr = np.asarray(samples, dtype=np.float32)
        if arr.size == 0:
            fut: Future = Future()
            fut.set_result((np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64), np.empty(0, dtype=np.float32)))
            return fut
        seconds = len(arr) / SR
        if seconds > self.max_seconds:
            self.stats["too_long"] += 1
            raise TooLong(f"{seconds:.1f}s is over the {self.max_seconds:g}s limit")
        cuts = self.windows(len(arr))
        req = Request(windows=len(cuts))
        jobs = [
            Job(arr[s:e], (e - s) / SR, req, i, round(s / SR / FRAME_S), keep)
            for i, (s, e, keep) in enumerate(cuts)
        ]
        with self.lock:
            if self._stop:
                raise RuntimeError("LiteEngine is closed")
            if self.max_pending_s and self.pending_s + seconds > self.max_pending_s:
                self.stats["busy"] += 1
                raise Busy(f"{self.pending_s:.0f}s of audio already waiting")
            self.pending.extend(jobs)
            self.pending_s += sum(j.seconds for j in jobs)
            self.stats["accepted"] += 1
            self.stats["windows"] += len(jobs)
            self.lock.notify_all()
        return req.future

    def _finish(self, job: Job, tokens: np.ndarray, frames: np.ndarray, logps: np.ndarray) -> None:
        req = job.request
        if req.future.done():
            return
        t_s = frames * FRAME_S
        keep = (t_s >= job.keep[0]) & (t_s < job.keep[1])
        req.parts[job.index] = (tokens[keep], frames[keep] + job.offset, logps[keep])
        if len(req.parts) == req.windows:
            parts = [req.parts[i] for i in range(req.windows)]
            req.future.set_result(tuple(np.concatenate([p[k] for p in parts]) for k in range(3)))
            self.stats["done"] += 1
            self.stats["latency_s"] += time.perf_counter() - req.arrival

    def _fail(self, jobs, error: BaseException) -> None:
        for j in jobs:
            if not j.request.future.done():
                j.request.future.set_exception(error)
        with self.lock:
            self.free += len(jobs)
            self.lock.notify_all()

    def _take(self, free: int):
        group, top = [], 0.0
        while self.pending and len(group) < min(free, self.admit_max):
            j = self.pending[0]
            if group and max(top, j.seconds) * (len(group) + 1) > self.admit_max_seconds:
                break
            group.append(self.pending.popleft())
            top = max(top, j.seconds)
            self.pending_s -= j.seconds
        return group

    @torch.no_grad()
    def _prefill_loop(self) -> None:
        while True:
            with self.lock:
                while not self._stop and not (self.pending and self.free):
                    self.lock.wait()
                if self._stop:
                    return
                group = self._take(self.free)
                self.free -= len(group)
            start = time.perf_counter()
            try:
                enc, lens, ready = self.asr.prefill([j.samples for j in group])
            except Exception as e:  # noqa: BLE001
                self._fail(group, e)
                continue
            with self.lock:
                self.ready.append((group, enc, lens, ready))
                self.stats.update(admits=1, admitted=len(group))
                self.stats["admit_s"] += time.perf_counter() - start
                self.lock.notify_all()

    def _admit(self, group, enc: torch.Tensor, lens: torch.Tensor, ready) -> None:
        if ready is not None:
            stream = torch.cuda.current_stream()
            stream.wait_event(ready)
            enc.record_stream(stream)
            lens.record_stream(stream)
        free = [s for s, job in enumerate(self.owner) if job is None][: len(group)]
        slots = torch.tensor(free, dtype=torch.int64, device=self.asr.device)
        t_len = min(self.t_max, int(enc.shape[1]))
        self.enc[slots, :t_len] = enc[:, :t_len]
        self.length[slots] = lens.clamp(max=self.t_max)
        self.t[slots] = 0
        self.n[slots] = 0
        self.ctx[slots] = torch.tensor(START, dtype=torch.int64, device=self.asr.device)
        self.dec[slots] = self.asr.decode(self.ctx[slots])
        self.active[slots] = True
        for s, j in zip(free, group):
            self.owner[s] = j

    def _step(self) -> None:
        a, rows = self.asr, self.rows
        logit = a.join(self.enc[rows, self.t.clamp(max=self.t_max - 1)], self.dec)
        if self.blank_penalty != 0.0:
            logit[:, a.blank] -= self.blank_penalty
        y = logit.argmax(dim=-1)
        live = self.active & (self.t < self.length)
        emit = live & (y != a.blank) & (y != a.unk)
        pos = self.n.clamp(max=self.t_max - 1)
        logp = logit.gather(1, y[:, None]).squeeze(1) - logit.logsumexp(dim=-1)
        self.tokens[rows, pos] = torch.where(emit, y, self.tokens[rows, pos])
        self.frames[rows, pos] = torch.where(emit, self.t, self.frames[rows, pos])
        self.logps[rows, pos] = torch.where(emit, logp, self.logps[rows, pos])
        self.n.add_(emit)
        self.ctx.copy_(torch.where(emit[:, None], torch.stack([self.ctx[:, 1], y], dim=1), self.ctx))
        self.dec.copy_(torch.where(emit[:, None], a.decode(self.ctx), self.dec))
        self.t.add_(live)

    def _steps(self) -> None:
        for _ in range(self.steps):
            self._step()

    @torch.no_grad()
    def _capture(self):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                self._steps()
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self._steps()
        return graph

    def _collect(self) -> None:
        done = (self.active & (self.t >= self.length)).nonzero().squeeze(1)
        done_h = done.tolist()
        if not done_h:
            return
        n, tokens, frames, logps = (x[done].cpu().numpy() for x in (self.n, self.tokens, self.frames, self.logps))
        self.active[done] = False
        for i, s in enumerate(done_h):
            job, self.owner[s] = self.owner[s], None
            self._finish(job, tokens[i, : n[i]], frames[i, : n[i]], logps[i, : n[i]])
        with self.lock:
            self.free += len(done_h)
            self.lock.notify_all()

    @torch.no_grad()
    def _greedy_loop(self) -> None:
        with torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext():
            while True:
                with self.lock:
                    while not self._stop and not self.ready and all(j is None for j in self.owner):
                        self.lock.wait()
                    if self._stop and not self.ready and all(j is None for j in self.owner):
                        return
                    groups = collections.deque(self.ready)
                    self.ready.clear()
                try:
                    while groups:
                        self._admit(*groups[0])
                        groups.popleft()
                    start = time.perf_counter()
                    if self.graph:
                        self.graph.replay()
                    else:
                        self._steps()
                    self._collect()
                    self.stats.update(ticks=1, steps=self.steps)
                    self.stats["step_s"] += time.perf_counter() - start
                except Exception as e:  # noqa: BLE001
                    jobs = [j for j in self.owner if j is not None] + [j for g in groups for j in g[0]]
                    self.owner = [None] * len(self.owner)
                    self.active.zero_()
                    self._fail(jobs, e)

    def health(self) -> Dict:
        with self.lock:
            return dict(
                slots_busy=sum(j is not None for j in self.owner),
                pending_windows=len(self.pending),
                pending_s=self.pending_s,
                ready_groups=len(self.ready),
                clock_s=time.perf_counter(),
                vram_releases=getattr(self.asr, "releases", 0),
                **self.stats,
                config=self.config,
            )
