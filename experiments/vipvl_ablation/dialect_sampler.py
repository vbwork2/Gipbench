"""Method 2 (M2): Dialect-Stratified Balanced Batch Sampler (DialectBalancedSampler)."""

import json
import math
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def load_cluster_assignments(path: Path) -> Dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    out: Dict[str, int] = {}
    for uid, val in data.items():
        if isinstance(val, dict):
            out[str(uid)] = int(val["cluster_id"])
        else:
            out[str(uid)] = int(val)
    return out


class DialectBalancedSampler:
    """Stratifies VI_MONO utterances across ViP-VL sub-dialect clusters via p(c) ~ N_c^{-gamma}.

    Preserves the exact dataset ratio between VI_MONO (`S_VI_ACCENT`) and Code-Switching
    (`S_CS_MIX` + `S_EN_VI_ACCENT`) utterances across the epoch and within mini-batches,
    while bucketing by duration to stay memory-safe on 4 GB VRAM.
    """

    def __init__(
        self,
        train_rows: Sequence[Dict[str, Any]],
        cluster_map: Dict[str, int],
        batch_size: int = 4,
        gamma: float = 0.5,
        seed: int = 42,
    ) -> None:
        self.train_rows = list(train_rows)
        self.cluster_map = dict(cluster_map)
        self.batch_size = int(batch_size)
        self.gamma = float(gamma)
        self.seed = int(seed)

        self.vi_rows: List[Dict[str, Any]] = [
            r for r in self.train_rows if r.get("stratum") == "S_VI_ACCENT"
        ]
        self.cs_rows: List[Dict[str, Any]] = [
            r for r in self.train_rows if r.get("stratum") != "S_VI_ACCENT"
        ]
        if not self.vi_rows:
            raise ValueError("DialectBalancedSampler requires at least 1 S_VI_ACCENT row")

        self.by_cluster: Dict[int, List[Dict[str, Any]]] = {}
        for r in self.vi_rows:
            cid = int(self.cluster_map.get(r["id"], 0))
            self.by_cluster.setdefault(cid, []).append(r)

        self.cluster_ids = sorted(self.by_cluster.keys())
        counts = np.array([len(self.by_cluster[c]) for c in self.cluster_ids], dtype=np.float64)
        weights = np.power(np.maximum(counts, 1.0), -self.gamma)
        self.cluster_probs = weights / weights.sum()
        self.cluster_counts = {c: len(self.by_cluster[c]) for c in self.cluster_ids}

    def sampling_probabilities(self) -> Dict[int, float]:
        return {int(c): float(p) for c, p in zip(self.cluster_ids, self.cluster_probs)}

    def sample_epoch_items(self, epoch: int) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Return (sampled_vi_rows, cs_rows) preserving exact VI_MONO vs CS corpus counts."""
        rng = np.random.default_rng(self.seed + int(epoch) * 1009)
        n_vi = len(self.vi_rows)
        # Multinomial allocation across clusters followed by uniform sampling within each cluster.
        chosen_clusters = rng.choice(len(self.cluster_ids), size=n_vi, replace=True, p=self.cluster_probs)
        sampled_vi: List[Dict[str, Any]] = []
        for c_local_idx in chosen_clusters:
            cid = self.cluster_ids[int(c_local_idx)]
            pool = self.by_cluster[cid]
            pick = pool[int(rng.integers(0, len(pool)))]
            sampled_vi.append(pick)
        return sampled_vi, list(self.cs_rows)

    def sample_epoch_batches(self, epoch: int) -> List[List[Dict[str, Any]]]:
        """Build duration-bucketed mini-batches preserving VI/CS ratio and dialect balance."""
        py_rng = random.Random(self.seed + int(epoch) * 1009 + 17)
        sampled_vi, cs_items = self.sample_epoch_items(epoch)

        # Sort each stream by duration + small jitter to keep batch padding compact.
        vi_sorted = sorted(sampled_vi, key=lambda x: float(x.get("duration", 4.0)) + py_rng.uniform(-0.8, 0.8))
        cs_sorted = sorted(cs_items, key=lambda x: float(x.get("duration", 4.0)) + py_rng.uniform(-0.8, 0.8))

        total = len(vi_sorted) + len(cs_sorted)
        n_batches = max(1, math.ceil(total / self.batch_size))
        vi_ratio = len(vi_sorted) / max(1, total)

        batches: List[List[Dict[str, Any]]] = []
        vi_pos = 0
        cs_pos = 0
        for b_idx in range(n_batches):
            rem_vi = len(vi_sorted) - vi_pos
            rem_cs = len(cs_sorted) - cs_pos
            rem_total = rem_vi + rem_cs
            if rem_total <= 0:
                break
            cur_bs = min(self.batch_size, rem_total)
            # Target proportional VI count per batch, rounding cleanly without exhausting either pool early.
            ideal_vi = round(cur_bs * vi_ratio)
            take_vi = min(rem_vi, max(0, ideal_vi))
            take_cs = min(rem_cs, cur_bs - take_vi)
            if take_vi + take_cs < cur_bs:
                extra_vi = min(rem_vi - take_vi, cur_bs - (take_vi + take_cs))
                take_vi += extra_vi
                extra_cs = min(rem_cs - take_cs, cur_bs - (take_vi + take_cs))
                take_cs += extra_cs

            batch = vi_sorted[vi_pos : vi_pos + take_vi] + cs_sorted[cs_pos : cs_pos + take_cs]
            vi_pos += take_vi
            cs_pos += take_cs
            py_rng.shuffle(batch)
            batches.append(batch)

        py_rng.shuffle(batches)
        return batches
