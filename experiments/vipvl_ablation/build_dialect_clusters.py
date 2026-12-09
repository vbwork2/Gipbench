"""Method 2 (M2): Strict Anti-Leakage Dialect Clustering on Offline ViP-VL Embeddings.

Fits StandardScaler + SVD PCA + K-Means++ STRICTLY on the `train` split only.
Projects `probing` and `held-out test` embeddings onto frozen training centroids strictly
for post-hoc sub-dialect error auditing.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _kmeans_plus_plus(
    x: np.ndarray,
    n_clusters: int,
    seed: int = 42,
    n_init: int = 10,
    max_iter: int = 100,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Deterministic NumPy K-Means++ returning (centroids, labels, inertia)."""
    n_samples, dim = x.shape
    k = min(int(n_clusters), n_samples)
    if k <= 0:
        raise ValueError("Cannot fit K-Means with 0 clusters or 0 samples")
    if k == 1:
        centroid = x.mean(axis=0, keepdims=True)
        labels = np.zeros(n_samples, dtype=np.int64)
        inertia = float(((x - centroid) ** 2).sum())
        return centroid.astype(np.float32), labels, inertia

    rng = np.random.default_rng(int(seed))
    best_inertia = float("inf")
    best_centroids = None
    best_labels = None

    for _ in range(max(1, int(n_init))):
        centers = np.empty((k, dim), dtype=np.float64)
        first_idx = int(rng.integers(0, n_samples))
        centers[0] = x[first_idx]
        min_d2 = np.sum((x - centers[0]) ** 2, axis=1)

        for c_idx in range(1, k):
            total_d2 = float(min_d2.sum())
            if total_d2 <= 1e-12:
                pick = int(rng.integers(0, n_samples))
            else:
                probs = min_d2 / total_d2
                pick = int(rng.choice(n_samples, p=probs))
            centers[c_idx] = x[pick]
            d2_new = np.sum((x - centers[c_idx]) ** 2, axis=1)
            min_d2 = np.minimum(min_d2, d2_new)

        labels = np.zeros(n_samples, dtype=np.int64)
        for _it in range(max_iter):
            # (N, K) squared Euclidean distances
            dists = (
                np.sum(x ** 2, axis=1, keepdims=True)
                + np.sum(centers ** 2, axis=1)[None, :]
                - 2.0 * (x @ centers.T)
            )
            new_labels = np.argmin(dists, axis=1)
            if np.array_equal(new_labels, labels) and _it > 0:
                break
            labels = new_labels
            for c_idx in range(k):
                members = x[labels == c_idx]
                if len(members) > 0:
                    centers[c_idx] = members.mean(axis=0)
                else:
                    # Re-seed empty cluster to farthest sample.
                    dists_cur = np.sum((x - centers[labels]) ** 2, axis=1)
                    centers[c_idx] = x[int(np.argmax(dists_cur))]

        inertia = float(np.sum((x - centers[labels]) ** 2))
        if inertia < best_inertia:
            best_inertia = inertia
            best_centroids = centers.copy()
            best_labels = labels.copy()

    assert best_centroids is not None and best_labels is not None
    return best_centroids.astype(np.float32), best_labels, best_inertia


class DialectClusterModel:
    """Training-only fitted StandardScaler -> PCA -> K-Means dialect clusterer."""

    def __init__(
        self,
        pca_dim: int = 64,
        mode: str = "per_region",
        clusters_per_region: int = 3,
        num_clusters: int = 9,
        seed: int = 42,
    ) -> None:
        if mode not in ("per_region", "global"):
            raise ValueError(f"Unsupported clustering mode: {mode}")
        self.pca_dim = int(pca_dim)
        self.mode = mode
        self.clusters_per_region = int(clusters_per_region)
        self.num_clusters = int(num_clusters)
        self.seed = int(seed)

        self.scaler_mean: Optional[np.ndarray] = None
        self.scaler_std: Optional[np.ndarray] = None
        self.pca_mean: Optional[np.ndarray] = None
        self.pca_components: Optional[np.ndarray] = None
        self.centroids: Optional[np.ndarray] = None
        self.cluster_names: List[str] = []
        self.cluster_regions: List[str] = []
        self.fitted_train_ids: Set[str] = set()
        self.train_ids_sha256: str = ""

    def fit(
        self,
        train_ids: Sequence[str],
        train_embs: np.ndarray,
        train_regions: Optional[Sequence[str]] = None,
        forbidden_ids: Optional[Set[str]] = None,
    ) -> "DialectClusterModel":
        ids_list = [str(u) for u in train_ids]
        if forbidden_ids:
            overlap = set(ids_list) & set(forbidden_ids)
            if overlap:
                raise AssertionError(
                    f"Anti-leakage violation: {len(overlap)} non-train IDs passed into fit(): {sorted(overlap)[:5]}"
                )
        if train_embs.ndim != 2 or train_embs.shape[0] != len(ids_list):
            raise ValueError(f"Shape mismatch: embs={train_embs.shape}, ids={len(ids_list)}")

        x = train_embs.astype(np.float64, copy=False)
        self.scaler_mean = x.mean(axis=0)
        self.scaler_std = np.maximum(x.std(axis=0), 1e-6)
        x_norm = (x - self.scaler_mean) / self.scaler_std

        self.pca_mean = x_norm.mean(axis=0)
        x_centered = x_norm - self.pca_mean
        eff_pca_dim = min(self.pca_dim, x_centered.shape[0] - 1, x_centered.shape[1])
        eff_pca_dim = max(1, eff_pca_dim)
        _, _, vt = np.linalg.svd(x_centered, full_matrices=False)
        self.pca_components = vt[:eff_pca_dim].astype(np.float64)
        z = x_centered @ self.pca_components.T  # (N, eff_pca_dim)

        regions = list(train_regions) if train_regions is not None else ["unk"] * len(ids_list)
        if self.mode == "per_region":
            centroids_list: List[np.ndarray] = []
            names_list: List[str] = []
            creg_list: List[str] = []
            for reg in ("North", "Central", "South"):
                idx = [i for i, r in enumerate(regions) if r == reg]
                if not idx:
                    continue
                k_reg = min(self.clusters_per_region, len(idx))
                c_reg, _, _ = _kmeans_plus_plus(
                    z[idx], n_clusters=k_reg, seed=self.seed + len(centroids_list)
                )
                for j in range(k_reg):
                    centroids_list.append(c_reg[j])
                    names_list.append(f"{reg}_{j}")
                    creg_list.append(reg)
            if not centroids_list:
                # Fallback if no regional labels present
                c_all, _, _ = _kmeans_plus_plus(z, n_clusters=self.num_clusters, seed=self.seed)
                self.centroids = c_all
                self.cluster_names = [f"Cluster_{j}" for j in range(c_all.shape[0])]
                self.cluster_regions = ["unk"] * c_all.shape[0]
            else:
                self.centroids = np.stack(centroids_list, axis=0).astype(np.float32)
                self.cluster_names = names_list
                self.cluster_regions = creg_list
        else:
            c_all, _, _ = _kmeans_plus_plus(z, n_clusters=self.num_clusters, seed=self.seed)
            self.centroids = c_all
            self.cluster_names = [f"Cluster_{j}" for j in range(c_all.shape[0])]
            self.cluster_regions = ["unk"] * c_all.shape[0]

        self.fitted_train_ids = set(ids_list)
        self.train_ids_sha256 = hashlib.sha256("\n".join(sorted(ids_list)).encode("utf-8")).hexdigest()
        return self

    def transform(self, embs: np.ndarray) -> np.ndarray:
        assert self.scaler_mean is not None and self.scaler_std is not None
        assert self.pca_mean is not None and self.pca_components is not None
        x_norm = (embs.astype(np.float64) - self.scaler_mean) / self.scaler_std
        return ((x_norm - self.pca_mean) @ self.pca_components.T).astype(np.float32)

    def predict(self, embs: np.ndarray, regions: Optional[Sequence[str]] = None) -> np.ndarray:
        assert self.centroids is not None
        z = self.transform(embs).astype(np.float64)
        cents = self.centroids.astype(np.float64)
        dists = (
            np.sum(z ** 2, axis=1, keepdims=True)
            + np.sum(cents ** 2, axis=1)[None, :]
            - 2.0 * (z @ cents.T)
        )
        if self.mode == "per_region" and regions is not None:
            labels = np.empty(len(z), dtype=np.int64)
            reg_to_cidx: Dict[str, List[int]] = {}
            for c_i, r_name in enumerate(self.cluster_regions):
                reg_to_cidx.setdefault(r_name, []).append(c_i)
            for i, reg in enumerate(regions):
                allowed = reg_to_cidx.get(reg)
                if allowed:
                    best_local = int(np.argmin(dists[i, allowed]))
                    labels[i] = allowed[best_local]
                else:
                    labels[i] = int(np.argmin(dists[i]))
            return labels
        return np.argmin(dists, axis=1).astype(np.int64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            str(path),
            scaler_mean=self.scaler_mean,
            scaler_std=self.scaler_std,
            pca_mean=self.pca_mean,
            pca_components=self.pca_components,
            centroids=self.centroids,
            meta=np.array(
                [
                    json.dumps(
                        {
                            "pca_dim": self.pca_dim,
                            "mode": self.mode,
                            "clusters_per_region": self.clusters_per_region,
                            "num_clusters": self.num_clusters,
                            "seed": self.seed,
                            "cluster_names": self.cluster_names,
                            "cluster_regions": self.cluster_regions,
                            "train_ids_sha256": self.train_ids_sha256,
                            "n_train_ids": len(self.fitted_train_ids),
                        }
                    )
                ]
            ),
        )

    @classmethod
    def load(cls, path: Path) -> "DialectClusterModel":
        data = np.load(str(path), allow_pickle=False)
        meta = json.loads(str(data["meta"][0]))
        obj = cls(
            pca_dim=meta["pca_dim"],
            mode=meta["mode"],
            clusters_per_region=meta["clusters_per_region"],
            num_clusters=meta["num_clusters"],
            seed=meta["seed"],
        )
        obj.scaler_mean = data["scaler_mean"]
        obj.scaler_std = data["scaler_std"]
        obj.pca_mean = data["pca_mean"]
        obj.pca_components = data["pca_components"]
        obj.centroids = data["centroids"]
        obj.cluster_names = meta["cluster_names"]
        obj.cluster_regions = meta["cluster_regions"]
        obj.train_ids_sha256 = meta["train_ids_sha256"]
        return obj


def _load_parquet_embeddings(path: Path) -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_parquet(path)
    emb_cols = [c for c in df.columns if c.startswith("emb_")]
    emb_cols.sort(key=lambda c: int(c.split("_")[1]))
    embs = df[emb_cols].to_numpy(dtype=np.float32)
    return df, embs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emb-dir", type=Path, default=REPO_ROOT / "outputs/vipvl_ablation/embeddings")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs/vipvl_ablation/clusters")
    parser.add_argument("--mode", choices=["per_region", "global"], default="per_region")
    parser.add_argument("--clusters-per-region", type=int, default=3)
    parser.add_argument("--num-clusters", type=int, default=9)
    parser.add_argument("--pca-dim", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--vi-only-fit", action="store_true", default=True)
    args = parser.parse_args()

    train_df, train_embs = _load_parquet_embeddings(args.emb_dir / "train.parquet")
    probe_path = args.emb_dir / "probing.parquet"
    test_path = args.emb_dir / "test.parquet"

    eval_ids: Set[str] = set()
    eval_spks: Set[str] = set()
    for p in (probe_path, test_path):
        if p.is_file():
            edf = pd.read_parquet(p)
            eval_ids.update(edf["utterance_id"].astype(str).tolist())
            eval_spks.update(edf["speaker"].astype(str).tolist())

    train_ids_all = train_df["utterance_id"].astype(str).tolist()
    train_spks_all = set(train_df["speaker"].astype(str).tolist())
    assert len(set(train_ids_all) & eval_ids) == 0, "Utterance ID leakage between train and eval splits!"
    assert len(train_spks_all & eval_spks) == 0, "Speaker leakage between train and eval splits!"

    # Fit strictly on train split (by default on S_VI_ACCENT utterances so clusters capture Vietnamese dialects cleanly).
    if args.vi_only_fit and "stratum" in train_df.columns and (train_df["stratum"] == "S_VI_ACCENT").any():
        fit_mask = (train_df["stratum"] == "S_VI_ACCENT").to_numpy()
    else:
        fit_mask = np.ones(len(train_df), dtype=bool)

    fit_df = train_df.loc[fit_mask]
    fit_embs = train_embs[fit_mask]
    model = DialectClusterModel(
        pca_dim=args.pca_dim,
        mode=args.mode,
        clusters_per_region=args.clusters_per_region,
        num_clusters=args.num_clusters,
        seed=args.seed,
    )
    model.fit(
        train_ids=fit_df["utterance_id"].astype(str).tolist(),
        train_embs=fit_embs,
        train_regions=fit_df["region"].astype(str).tolist(),
        forbidden_ids=eval_ids,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "dialect_cluster_model.npz"
    model.save(model_path)

    split_summaries: Dict[str, Any] = {}
    for split_name in ("train", "probing", "test"):
        pq_path = args.emb_dir / f"{split_name}.parquet"
        if not pq_path.is_file():
            continue
        sdf, sembs = _load_parquet_embeddings(pq_path)
        preds = model.predict(sembs, regions=sdf["region"].astype(str).tolist())
        assignments: Dict[str, Dict[str, Any]] = {}
        counts_by_cluster: Dict[str, int] = {n: 0 for n in model.cluster_names}
        vi_counts_by_cluster: Dict[str, int] = {n: 0 for n in model.cluster_names}

        for i, row in sdf.iterrows():
            cid = int(preds[i])
            cname = model.cluster_names[cid]
            uid = str(row["utterance_id"])
            stratum = str(row["stratum"])
            assignments[uid] = {
                "cluster_id": cid,
                "cluster_name": cname,
                "stratum": stratum,
                "region": str(row["region"]),
            }
            counts_by_cluster[cname] += 1
            if stratum == "S_VI_ACCENT":
                vi_counts_by_cluster[cname] += 1

        assign_path = args.out_dir / f"cluster_assignments_{split_name}.json"
        assign_path.write_text(json.dumps(assignments, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        split_summaries[split_name] = {
            "num_utts": len(sdf),
            "all_counts": counts_by_cluster,
            "vi_mono_counts": vi_counts_by_cluster,
        }

    summary = {
        "mode": args.mode,
        "pca_dim": args.pca_dim,
        "num_clusters": len(model.cluster_names),
        "cluster_names": model.cluster_names,
        "train_fit_utts": int(fit_mask.sum()),
        "train_ids_sha256": model.train_ids_sha256,
        "anti_leakage_verified": True,
        "splits": split_summaries,
    }
    (args.out_dir / "cluster_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
