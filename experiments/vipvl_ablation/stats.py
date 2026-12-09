"""Speaker-clustered paired bootstrap resampling (10,000 resamples) for ViP-VL ablation."""

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def _align_utts(
    base_utts: Sequence[Dict[str, Any]],
    cand_utts: Sequence[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    cand_map = {u["utt_id"]: u for u in cand_utts}
    b_list: List[Dict[str, Any]] = []
    c_list: List[Dict[str, Any]] = []
    for bu in base_utts:
        uid = bu["utt_id"]
        if uid not in cand_map:
            raise KeyError(f"Missing utt_id {uid} in candidate utterance stats")
        b_list.append(bu)
        c_list.append(cand_map[uid])
    return b_list, c_list


def _cluster_key(u: Dict[str, Any]) -> str:
    return str(u.get("speaker_cluster") or u.get("speaker") or u["utt_id"])


def speaker_clustered_paired_bootstrap(
    base_utts: Sequence[Dict[str, Any]],
    cand_utts: Sequence[Dict[str, Any]],
    metric: str = "overall",
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Compute speaker-clustered paired bootstrap delta (cand - base), 95% CI, and two-sided p-value."""
    b_list, c_list = _align_utts(base_utts, cand_utts)
    clusters: Dict[str, List[int]] = {}
    for idx, bu in enumerate(b_list):
        clusters.setdefault(_cluster_key(bu), []).append(idx)

    spk_keys = sorted(clusters.keys())
    n_spk = len(spk_keys)
    rng = np.random.default_rng(int(seed))
    boot_spk_idx = rng.integers(0, n_spk, size=(int(n_boot), n_spk))

    if metric == "overall":
        b_err_c = np.array(
            [sum(b_list[i]["S"] + b_list[i]["D"] + b_list[i]["I"] for i in clusters[s]) for s in spk_keys],
            dtype=np.float64,
        )
        c_err_c = np.array(
            [sum(c_list[i]["S"] + c_list[i]["D"] + c_list[i]["I"] for i in clusters[s]) for s in spk_keys],
            dtype=np.float64,
        )
        b_ref_c = np.array([sum(b_list[i]["N"] for i in clusters[s]) for s in spk_keys], dtype=np.float64)
        c_ref_c = np.array([sum(c_list[i]["N"] for i in clusters[s]) for s in spk_keys], dtype=np.float64)

        b_obs = 100.0 * b_err_c.sum() / max(1.0, b_ref_c.sum())
        c_obs = 100.0 * c_err_c.sum() / max(1.0, c_ref_c.sum())
        b_boot = 100.0 * b_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, b_ref_c[boot_spk_idx].sum(axis=1))
        c_boot = 100.0 * c_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, c_ref_c[boot_spk_idx].sum(axis=1))
        deltas = c_boot - b_boot
        obs_delta = float(c_obs - b_obs)
    elif metric == "cs_en":
        b_err_c = np.array(
            [sum(b_list[i]["cs_S"] + b_list[i]["cs_D"] + b_list[i]["cs_I"] for i in clusters[s]) for s in spk_keys],
            dtype=np.float64,
        )
        c_err_c = np.array(
            [sum(c_list[i]["cs_S"] + c_list[i]["cs_D"] + c_list[i]["cs_I"] for i in clusters[s]) for s in spk_keys],
            dtype=np.float64,
        )
        b_ref_c = np.array([sum(b_list[i]["cs_N"] for i in clusters[s]) for s in spk_keys], dtype=np.float64)
        c_ref_c = np.array([sum(c_list[i]["cs_N"] for i in clusters[s]) for s in spk_keys], dtype=np.float64)

        b_obs = 100.0 * b_err_c.sum() / max(1.0, b_ref_c.sum())
        c_obs = 100.0 * c_err_c.sum() / max(1.0, c_ref_c.sum())
        b_boot = 100.0 * b_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, b_ref_c[boot_spk_idx].sum(axis=1))
        c_boot = 100.0 * c_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, c_ref_c[boot_spk_idx].sum(axis=1))
        deltas = c_boot - b_boot
        obs_delta = float(c_obs - b_obs)
    elif metric == "vi_mono":
        b_err_c = np.array(
            [
                sum(
                    (b_list[i]["S"] + b_list[i]["D"] + b_list[i]["I"])
                    for i in clusters[s]
                    if b_list[i].get("stratum") == "S_VI_ACCENT"
                )
                for s in spk_keys
            ],
            dtype=np.float64,
        )
        c_err_c = np.array(
            [
                sum(
                    (c_list[i]["S"] + c_list[i]["D"] + c_list[i]["I"])
                    for i in clusters[s]
                    if c_list[i].get("stratum") == "S_VI_ACCENT"
                )
                for s in spk_keys
            ],
            dtype=np.float64,
        )
        b_ref_c = np.array(
            [sum(b_list[i]["N"] for i in clusters[s] if b_list[i].get("stratum") == "S_VI_ACCENT") for s in spk_keys],
            dtype=np.float64,
        )
        c_ref_c = np.array(
            [sum(c_list[i]["N"] for i in clusters[s] if c_list[i].get("stratum") == "S_VI_ACCENT") for s in spk_keys],
            dtype=np.float64,
        )

        b_obs = 100.0 * b_err_c.sum() / max(1.0, b_ref_c.sum())
        c_obs = 100.0 * c_err_c.sum() / max(1.0, c_ref_c.sum())
        b_boot = 100.0 * b_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, b_ref_c[boot_spk_idx].sum(axis=1))
        c_boot = 100.0 * c_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, c_ref_c[boot_spk_idx].sum(axis=1))
        deltas = c_boot - b_boot
        obs_delta = float(c_obs - b_obs)
    elif metric == "vi_macro":
        regions = ("North", "Central", "South")
        b_boot_total = np.zeros(int(n_boot), dtype=np.float64)
        c_boot_total = np.zeros(int(n_boot), dtype=np.float64)
        b_obs_regs: List[float] = []
        c_obs_regs: List[float] = []
        active_regs = 0
        for reg in regions:
            has_reg = any(
                b_list[i].get("stratum") == "S_VI_ACCENT" and b_list[i].get("region") == reg
                for i in range(len(b_list))
            )
            if not has_reg:
                continue
            active_regs += 1
            b_err_c = np.array(
                [
                    sum(
                        (b_list[i]["S"] + b_list[i]["D"] + b_list[i]["I"])
                        for i in clusters[s]
                        if b_list[i].get("stratum") == "S_VI_ACCENT" and b_list[i].get("region") == reg
                    )
                    for s in spk_keys
                ],
                dtype=np.float64,
            )
            c_err_c = np.array(
                [
                    sum(
                        (c_list[i]["S"] + c_list[i]["D"] + c_list[i]["I"])
                        for i in clusters[s]
                        if c_list[i].get("stratum") == "S_VI_ACCENT" and c_list[i].get("region") == reg
                    )
                    for s in spk_keys
                ],
                dtype=np.float64,
            )
            b_ref_c = np.array(
                [
                    sum(
                        b_list[i]["N"]
                        for i in clusters[s]
                        if b_list[i].get("stratum") == "S_VI_ACCENT" and b_list[i].get("region") == reg
                    )
                    for s in spk_keys
                ],
                dtype=np.float64,
            )
            c_ref_c = np.array(
                [
                    sum(
                        c_list[i]["N"]
                        for i in clusters[s]
                        if c_list[i].get("stratum") == "S_VI_ACCENT" and c_list[i].get("region") == reg
                    )
                    for s in spk_keys
                ],
                dtype=np.float64,
            )
            b_obs_regs.append(100.0 * b_err_c.sum() / max(1.0, b_ref_c.sum()))
            c_obs_regs.append(100.0 * c_err_c.sum() / max(1.0, c_ref_c.sum()))
            b_boot_total += 100.0 * b_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, b_ref_c[boot_spk_idx].sum(axis=1))
            c_boot_total += 100.0 * c_err_c[boot_spk_idx].sum(axis=1) / np.maximum(1.0, c_ref_c[boot_spk_idx].sum(axis=1))
        denom = float(max(1, active_regs))
        deltas = (c_boot_total - b_boot_total) / denom
        obs_delta = float((sum(c_obs_regs) - sum(b_obs_regs)) / denom)
    else:
        raise ValueError(f"Unsupported metric: {metric}")

    ci_low, ci_high = np.percentile(deltas, [2.5, 97.5])
    if np.all(deltas == 0.0):
        p_val = 1.0
    else:
        pos_frac = float(np.mean(deltas >= 0.0))
        neg_frac = float(np.mean(deltas <= 0.0))
        p_val = min(1.0, 2.0 * min(pos_frac, neg_frac))
    return {
        "delta_mean": round(obs_delta, 4),
        "boot_mean": round(float(np.mean(deltas)), 4),
        "ci_low": round(float(ci_low), 4),
        "ci_high": round(float(ci_high), 4),
        "p_value": float(p_val),
        "n_speakers": int(n_spk),
        "n_boot": int(n_boot),
    }


def compare_pair_clustered(
    base_utts: Sequence[Dict[str, Any]],
    cand_utts: Sequence[Dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    return {
        "overall": speaker_clustered_paired_bootstrap(base_utts, cand_utts, "overall", n_boot=n_boot, seed=seed),
        "vi_macro": speaker_clustered_paired_bootstrap(base_utts, cand_utts, "vi_macro", n_boot=n_boot, seed=seed),
        "vi_mono": speaker_clustered_paired_bootstrap(base_utts, cand_utts, "vi_mono", n_boot=n_boot, seed=seed),
        "cs_en": speaker_clustered_paired_bootstrap(base_utts, cand_utts, "cs_en", n_boot=n_boot, seed=seed),
    }
