"""Workstream 3: Paired Bootstrap Resampling (10k iters) & Word-Level McNemar's Exact Tests."""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def load_utterance_stats(path: Path) -> List[Dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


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


def paired_bootstrap_wer(
    base_utts: Sequence[Dict[str, Any]],
    cand_utts: Sequence[Dict[str, Any]],
    metric: str = "overall",
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, float]:
    """Compute vectorized utterance-level paired bootstrap delta (cand - base), 95% CI, and two-sided p-value."""
    b_list, c_list = _align_utts(base_utts, cand_utts)
    n_utt = len(b_list)
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, n_utt, size=(int(n_boot), n_utt))

    if metric == "overall":
        b_err = np.array([u["S"] + u["D"] + u["I"] for u in b_list], dtype=np.float64)
        c_err = np.array([u["S"] + u["D"] + u["I"] for u in c_list], dtype=np.float64)
        b_ref = np.array([u["N"] for u in b_list], dtype=np.float64)
        c_ref = np.array([u["N"] for u in c_list], dtype=np.float64)
        b_obs = 100.0 * b_err.sum() / max(1.0, b_ref.sum())
        c_obs = 100.0 * c_err.sum() / max(1.0, c_ref.sum())
        b_boot = 100.0 * b_err[idx].sum(axis=1) / np.maximum(1.0, b_ref[idx].sum(axis=1))
        c_boot = 100.0 * c_err[idx].sum(axis=1) / np.maximum(1.0, c_ref[idx].sum(axis=1))
        deltas = c_boot - b_boot
        obs_delta = float(c_obs - b_obs)
    elif metric == "cs_en":
        b_err = np.array([u["cs_S"] + u["cs_D"] + u["cs_I"] for u in b_list], dtype=np.float64)
        c_err = np.array([u["cs_S"] + u["cs_D"] + u["cs_I"] for u in c_list], dtype=np.float64)
        b_ref = np.array([u["cs_N"] for u in b_list], dtype=np.float64)
        c_ref = np.array([u["cs_N"] for u in c_list], dtype=np.float64)
        b_obs = 100.0 * b_err.sum() / max(1.0, b_ref.sum())
        c_obs = 100.0 * c_err.sum() / max(1.0, c_ref.sum())
        b_boot = 100.0 * b_err[idx].sum(axis=1) / np.maximum(1.0, b_ref[idx].sum(axis=1))
        c_boot = 100.0 * c_err[idx].sum(axis=1) / np.maximum(1.0, c_ref[idx].sum(axis=1))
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
            mask = np.array(
                [u.get("stratum") == "S_VI_ACCENT" and u.get("region") == reg for u in b_list],
                dtype=bool,
            )
            if not mask.any():
                continue
            active_regs += 1
            b_err_r = np.array(
                [(u["S"] + u["D"] + u["I"]) if m else 0 for u, m in zip(b_list, mask)], dtype=np.float64
            )
            c_err_r = np.array(
                [(u["S"] + u["D"] + u["I"]) if m else 0 for u, m in zip(c_list, mask)], dtype=np.float64
            )
            b_ref_r = np.array([u["N"] if m else 0 for u, m in zip(b_list, mask)], dtype=np.float64)
            c_ref_r = np.array([u["N"] if m else 0 for u, m in zip(c_list, mask)], dtype=np.float64)
            b_obs_regs.append(100.0 * b_err_r.sum() / max(1.0, b_ref_r.sum()))
            c_obs_regs.append(100.0 * c_err_r.sum() / max(1.0, c_ref_r.sum()))
            b_boot_total += 100.0 * b_err_r[idx].sum(axis=1) / np.maximum(1.0, b_ref_r[idx].sum(axis=1))
            c_boot_total += 100.0 * c_err_r[idx].sum(axis=1) / np.maximum(1.0, c_ref_r[idx].sum(axis=1))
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
    }


def mcnemar_exact_cs_words(
    base_utts: Sequence[Dict[str, Any]],
    cand_utts: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Word-level McNemar exact test on matched CS-EN ground-truth word correctness booleans."""
    b_list, c_list = _align_utts(base_utts, cand_utts)
    n_01 = 0  # base wrong, cand right (fixed)
    n_10 = 0  # base right, cand wrong (broken)
    total_cs = 0
    for bu, cu in zip(b_list, c_list):
        b_bools = bu.get("per_cs_word_correct_bools", [])
        c_bools = cu.get("per_cs_word_correct_bools", [])
        if len(b_bools) != len(c_bools):
            raise ValueError(
                f"CS word count mismatch for {bu['utt_id']}: {len(b_bools)} vs {len(c_bools)}"
            )
        for bb, cb in zip(b_bools, c_bools):
            total_cs += 1
            if not bb and cb:
                n_01 += 1
            elif bb and not cb:
                n_10 += 1

    discordant = n_01 + n_10
    p_val = float(binomtest(n_01, discordant, 0.5, alternative="two-sided").pvalue) if discordant > 0 else 1.0
    return {
        "n_01_fixed": int(n_01),
        "n_10_broken": int(n_10),
        "n_discordant": int(discordant),
        "n_total_cs_words": int(total_cs),
        "p_value": p_val,
    }


def compare_pair(
    base_utts: Sequence[Dict[str, Any]],
    cand_utts: Sequence[Dict[str, Any]],
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    return {
        "overall": paired_bootstrap_wer(base_utts, cand_utts, metric="overall", n_boot=n_boot, seed=seed),
        "cs_en": paired_bootstrap_wer(base_utts, cand_utts, metric="cs_en", n_boot=n_boot, seed=seed),
        "vi_macro": paired_bootstrap_wer(base_utts, cand_utts, metric="vi_macro", n_boot=n_boot, seed=seed),
        "mcnemar_cs": mcnemar_exact_cs_words(base_utts, cand_utts),
    }


def run_model_stats(
    utt_dir: Path,
    output_path: Path,
    comparisons: Sequence[Tuple[str, str, str]],
    n_boot: int = 10000,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Run all specified `(name, base_slug, cand_slug)` comparisons from saved per-utterance JSONLs."""
    cache: Dict[str, List[Dict[str, Any]]] = {}

    def _get(slug: str) -> Optional[List[Dict[str, Any]]]:
        if slug not in cache:
            p = utt_dir / f"{slug}.jsonl"
            if not p.is_file():
                return None
            cache[slug] = load_utterance_stats(p)
        return cache[slug]

    results: Dict[str, Any] = {}
    for label, base_slug, cand_slug in comparisons:
        b_utts = _get(base_slug)
        c_utts = _get(cand_slug)
        if b_utts is None or c_utts is None:
            continue
        results[label] = {
            "base_slug": base_slug,
            "cand_slug": cand_slug,
            **compare_pair(b_utts, c_utts, n_boot=n_boot, seed=seed),
        }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-jsonl", type=Path, required=True)
    parser.add_argument("--cand-jsonl", type=Path, required=True)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    res = compare_pair(
        load_utterance_stats(args.base_jsonl),
        load_utterance_stats(args.cand_jsonl),
        n_boot=args.n_boot,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
