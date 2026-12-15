"""Pack a minimal, self-contained tarball for running the ViP-VL ablation on Google Colab.

Includes code, configs, Icefall upstream, vietnote78 & gipformer15 backbones, fixed
disjoint splits, precomputed M2 dialect clusters, all 1,730 unique referenced audio files,
and lightweight completed run outputs (JSON/JSONL only, excluding *.pt checkpoints) so
Colab `--resume` automatically skips locally completed seeds.
"""

import argparse
import json
from pathlib import Path
import sys
import tarfile
from typing import List, Set, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

LIGHTWEIGHT_SEED_FILES: Tuple[str, ...] = (
    "eval_metrics.json",
    "train_log.json",
    "test_utts_offline.jsonl",
    "test_utts_streaming.jsonl",
)


def _should_skip_rel(rel: Path) -> bool:
    parts = set(rel.parts)
    if ".git" in parts or "__pycache__" in parts or ".pytest_cache" in parts:
        return True
    if rel.suffix in (".pyc", ".pyo", ".lock"):
        return True
    return False


def _add_path(items: Set[Path], rel_path: Path) -> None:
    full = REPO_ROOT / rel_path
    if not full.exists():
        raise FileNotFoundError(f"Required bundle path missing: {full}")
    if full.is_dir():
        for p in sorted(full.rglob("*")):
            if p.is_file():
                rel = p.relative_to(REPO_ROOT)
                if not _should_skip_rel(rel):
                    items.add(rel)
    else:
        if not _should_skip_rel(rel_path):
            items.add(rel_path)


def collect_bundle_paths() -> Tuple[List[Path], List[str]]:
    items: Set[Path] = set()

    # 1. Core Python code, configs, tests, and upstream Icefall
    fixed_paths = [
        Path("experiments/vipvl_ablation"),
        Path("models/__init__.py"),
        Path("models/backbone_loader.py"),
        Path("models/deep_joiner.py"),
        Path("models/vietnote_loader.py"),
        Path("probing"),
        Path("configs/deepjoiner_experiment.yaml"),
        Path("configs/model_audit_vietnote78.json"),
        Path("configs/model_audit_gipformer15.json"),
        Path("tests/test_vipvl_ablation.py"),
        Path("scripts/run_vipvl_ablation.sh"),
        Path("scripts/pack_vipvl_colab_bundle.py"),
        Path("models/vietnote78/upstream/icefall"),
        # 2. Pretrained backbones + tokenizers
        Path("models/vietnote78/pytorch/pretrained.pt"),
        Path("models/vietnote78/bpe.model"),
        Path("models/gip15/model.pt"),
        Path("models/gip15/bpe.model"),
        # 3. Disjoint splits & precomputed M2 clusters
        Path("exp/deepjoiner/splits"),
        Path("outputs/vipvl_ablation/clusters"),
    ]
    if (REPO_ROOT / "experiments/__init__.py").is_file():
        fixed_paths.append(Path("experiments/__init__.py"))

    for rp in fixed_paths:
        _add_path(items, rp)

    # Optional test helper manifest + first wav for pytest sanity check
    cs_manifest = REPO_ROOT / "data/benchmarks/code_switch_v1_1/manifest.jsonl"
    if cs_manifest.is_file():
        _add_path(items, Path("data/benchmarks/code_switch_v1_1/manifest.jsonl"))
        first_line = next((l for l in cs_manifest.read_text(encoding="utf-8").splitlines() if l.strip()), None)
        if first_line:
            first_row = json.loads(first_line)
            sample_rel = Path("data/benchmarks/code_switch_v1_1") / first_row["audio"]
            if (REPO_ROOT / sample_rel).is_file():
                _add_path(items, sample_rel)

    # 4. All unique audio files referenced across train / probing / test splits
    splits_dir = REPO_ROOT / "exp/deepjoiner/splits"
    missing_audio: List[str] = []
    for sp_name in ("train", "probing", "test"):
        sp_file = splits_dir / f"{sp_name}.jsonl"
        for line in sp_file.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            rel_audio = Path(row["audio"])
            full_audio = REPO_ROOT / rel_audio
            if not full_audio.is_file():
                missing_audio.append(str(rel_audio))
            else:
                items.add(rel_audio)

    if missing_audio:
        raise FileNotFoundError(
            f"{len(missing_audio)} audio files referenced in splits are missing! First 5: {missing_audio[:5]}"
        )

    # 5. Lightweight completed run outputs (JSON/JSONL only, excluding *.pt checkpoints)
    completed_runs: List[str] = []
    runs_dir = REPO_ROOT / "outputs/vipvl_ablation/runs"
    if runs_dir.is_dir():
        for fname in LIGHTWEIGHT_SEED_FILES:
            for fpath in sorted(runs_dir.rglob(fname)):
                rel = fpath.relative_to(REPO_ROOT)
                items.add(rel)
                if fname == "eval_metrics.json":
                    completed_runs.append(rel.parent.relative_to(Path("outputs/vipvl_ablation/runs")).as_posix())
        for top_name in ("audit.json", "ablation_report.md", "ablation_summary.csv"):
            top_p = REPO_ROOT / "outputs/vipvl_ablation" / top_name
            if top_p.is_file():
                items.add(top_p.relative_to(REPO_ROOT))

    return sorted(items), sorted(completed_runs)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "outputs/vipvl_colab_bundle.tar")
    parser.add_argument("--max-gb", type=float, default=2.5)
    args = parser.parse_args()

    out_path = args.out if args.out.is_absolute() else (REPO_ROOT / args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    paths, completed_runs = collect_bundle_paths()
    total_bytes = sum((REPO_ROOT / rp).stat().st_size for rp in paths)
    print(f"Packing {len(paths)} files ({total_bytes / (1024 ** 2):.1f} MB raw) -> {out_path}")
    print(f"Completed seed runs included for --resume ({len(completed_runs)}): {completed_runs}")

    if total_bytes > args.max_gb * (1024 ** 3):
        raise RuntimeError(
            f"Bundle size {total_bytes / (1024 ** 3):.2f} GB exceeds safety limit {args.max_gb:.2f} GB!"
        )

    with tarfile.open(str(out_path), "w") as tf:
        for rp in paths:
            tf.add(str(REPO_ROOT / rp), arcname=rp.as_posix())

    final_mb = out_path.stat().st_size / (1024 ** 2)
    print(f"Done: {out_path} ({final_mb:.1f} MB)")


if __name__ == "__main__":
    main()
