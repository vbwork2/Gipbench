#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/goose/.venvs/gipbench-ft/bin/python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-smoke}"
OUT_ROOT="${OUT_ROOT:-${REPO_ROOT}/outputs/vipvl_ablation}"

cd "$REPO_ROOT"

echo "=== Step 1: Pre-Implementation Audit ==="
"$PYTHON_BIN" -u -m experiments.vipvl_ablation.audit --json-out "${OUT_ROOT}/audit.json"

echo "=== Step 2: Unit & Parity Tests (pytest) ==="
"$PYTHON_BIN" -m pytest -v tests/test_vipvl_ablation.py

if [[ "$MODE" == "tests" ]]; then
  exit 0
fi

echo "=== Step 3 (M2 Offline): ViP-VL Embedding Extraction & Training-Only Clustering ==="
"$PYTHON_BIN" -u -m experiments.vipvl_ablation.extract_vipvl_embeddings --out-dir "${OUT_ROOT}/embeddings"
"$PYTHON_BIN" -u -m experiments.vipvl_ablation.build_dialect_clusters --emb-dir "${OUT_ROOT}/embeddings" --out-dir "${OUT_ROOT}/clusters"

if [[ "$MODE" == "smoke" ]]; then
  echo "=== Step 4: 1-Seed Smoke Run (E0_baseline & E4_full_bundle, max-epochs=2) ==="
  "$PYTHON_BIN" -u -m experiments.vipvl_ablation.run_matrix --mode smoke --output-root "$OUT_ROOT" --max-epochs 2
  echo "=== Smoke complete: ${OUT_ROOT}/ablation_report.md ==="
  exit 0
fi

echo "=== Step 5: Full 3-Seed Ablation Matrix ==="
"$PYTHON_BIN" -u -m experiments.vipvl_ablation.run_matrix --mode full --output-root "$OUT_ROOT" --seeds 42 123 2026 --max-epochs 8
echo "=== Full Ablation complete: ${OUT_ROOT}/ablation_report.md & ablation_summary.csv ==="
