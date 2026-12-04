#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/goose/.venvs/gipbench-ft/bin/python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRACK_B_CKPT="${REPO_ROOT}/exp/deepjoiner/checkpoints/deep_joiner_best.pt"

echo "=== Phase 0: Checkpoint & Repository Audit ==="
"$PYTHON_BIN" "${REPO_ROOT}/scripts/audit_checkpoint.py"

echo "=== Phase 1: Residual Warm-Start & Pruned RNN-T Unit Tests ==="
"$PYTHON_BIN" "${REPO_ROOT}/tests/test_warm_start.py"

echo "=== Phase 2: DeepJoinerMLP Controlled Training ==="
"$PYTHON_BIN" -u "${REPO_ROOT}/scripts/train_deep_joiner.py"

echo "=== Phase 3.1: Decoding Event Localization (Probing Set) ==="
"$PYTHON_BIN" "${REPO_ROOT}/probing/align_events.py" --track track_a
"$PYTHON_BIN" "${REPO_ROOT}/probing/align_events.py" --track track_b --checkpoint "$TRACK_B_CKPT"

echo "=== Phase 3.2: Neuron Attribution & Orthogonality Scoring ==="
"$PYTHON_BIN" "${REPO_ROOT}/probing/score_neurons.py" --track track_a
"$PYTHON_BIN" "${REPO_ROOT}/probing/score_neurons.py" --track track_b --checkpoint "$TRACK_B_CKPT"

echo "=== Phase 3.3: Intervention Calibration on Probing Set ==="
"$PYTHON_BIN" "${REPO_ROOT}/probing/intervene.py" --calibrate --track-b-ckpt "$TRACK_B_CKPT"

echo "=== Phase 4: Held-out Test Evaluation Matrix & Report ==="
"$PYTHON_BIN" "${REPO_ROOT}/scripts/eval_matrix.py" --track-b-ckpt "$TRACK_B_CKPT"

echo "=== Pipeline complete. See results/comparison_report.md and results/metrics.csv ==="
