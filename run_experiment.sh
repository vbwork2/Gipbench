#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/goose/.venvs/gipbench-ft/bin/python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== Phase 0: Cross-Backbone Checkpoint & Repository Audit ==="
"$PYTHON_BIN" "${REPO_ROOT}/scripts/audit_checkpoint.py" --all

echo "=== Phase 1: Parameterized Warm-Start & Pruned RNN-T Unit Tests (8/8) ==="
"$PYTHON_BIN" "${REPO_ROOT}/tests/test_warm_start.py"

echo "=== Phase 2a: DeepJoinerMLP + VI_MONO KL Ablation (VietNote-78M) ==="
"$PYTHON_BIN" -u "${REPO_ROOT}/scripts/train_deep_joiner.py" --model-tag vietnote78 --ablate

read -r WIN_DIM WIN_KL <<< "$("$PYTHON_BIN" -c "import json; w=json.load(open('${REPO_ROOT}/exp/deepjoiner/vietnote78/ablation_summary.json'))['winner']; print(w['mlp_dim'], w['lambda_kl'])")"
echo "=== Phase 2b: DeepJoinerMLP + VI_MONO KL Training (Gipformer 1.5: dim=${WIN_DIM}, lambda_kl=${WIN_KL}) ==="
"$PYTHON_BIN" -u "${REPO_ROOT}/scripts/train_deep_joiner.py" --model-tag gipformer15 --mlp-dim "${WIN_DIM}" --lambda-kl "${WIN_KL}"

for MODEL_TAG in vietnote78 gipformer15; do
  TRACK_B_CKPT="${REPO_ROOT}/exp/deepjoiner/${MODEL_TAG}/checkpoints/deep_joiner_best.pt"
  echo "=== Phase 3.1 (${MODEL_TAG}): Decoding Event Localization & Lexicon Taxonomy (Probing Set) ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/probing/align_events.py" --model-tag "$MODEL_TAG" --track track_a
  "$PYTHON_BIN" -u "${REPO_ROOT}/probing/align_events.py" --model-tag "$MODEL_TAG" --track track_b --checkpoint "$TRACK_B_CKPT"

  echo "=== Phase 3.2 (${MODEL_TAG}): Neuron Attribution & Circuit Migration ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/probing/score_neurons.py" --model-tag "$MODEL_TAG" --track track_a
  "$PYTHON_BIN" -u "${REPO_ROOT}/probing/score_neurons.py" --model-tag "$MODEL_TAG" --track track_b --checkpoint "$TRACK_B_CKPT"

  echo "=== Phase 3.3 (${MODEL_TAG}): Multi-Site Intervention Calibration (Probing Set) ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/probing/intervene.py" --model-tag "$MODEL_TAG" --calibrate --track-b-ckpt "$TRACK_B_CKPT"
done

echo "=== Phase 4: Held-out Test 9-Row Evaluation Matrix, 5-Seed Random-K & Statistical Tests ==="
"$PYTHON_BIN" -u "${REPO_ROOT}/scripts/eval_matrix.py" --all

echo "=== Pipeline complete. See results/comparison_report_iter2.md and results/*_metrics.csv ==="
