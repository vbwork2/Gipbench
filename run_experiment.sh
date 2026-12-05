#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/goose/.venvs/gipbench-ft/bin/python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ITER_MODE="${1:-iter2p5}"

echo "=== Phase 0: Cross-Backbone Checkpoint & Repository Audit ==="
"$PYTHON_BIN" "${REPO_ROOT}/scripts/audit_checkpoint.py" --all

echo "=== Phase 1: Parameterized Warm-Start & Pruned RNN-T Unit Tests (8/8) ==="
"$PYTHON_BIN" "${REPO_ROOT}/tests/test_warm_start.py"

if [[ "$ITER_MODE" == "iter2p5" ]]; then
  echo "=== Iter 2.5 WS-A: Iteration 2 Parity & Matched-Lock Audit ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/scripts/audit_iter2_parity.py"

  echo "=== Iter 2.5 WS-B: VietNote-78M VI_MONO Delta-L2 Probing Sweep ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/scripts/train_deep_joiner.py" --model-tag vietnote78 --sweep-delta-vi 0.05 0.2 0.5 --max-vi-reg 0.15

  WIN_DVI="$("$PYTHON_BIN" -c "import json; print(json.load(open('${REPO_ROOT}/exp/deepjoiner/vietnote78/delta_vi_sweep_summary.json'))['winner']['lambda_delta_vi'])")"
  echo "=== Iter 2.5 WS-B: Gipformer 1.5 Training (lambda_delta_vi=${WIN_DVI}) ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/scripts/train_deep_joiner.py" --model-tag gipformer15 --mlp-dim 2048 --lambda-kl 1.0 --lambda-delta-vi "${WIN_DVI}" --max-vi-reg 0.15 --output-ckpt-name deep_joiner_iter2p5_best.pt --log-suffix _iter2p5

  for MODEL_TAG in vietnote78 gipformer15; do
    echo "=== Iter 2.5 Phase 3 (${MODEL_TAG}): Track B Alignment, Scoring & Calibration ==="
    "$PYTHON_BIN" -u "${REPO_ROOT}/probing/align_events.py" --model-tag "$MODEL_TAG" --track track_b --run-tag iter2p5
    "$PYTHON_BIN" -u "${REPO_ROOT}/probing/score_neurons.py" --model-tag "$MODEL_TAG" --track track_b --run-tag iter2p5
    "$PYTHON_BIN" -u "${REPO_ROOT}/probing/intervene.py" --model-tag "$MODEL_TAG" --calibrate --run-tag iter2p5
  done

  echo "=== Iter 2.5 Phase 4: Held-out Test Matrix (Both Backbones) ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/scripts/eval_matrix.py" --all --run-tag iter2p5

  echo "=== Iter 2.5 WS-C: VietNote-78M Causal Streaming Check (chunk=16, left=128) ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/scripts/eval_streaming_vietnote.py" --chunk-size 16 --left-context-frames 128 --run-tag iter2p5

  echo "=== Iter 2.5 Report Generation ==="
  "$PYTHON_BIN" -u "${REPO_ROOT}/scripts/build_report_iter2p5.py"
  echo "=== Pipeline complete. See results/comparison_report_iter2p5.md and results/*_iter2p5.csv ==="
  exit 0
fi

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
