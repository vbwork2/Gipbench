#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/goose/.venvs/gipbench-ft/bin/python}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BENCH_DIR="${REPO_ROOT}/external/vi-asr-bench"
export VI_ASR_BENCH_DATA="${VI_ASR_BENCH_DATA:-/home/goose/vi-asr-bench-data}"

SUITE="${1:-vi-asr}"

cd "${BENCH_DIR}"

echo "=== Verifying vi-asr-bench frozen hashes ==="
"${PYTHON_BIN}" scripts/compute_frozen_hash.py --check

OFFLINE_MODELS=(
  "gipformer15-deepjoiner-iter2p5"
  "vietnote78-deepjoiner-iter2p5"
  "gipformer15-track-a-pt"
  "vietnote78-track-a-pt"
  "gipformer15-deepjoiner-iter2"
  "vietnote78-deepjoiner-iter2"
)

STREAMING_MODELS=(
  "vietnote78-deepjoiner-iter2p5"
  "vietnote78-track-a-pt"
)

for model_id in "${OFFLINE_MODELS[@]}"; do
  echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Suite ${SUITE} offline: ${model_id} ==="
  "${PYTHON_BIN}" -m vi_asr_bench.run_model --model "${model_id}" --suite "${SUITE}" --mode offline
done

for model_id in "${STREAMING_MODELS[@]}"; do
  echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Suite ${SUITE} streaming-0.64: ${model_id} ==="
  "${PYTHON_BIN}" -m vi_asr_bench.run_model --model "${model_id}" --suite "${SUITE}" --mode streaming-0.64
done

echo "=== [$(date '+%Y-%m-%d %H:%M:%S')] Rescoring ${SUITE} offline & streaming-0.64 ==="
"${PYTHON_BIN}" eval.py --suite "${SUITE}" --mode offline --rescore-only
"${PYTHON_BIN}" eval.py --suite "${SUITE}" --mode streaming-0.64 --rescore-only
echo "=== Suite ${SUITE} runs completed! ==="
