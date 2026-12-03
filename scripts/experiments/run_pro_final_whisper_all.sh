#!/usr/bin/env bash
# Whisper có word timestamps trên MỌI câu của C1 và C0 cho chấm cuối hybrid v2 (TODO_pro mục 10). Không phụ thuộc model
# chốt. Chờ train VE05w xong (dòng "A1b EXIT=" trong log) để không tranh GPU 4 GB.
#   bash scripts/experiments/run_pro_final_whisper_all.sh
set -u
cd /mnt/d/code/ZAIC/gipbench
PY=/home/goose/.venvs/gipbench-asr/bin/python
W=data/work/vietnote/pro/final/whisper/_all
mkdir -p "$W"
while ! grep -q "A1b EXIT=" data/work/vietnote/pro/train_ve05w.log 2>/dev/null; do sleep 30; done
for pair in "c1:data/releases/bench/cs-ggroup-v1.0/manifest.jsonl" "c0:data/releases/bench/code-switch-v1.1/manifest.jsonl"; do
  name=${pair%%:*}; man=${pair#*:}
  echo "=== $name $(date -Iseconds)"
  $PY scripts/experiments/decode_whisper_dev.py --manifest "$man" --out "$W/$name.jsonl" --word-timestamps > "$W/$name.log" 2>&1
  echo "EXIT=$?" >> "$W/$name.log"
  tail -2 "$W/$name.log"
done
echo "ALL_DONE $(date -Iseconds)"
