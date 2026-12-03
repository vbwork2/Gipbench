#!/usr/bin/env bash
# Whisper (WSL GPU, word timestamps) trên câu nghi của các pool nhãn giả (TODO_pro mục 4.1). Chờ hàng đợi dev
# (run_pro_whisper_queue.sh) xong, rồi với mỗi pool chờ file câu nghi do select_suspects.py ghi ra mới chạy.
#   bash scripts/experiments/run_pro_suspect_whisper.sh vietspeech_new distill_vss
set -u
cd /mnt/d/code/ZAIC/gipbench
PY=/home/goose/.venvs/gipbench-asr/bin/python
S=data/work/vietnote/pro/suspects
W=data/work/vietnote/pro/whisper
while ! grep -q "QUEUE_DONE" "$W/queue.log" 2>/dev/null; do sleep 30; done
for name in "$@"; do
  while [ ! -s "$S/$name.jsonl" ]; do sleep 30; done
  echo "=== $name $(date -Iseconds)"
  $PY scripts/experiments/decode_whisper_dev.py --manifest "$S/$name.jsonl" --out "$W/pool_$name.jsonl" \
    --word-timestamps > "$W/pool_$name.log" 2>&1
  echo "EXIT=$?" >> "$W/pool_$name.log"
  tail -2 "$W/pool_$name.log"
done
echo "SUSPECTS_DONE $(date -Iseconds)"
