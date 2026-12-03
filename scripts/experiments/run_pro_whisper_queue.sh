#!/usr/bin/env bash
# Hàng đợi Whisper (WSL GPU, word timestamps) cho TODO_pro mục 3.8. Chờ lượt dev_v2_vi đang chạy xong (dòng EXIT= trong
# log) rồi mới chạy tiếp, vì GPU 4 GB và RAM WSL 6 GB không cho chạy hai Whisper song song.
#   bash scripts/experiments/run_pro_whisper_queue.sh
set -u
cd /mnt/d/code/ZAIC/gipbench
PY=/home/goose/.venvs/gipbench-asr/bin/python
W=data/work/vietnote/pro/whisper
mkdir -p "$W"
while ! grep -q "EXIT=" "$W/dev_v2_vi_words.log" 2>/dev/null; do sleep 60; done
run() {  # tên manifest [cờ thêm...]
  local name=$1 man=$2; shift 2
  echo "=== $name $(date -Iseconds)"
  $PY scripts/experiments/decode_whisper_dev.py --manifest "$man" --out "$W/$name.jsonl" --word-timestamps "$@" \
    > "$W/$name.log" 2>&1
  echo "EXIT=$?" >> "$W/$name.log"
  tail -1 "$W/$name.log"
}
run dev_interim_cs_words data/releases/dev/dev_interim_cs@1/manifest.jsonl
run dev_diag_cs_words data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl
run dev_cs_v0_8k data/work/vietnote/pro/dev/dev_cs_v0_select.jsonl --bandlimit-hz 8000
run dev_v2_vi_select_8k data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl --bandlimit-hz 8000
echo "QUEUE_DONE $(date -Iseconds)"
