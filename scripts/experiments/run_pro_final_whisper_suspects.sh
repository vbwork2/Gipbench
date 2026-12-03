#!/usr/bin/env bash
# Whisper có word timestamps trên CÂU NGHI của khung đã chốt (VietNote ra token en_like) cho G0 và 4 bộ E0 sạch, chấm cuối
# hybrid v2 (TODO_pro mục 10). Câu nghi do `run_pro_final_eval.py suspects --system <khung>` chọn; manifest câu nghi không
# chứa nhãn. Chạy lại được: decode_whisper_dev.py dùng lại các câu đã có.
#   bash scripts/experiments/run_pro_final_whisper_suspects.sh ve03a e0_fresh g0
set -u
cd /mnt/d/code/ZAIC/gipbench
PY=/home/goose/.venvs/gipbench-asr/bin/python
SYS=${1:?khung, vd ve03a}
shift
F=data/work/vietnote/pro/final
mkdir -p "$F/whisper/$SYS"
for name in "$@"; do
  man=$F/suspects/$SYS/$name.jsonl
  out=$F/whisper/$SYS/$name.jsonl
  echo "=== $SYS $name $(date -Iseconds)"
  $PY scripts/experiments/decode_whisper_dev.py --manifest "$man" --out "$out" --word-timestamps > "$out.log" 2>&1
  echo "EXIT=$?" >> "$out.log"
  tail -2 "$out.log"
done
echo "ALL_DONE $(date -Iseconds)"
