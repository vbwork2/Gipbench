#!/usr/bin/env bash
# Giải mã CPU cho phần còn lại của chấm cuối (TODO_pro mục 10), chạy SAU hàng đợi E0 sạch: lát băng hẹp giả lập trên
# dev (ve03a và Base, audio lọc 8 kHz); Gipformer 1.5 INT8 (cho router R2) và Base FP32 trên G0 / C1 / C0; HF (ve03a
# trước, để chọn câu nghi cho Whisper sớm; rồi Base, Gipformer); cuối cùng ve03a INT8 trên các bộ "đã nhìn".
# Tuần tự để không tranh CPU; chạy lại được (bỏ qua câu đã có).
#   bash scripts/experiments/run_pro_final_decodes_seen.sh      (Git Bash, từ gốc repo)
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
P=.venv/gipbench-win/Scripts/python.exe
F=scripts/experiments/run_pro_final_eval.py
E=data/work/vietnote/runs/ve03a_wise065/confirm/export/offline
L=data/work/vietnote/pro/final/decode_queue_seen.log
dec() {
  echo "=== $* $(date -Iseconds)"
  $P $F decode "$@" 2>&1 | grep -E "TOKENS\]|Error|Traceback"
  echo "exit=${PIPESTATUS[0]}"
}
# lát băng hẹp giả lập (TODO_pro 3.8, Phụ lục A "không xấu hơn Base"): audio dev lọc 8 kHz, cùng cấu hình lượt cs_v0 cũ
dec8k() {  # tên_khung model_dir manifest_dev tên_ra
  echo "=== 8k $1 $4 $(date -Iseconds)"
  $P scripts/experiments/decode_vietnote_tokens.py --model-dir "$2" --manifest "$3" --bandlimit-hz 8000 \
     --out "data/work/vietnote/pro/tokens/$1/$4.jsonl" 2>&1 | grep -E "TOKENS\]|Error|Traceback" | tail -2
  echo "exit=${PIPESTATUS[0]}"
}
D=data/work/vietnote/pro/dev
{
  dec8k ve03a_8k $E $D/dev_v2_vi_select.jsonl dev_v2_vi_select
  dec8k base_8k models/vietnote78/offline/fp32 $D/dev_v2_vi_select.jsonl dev_v2_vi_select
  dec8k base_8k models/vietnote78/offline/fp32 $D/dev_cs_v0_select.jsonl dev_cs_v0_select
  dec --system gip15=models/gip15 --quantize int8 --sets g0,c1,c0
  dec --system ve03a=$E --sets hf
  dec --system base=models/vietnote78/offline/fp32 --sets g0,c1,c0
  dec --system base=models/vietnote78/offline/fp32 --sets hf
  dec --system gip15=models/gip15 --quantize int8 --sets hf
  dec --system ve03a_int8=$E --quantize int8 --sets g0,c1,c0,hf
  echo "ALL_DONE $(date -Iseconds)"
} >> "$L" 2>&1
