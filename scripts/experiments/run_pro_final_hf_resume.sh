#!/usr/bin/env bash
# 01/12: chạy lại phần HF lỗi ở run_pro_final_decodes_seen.sh (câu 49 giây e0_vietmed_utt_id_test_000865 làm ONNX
# offline lỗi Reshape). decode_vietnote_tokens.py giờ cắt câu > 40 giây thành đoạn 20 giây; giải mã tiếp từ chỗ dừng.
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
P=.venv/gipbench-win/Scripts/python.exe
F=scripts/experiments/run_pro_final_eval.py
L=data/work/vietnote/pro/final/decode_queue_seen.log
A0=data/work/vietnote/runs/ve03a_wise065/confirm/export/offline
dec() {
  echo "=== $* $(date -Iseconds)" >> "$L"
  $P $F decode "$@" 2>&1 | grep -E "TOKENS\]|Error|Traceback" >> "$L"
  echo "exit=${PIPESTATUS[0]}" >> "$L"
}
dec --system ve03a=$A0 --sets hf
dec --system base=models/vietnote78/offline/fp32 --sets hf
dec --system ve03a_int8=$A0 --quantize int8 --sets hf
echo "HF_RESUME_DONE $(date -Iseconds)" >> "$L"
