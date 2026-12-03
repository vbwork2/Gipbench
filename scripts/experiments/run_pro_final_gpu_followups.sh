#!/usr/bin/env bash
# Các bước GPU (Whisper) của chấm cuối phụ thuộc hàng đợi CPU run_pro_final_decodes_seen.sh: đợi file meta của từng lượt
# giải mã (ghi khi lượt đó xong), chọn câu nghi theo whisper_trigger rồi chạy Whisper trong WSL. Tuần tự, một model lớn
# trong WSL tại một thời điểm; chạy lại được (Whisper dùng lại câu đã có).
#   bash scripts/experiments/run_pro_final_gpu_followups.sh      (Git Bash, từ gốc repo)
set -u
cd "$(dirname "$0")/../.."
export PYTHONUTF8=1
P=.venv/gipbench-win/Scripts/python.exe
F=scripts/experiments/run_pro_final_eval.py
T=data/work/vietnote/pro/final/tokens
W=data/work/vietnote/pro
L=$W/final/gpu_followups.log
wait_meta() { while [ ! -f "$1" ]; do sleep 60; done; }
whisper() {  # <khung> <bộ>...: Whisper trên final/suspects/<khung>/<bộ>.jsonl
  MSYS_NO_PATHCONV=1 wsl -e bash /mnt/d/code/ZAIC/gipbench/scripts/experiments/run_pro_final_whisper_suspects.sh "$@"
}
{
  echo "start $(date -Iseconds)"
  # 1) lát 8 kHz giả lập trên dev_v2_vi_select (TODO_pro 3.8): Whisper lọc 8 kHz cho câu nghi theo ve03a_8k
  wait_meta $W/tokens/ve03a_8k/dev_v2_vi_select.jsonl.meta.json
  $P - <<'EOF'
import json, os
from gipbench.core.manifest import read_jsonl
from gipbench.infer.hybrid import whisper_trigger
W = "data/work/vietnote/pro/"
vn = {r["id"]: r.get("hyp") for r in read_jsonl(W + "tokens/ve03a_8k/dev_v2_vi_select.jsonl")}
dst = W + "suspects/dev_v2_vi_select_8k_ve03a.jsonl"
os.makedirs(os.path.dirname(dst), exist_ok=True)
out = []
for r in read_jsonl(W + "dev/dev_v2_vi_select.jsonl"):
    if whisper_trigger(vn[r["id"]]):
        x = {k: v for k, v in r.items() if not k.startswith("_") and not k.startswith("text")}
        x["audio"] = os.path.relpath(os.path.abspath(r["_audio_path"]),
                                     os.path.abspath(os.path.dirname(dst))).replace(os.sep, "/")
        out.append(x)
open(dst, "w", encoding="utf-8").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out))
print(f"8k: {len(out)} câu nghi -> {dst}")
EOF
  MSYS_NO_PATHCONV=1 wsl -e bash -c "cd /mnt/d/code/ZAIC/gipbench && /home/goose/.venvs/gipbench-asr/bin/python \
    scripts/experiments/decode_whisper_dev.py --manifest $W/suspects/dev_v2_vi_select_8k_ve03a.jsonl \
    --out $W/whisper/dev_v2_vi_select_8k.jsonl --word-timestamps --bandlimit-hz 8000 \
    > $W/whisper/dev_v2_vi_select_8k_suspects.log 2>&1; echo 8k EXIT=\$?"
  # 2) HF: câu nghi theo ve03a
  wait_meta $T/ve03a/hf.jsonl.meta.json
  $P $F suspects --system ve03a --sets hf && whisper ve03a hf
  # 3) G0: phần câu nghi riêng của Base (đối chứng Base + Whisper)
  wait_meta $T/base/g0.jsonl.meta.json
  $P $F suspects --system base --sets g0 --only-missing && whisper base g0
  # 4) HF: phần câu nghi riêng của Base
  wait_meta $T/base/hf.jsonl.meta.json
  $P $F suspects --system base --sets hf --only-missing && whisper base hf
  echo "GPU_FOLLOWUPS_DONE $(date -Iseconds)"
} >> "$L" 2>&1
