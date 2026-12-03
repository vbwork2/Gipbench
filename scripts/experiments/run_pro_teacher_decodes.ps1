# Giải mã teacher cho nhãn giả hợp nhất (TODO_pro mục 4.1 / 5.1): Gipformer 1.5 INT8 (khung tiếng Việt) và VietNote
# gốc FP32 (bỏ phiếu), có token info. Tuần tự để không tranh RAM. Chạy từ gốc repo:
#   powershell -File scripts/experiments/run_pro_teacher_decodes.ps1
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$py = '.venv\gipbench-win\Scripts\python.exe'
$sets = [ordered]@{
  'vietspeech_new' = 'data/work/vietnote/pro/pilots/vietspeech/candidates.jsonl'
  'distill_vss'    = 'data/work/vietnote/corpus/pools/core_vi_conv_distill_vss/manifest.jsonl'
  'vss_cs'         = 'data/work/vietnote/corpus/pools/core_real_cs_vss/manifest.jsonl'
}
$models = [ordered]@{
  'gip15' = @('--model-dir', 'models/gip15', '--quantize', 'int8')
  'base'  = @('--model-dir', 'models/vietnote78/offline/fp32', '--quantize', 'fp32')
}
foreach ($s in $sets.Keys) {
  foreach ($m in $models.Keys) {
    "=== $m $s $(Get-Date -Format s)"
    $a = @('scripts/experiments/decode_vietnote_tokens.py') + $models[$m] + @('--manifest', $sets[$s], '--out', "data/work/vietnote/pro/tokens/$m/$s.jsonl")
    & $py @a 2>&1 | Select-String -Pattern 'TOKENS\]\s+\S+: tổng|Error|Traceback' | ForEach-Object { $_.Line }
    "exit=$LASTEXITCODE"
  }
}
"ALL_DONE $(Get-Date -Format s)"
