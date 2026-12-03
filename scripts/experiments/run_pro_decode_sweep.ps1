# Quét cấu hình giải mã (TODO_pro mục 3.7) cho một export offline: blank_penalty và beam, giải mã có token info trên
# nửa select và các tập CS chẩn đoán. Chạy từ gốc repo:
#   powershell -File scripts/experiments/run_pro_decode_sweep.ps1 -Name ve03a -ModelDir data/work/vietnote/runs/ve03a_wise065/confirm/export/offline
param([string]$Name = 've03a', [string]$ModelDir = 'data/work/vietnote/runs/ve03a_wise065/confirm/export/offline')
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$py = '.venv\gipbench-win\Scripts\python.exe'
$configs = [ordered]@{ 'bp05' = @('--blank-penalty', '0.5'); 'bp10' = @('--blank-penalty', '1.0'); 'beam8' = @('--beam', '8') }
$sets = [ordered]@{
  'dev_v2_vi'      = 'data/work/vietnote/pro/dev/dev_v2_vi_select.jsonl'
  'dev_interim_cs' = 'data/releases/dev/dev_interim_cs@1/manifest.jsonl'
  'dev_diag_cs'    = 'data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl'
}
foreach ($c in $configs.Keys) {
  foreach ($s in $sets.Keys) {
    "=== $Name/$c $s $(Get-Date -Format s)"
    $a = @('scripts/experiments/decode_vietnote_tokens.py', '--model-dir', $ModelDir, '--manifest', $sets[$s], '--out', "data/work/vietnote/pro/tokens/${Name}_$c/$s.jsonl") + $configs[$c]
    & $py @a 2>&1 | Select-String -Pattern 'TOKENS\]\s+\S+: tổng|Error|Traceback' | ForEach-Object { $_.Line }
    "exit=$LASTEXITCODE"
  }
}
"ALL_DONE $(Get-Date -Format s)"
