# Giải mã VietNote có token info (Base, Full FT, Upper FT) trên các dev của TODO_pro mục 3.8, tuần tự, có kiểm parity
# với hyps cũ khi có. Chạy từ gốc repo:  powershell -File scripts/experiments/run_pro_token_decodes.ps1
$ErrorActionPreference = 'Continue'
$env:PYTHONUTF8 = '1'
$py = '.venv\gipbench-win\Scripts\python.exe'
$models = [ordered]@{
  'base'  = @{ dir = 'models/vietnote78/offline/fp32'; cache = 'data/work/vietnote/runs/_pretrained_sherpa_cache' }
  've02'  = @{ dir = 'data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/export/offline'; cache = 'data/work/vietnote/runs/ve02_ep1_avg_wise065/confirm/ve02_ep1_avg_wise065' }
  've03a' = @{ dir = 'data/work/vietnote/runs/ve03a_wise065/confirm/export/offline'; cache = 'data/work/vietnote/runs/ve03a_wise065/confirm/ve03a_wise065' }
}
$sets = [ordered]@{
  'dev_interim_cs' = @{ man = 'data/releases/dev/dev_interim_cs@1/manifest.jsonl'; cache = 'dev_interim_cs_offline_fp32.jsonl' }
  'dev_diag_cs'    = @{ man = 'data/work/vietnote/corpus/eval/dev_diag_cs_source_disjoint.jsonl'; cache = '' }
  'dev_v2_vi'      = @{ man = 'data/releases/dev/dev_v2_vi@1/manifest.jsonl'; cache = 'dev_v2_vi_offline_fp32.jsonl' }
}
foreach ($m in $models.Keys) {
  foreach ($s in $sets.Keys) {
    $out = "data/work/vietnote/pro/tokens/$m/$s.jsonl"
    $a = @('scripts/experiments/decode_vietnote_tokens.py', '--model-dir', $models[$m].dir, '--manifest', $sets[$s].man, '--out', $out)
    if ($sets[$s].cache) {
      $c = Join-Path $models[$m].cache $sets[$s].cache
      if (Test-Path $c) { $a += @('--parity-against', $c) }
    }
    "=== $m $s $(Get-Date -Format s)"
    & $py @a 2>&1 | Select-String -Pattern 'parity|TOKENS\]\s+\S+: tổng|Error|Traceback' | ForEach-Object { $_.Line }
    "exit=$LASTEXITCODE"
  }
}
"ALL_DONE $(Get-Date -Format s)"
