# Tiered model acceptance for MoonKUDA: L1 metadata for every model on disk,
# L2 load probe for models with prepared weights, L3 generation + perf metrics.
# Usage: pwsh tools/bench_models.ps1 [-Base http://127.0.0.1:8642] [-Engine <exe>]
param([string]$Base = "http://127.0.0.1:8642", [string]$Engine = "")
$ErrorActionPreference = "Continue"
if ($Engine -eq "") { $Engine = "E:/A3.8/release/moonkuda/_build/native/debug/build/src/src.exe" }

function Section($n) { ""; "=== $n ===" }

Section "L1 metadata (all models on disk)"
$inv = (Invoke-WebRequest "$Base/api/workbench/models" -UseBasicParsing -TimeoutSec 60).Content | ConvertFrom-Json
"models=$($inv.count)"
$inv.models | Sort-Object state | Format-Table group, shards, size, arch, quant, state -AutoSize | Out-String -Width 160

Section "L1/L2/L3 per model"
$rows = @()
foreach ($m in $inv.models) {
  $path = $m.path
  $meta = (Invoke-WebRequest "$Base/api/workbench/connect" -Method POST -Body (@{path=$path; level="meta"} | ConvertTo-Json -Compress) -ContentType "application/json" -UseBasicParsing -TimeoutSec 120).Content | ConvertFrom-Json
  $load = $null
  $gen = $null
  if ($m.state -eq "ready") {
    $load = (Invoke-WebRequest "$Base/api/workbench/connect" -Method POST -Body (@{path=$path; level="load"} | ConvertTo-Json -Compress) -ContentType "application/json" -UseBasicParsing -TimeoutSec 300).Content | ConvertFrom-Json
    $gen = (Invoke-WebRequest "$Base/api/workbench/connect" -Method POST -Body (@{path=$path; level="generate"} | ConvertTo-Json -Compress) -ContentType "application/json" -UseBasicParsing -TimeoutSec 600).Content | ConvertFrom-Json
  }
  $rows += [pscustomobject]@{ group=$m.group; shards=$m.shards; size=$m.size; arch=$m.arch; state=$m.state; meta=$meta.status; load=if($load){$load.status}else{"SKIP"}; generate=if($gen){$gen.status}else{"SKIP"}; ms=if($gen){$gen.ms}else{0} }
}
$rows | Format-Table -AutoSize | Out-String -Width 170

Section "L3 engine-side bench + GPU sampling"
$gpu = (nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu,utilization.memory,clocks.max.memory --format=csv,noheader)
"gpu: $gpu"
foreach ($snap in @("E:/A3.8/release/moonkuda/docs/evidence/moonkuda/weights/qwen08b-full.bin","E:/A3.8/release/moonkuda/docs/evidence/moonkuda/weights/qwen2b-full.bin")) {
  $name = Split-Path $snap -Leaf
  $samples = @()
  $job = Start-Job -ScriptBlock { param($e,$s) & $e bench $s --tokens 8 --rounds 1 } -ArgumentList $Engine,$snap
  for ($i = 0; $i -lt 12; $i++) {
    Start-Sleep -Milliseconds 900
    $samples += (nvidia-smi --query-gpu=memory.used,utilization.gpu,utilization.memory --format=csv,noheader,nounits)
  }
  $out = Receive-Job $job -Wait
  Remove-Job $job
  "bench $name : $out"
  $used = $samples | ForEach-Object { [int](($_ -split ",")[0].Trim()) }
  $ugpu = $samples | ForEach-Object { [int](($_ -split ",")[1].Trim()) }
  $umem = $samples | ForEach-Object { [int](($_ -split ",")[2].Trim()) }
  "gpu_samples=$($samples.Count) peak_mem_mb=$(($used | Measure-Object -Maximum).Maximum) avg_util_gpu=$([math]::Round(($ugpu | Measure-Object -Average).Average,1)) avg_util_mem=$([math]::Round(($umem | Measure-Object -Average).Average,1))"
}

Section "done"