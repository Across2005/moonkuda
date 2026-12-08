# Workbench + MoE acceptance run for MoonKUDA.
# Usage: pwsh tools/verify_workbench.ps1 [-Base http://127.0.0.1:8642]
param([string]$Base = "http://127.0.0.1:8642")
$ErrorActionPreference = "Continue"
function Section($name) { ""; "=== $name ===" }
function Hit($path) {
  try { (Invoke-WebRequest "$Base$path" -UseBasicParsing -TimeoutSec 20).Content } catch { "ERR: $($_.Exception.Message)" }
}
function Post($path, $body) {
  try { (Invoke-WebRequest "$Base$path" -Method POST -Body $body -ContentType "application/json" -UseBasicParsing -TimeoutSec 300).Content }
  catch { "ERR: $($_.Exception.Message)" }
}

Section "health"
(Invoke-WebRequest "$Base/health" -UseBasicParsing -TimeoutSec 20).Content

Section "catalog models (gidx_ready)"
$m = (Invoke-WebRequest "$Base/v1/models" -UseBasicParsing -TimeoutSec 20).Content | ConvertFrom-Json
$m.data | Select-Object id, arch, gidx_ready, snapshot_ready | Format-Table -AutoSize | Out-String -Width 120

Section "workbench inventory (cache)"
$sw = [Diagnostics.Stopwatch]::StartNew()
$w = (Invoke-WebRequest "$Base/api/workbench/models" -UseBasicParsing -TimeoutSec 30).Content | ConvertFrom-Json
"cached_read_ms=$($sw.ElapsedMilliseconds) count=$($w.count)"
$w.models | Where-Object { $_.group -match "hy-mt3|qwen4|gemma-4-26B" } | Select-Object group, shards, size, state, arch | Format-Table -AutoSize | Out-String -Width 130

Section "workbench scan (all drives, background)"
$s = (Invoke-WebRequest "$Base/api/workbench/scan" -Method POST -UseBasicParsing -TimeoutSec 30).Content
$s
$id = ($s | ConvertFrom-Json).id
Start-Sleep -Seconds 3
Hit "/api/workbench/scan/$id"

Section "connectivity: hy-mt3"
$hy = "E:/A3.8/release/moonkuda/models/moe/hy-mt3-30b-a3b-q4km.gguf"
$qw = "E:/A3.8/release/moonkuda/models/moe/qwen4-35b-a3b-iq1s-00001-of-00002.gguf"
Post "/api/workbench/connect" ("{""path"":""$hy"",""level"":""meta""}")
Post "/api/workbench/connect" ("{""path"":""$hy"",""level"":""load""}")
Post "/api/workbench/connect" ("{""path"":""$hy"",""level"":""generate""}")

Section "connectivity: qwen4exp (shard 1)"
Post "/api/workbench/connect" ("{""path"":""$qw"",""level"":""meta""}")
Post "/api/workbench/connect" ("{""path"":""$qw"",""level"":""generate""}")

Section "service: small model completion"
Post "/v1/completions" "{""model"":""qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf"",""prompt_tokens"":[9419],""max_tokens"":4,""temperature"":0}"

Section "service: hy-mt3 GIDX completion"
Post "/v1/completions" "{""model"":""hy-mt3-30b-a3b-hy-mt3-30b-a3b-q4km-gguf"",""prompt_tokens"":[1],""max_tokens"":1,""temperature"":0}"
Hit "/health"

Section "http semantics"
try { (Invoke-WebRequest "$Base/api/nope" -UseBasicParsing -TimeoutSec 10).StatusCode } catch { "unknown_path_status=$($_.Exception.Response.StatusCode.value__)" }
try { Post "/v1/completions" "{""model"":""no-such-model"",""prompt_tokens"":[1]}" } catch { "unknown_model_status=$($_.Exception.Response.StatusCode.value__)" }
$o = Invoke-WebRequest "$Base/api/workbench/models" -Method OPTIONS -UseBasicParsing -TimeoutSec 10
"options_status=$($o.StatusCode) cors=$($o.Headers["Access-Control-Allow-Origin"])"

Section "console page"
$ui = (Invoke-WebRequest "$Base/ui" -UseBasicParsing -TimeoutSec 20).Content
"ui_bytes=$([Text.Encoding]::UTF8.GetByteCount($ui))"
foreach ($k in @("/api/workbench/models", "/api/workbench/scan", "/api/workbench/connect", "全盘模型检索", "连通性", "可用性", "元数据可用·端到端未实现")) {
  "$k -> $($ui.Contains($k))"
}
"hardcoded_model_id=$($ui.Contains("qwen3-8-0-8b"))"

Section "done"