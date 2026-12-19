# One-command regression summary for MoonKUDA: warnings gate, tests, build, bench.
# Usage: pwsh tools/verify_all.ps1 [-SkipSelfTest] [-Base http://127.0.0.1:8642]
# Exit code 0 = every stage passed.
param([switch]$SkipSelfTest, [string]$Base = "http://127.0.0.1:8642")
$ErrorActionPreference = "Continue"
$Root = Split-Path $PSScriptRoot -Parent
Set-Location $Root

function Section($n) { ""; "=== $n ===" }
$failed = 0

Section "stage 0: L42 static rules"
$py = Get-Command python -ErrorAction SilentlyContinue
if ($py) {
  & python (Join-Path $PSScriptRoot 'check_l42_rules.py')
  if ($LASTEXITCODE -ne 0) { "STAGE-FAIL: L42 rules exit=$LASTEXITCODE"; $failed++ }
  else { "STAGE-OK: L42 rules" }
} else {
  "STAGE-FAIL: python not found (required for L42 static rules)"
  $failed++
}

Section "stage 1/4: warning gate (check --deny-warn + tests)"
& pwsh (Join-Path $PSScriptRoot 'verify_warnings.ps1') -SkipSelfTest:$SkipSelfTest
if ($LASTEXITCODE -ne 0) { "STAGE-FAIL: warning gate exit=$LASTEXITCODE"; $failed++ }
else { "STAGE-OK: warning gate" }

Section "stage 2/4: build (native)"
& moon build --target native 2>&1 | Select-Object -Last 2
if ($LASTEXITCODE -ne 0) { "STAGE-FAIL: build exit=$LASTEXITCODE"; $failed++ }
else { "STAGE-OK: build" }

Section "stage 3/4: self-consistency contract (hy_v3)"
$gidx = Join-Path $Root 'docs/evidence/moonkuda/weights/hy-mt3.gidx'
if (Test-Path $gidx) {
  & ./_build/native/debug/build/src/src.exe selfcheck $gidx 2>&1 | Select-Object -Last 10
  if ($LASTEXITCODE -ne 0) { "STAGE-FAIL: selfcheck exit=$LASTEXITCODE"; $failed++ }
  else { "STAGE-OK: selfcheck" }
} else {
  "STAGE-SKIP: hy-mt3.gidx not found"
}

Section "stage 4/4: engine bench (0.8B, real weights)"
$w = Join-Path $Root 'docs/evidence/moonkuda/weights/qwen08b-full.bin'
if (Test-Path $w) {
  & ./_build/native/debug/build/src/src.exe bench $w --tokens 8 --rounds 1 2>&1 | Select-Object -Last 2
  if ($LASTEXITCODE -ne 0) { "STAGE-FAIL: bench exit=$LASTEXITCODE"; $failed++ }
  else { "STAGE-OK: bench" }
} else {
  "STAGE-SKIP: qwen08b-full.bin not found"
}

Section "result"
if ($failed -eq 0) {
  "VERIFY-ALL: PASS"
  exit 0
} else {
  "VERIFY-ALL: FAIL ($failed stage(s))"
  exit 1
}