# Warning gate for MoonKUDA: zero-warning build + test, with a red/green self-test.
# Usage: pwsh tools/verify_warnings.ps1 [-SkipSelfTest]
# Exit code 0 = gate passed; non-zero = the gate failed (warnings, errors, or tests).
param([switch]$SkipSelfTest, [string]$Root = "")
if ($Root -eq "") { $Root = Split-Path $PSScriptRoot -Parent }
$ErrorActionPreference = "Continue"

function Section($n) { ""; "=== $n ===" }

function Invoke-Moon($argsList) {
  $out = & moon @argsList 2>&1
  return @{ code = $LASTEXITCODE; out = ($out | Out-String) }
}

$failed = 0

Section "check --deny-warn (zero warnings, zero errors)"
$r = Invoke-Moon @('check', '--target', 'native', '--deny-warn')
$r.out
if ($r.code -ne 0) {
  "GATE-FAIL: check --deny-warn exit=$($r.code)"
  $failed++
} else {
  "GATE-OK: check --deny-warn exit=0"
}

Section "test (all suites)"
$t = Invoke-Moon @('test', '--target', 'native')
($t.out -split "`n") | Where-Object { $_ -match 'Total tests|passed|failed' } | ForEach-Object { $_.Trim() }
if ($t.code -ne 0) {
  "GATE-FAIL: test exit=$($t.code)"
  $failed++
} else {
  "GATE-OK: test exit=0"
}

if (-not $SkipSelfTest) {
  Section "self-test: a deliberate warning must fail the gate"
  $probe = Join-Path $Root 'src/moon_gate_probe.mbt'
  $orig = $null
  if (Test-Path $probe) { $orig = [System.IO.File]::ReadAllText($probe) }
  $probeSrc = "fn moon_gate_probe() -> Int {`n  var x = 1`n  x`n}`n"
  try {
    # 'var x = 1' is the deprecated mutable-local syntax: it must trip --deny-warn.
    [System.IO.File]::WriteAllText($probe, $probeSrc)
    $p = Invoke-Moon @('check', '--target', 'native', '--deny-warn')
    if ($p.code -eq 0) {
      "GATE-FAIL: self-test expected a non-zero exit for a deprecated construct"
      $failed++
    } else {
      "GATE-OK: self-test exit=$($p.code) (expected non-zero)"
    }
  } catch {
    "GATE-FAIL: self-test could not run: $($_.Exception.Message)"
    $failed++
  } finally {
    if ($null -eq $orig) { Remove-Item -LiteralPath $probe -ErrorAction SilentlyContinue }
    else { [System.IO.File]::WriteAllText($probe, $orig) }
  }
}

Section "result"
if ($failed -eq 0) {
  "WARN-GATE: PASS"
  exit 0
} else {
  "WARN-GATE: FAIL ($failed problem(s))"
  exit 1
}