# Minimal runnable example: build MoonKUDA and run the CPU scalar-twin
# end-to-end harness (no GPU, no model weights required).
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

moon build --target native
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

$env:MOONKUDA_FORCE_SIM = "1"
$out = & .\_build\native\debug\build\src\src.exe 2>&1 | Out-String
Write-Output $out
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
if ($out -notmatch "OVERALL: PASS") {
  Write-Error "CPU sim harness did not print OVERALL: PASS"
  exit 1
}
if ($out -notmatch "BLOCK OVERALL: PASS") {
  Write-Error "CPU sim harness did not print BLOCK OVERALL: PASS"
  exit 1
}
Write-Output "CPU sim smoke: PASS"
