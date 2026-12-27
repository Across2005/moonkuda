#!/usr/bin/env bash
# Minimal runnable example: build MoonKUDA and run the CPU scalar-twin
# end-to-end harness (no GPU, no model weights required).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
moon build --target native
OUT="$(MOONKUDA_FORCE_SIM=1 ./_build/native/debug/build/src/src.exe)"
printf '%s\n' "$OUT"
printf '%s\n' "$OUT" | grep -q "OVERALL: PASS"
printf '%s\n' "$OUT" | grep -q "BLOCK OVERALL: PASS"
echo "CPU sim smoke: PASS"
