#!/usr/bin/env bash
# Layered verification for a MoonBit engine project.
# Usage: bash verify_moonbit_engine.sh <project_dir>
# Runs check -> test -> build, then prints artifact path and root-level source count.
set -u

ROOT="$(cd "$1" 2>/dev/null && pwd)" || { echo "usage: verify_moonbit_engine.sh <project_dir>"; exit 2; }
cd "$ROOT" || exit 2

fail=0
run() {
  echo "=== $1 ==="
  shift
  "$@" 2>&1 | tail -6
  rc=${PIPESTATUS[0]}
  [ "$rc" -eq 0 ] || fail=1
  echo "(exit=$rc)"
}

run "moon check" moon check --target native
run "moon test" moon test --target native
run "moon build" moon build --target native

echo "=== artifacts ==="
find "$ROOT/_build" -name '*.exe' -printf '%p\n' 2>/dev/null | head -20

echo "=== root-level .mbt (want 0) ==="
n=$(find "$ROOT" -maxdepth 1 -name '*.mbt' | wc -l)
echo "count=$n"
[ "$n" -eq 0 ] || echo "WARN: root-level source files are exposed"

echo "=== VERDICT ==="
if [ "$fail" -eq 0 ]; then echo "PASS (build layer; harness/forward not run)"; else echo "FAIL"; fi
exit "$fail"
