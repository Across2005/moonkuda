#!/usr/bin/env bash
# Batch tests for a GIDX-direct MoE model against its GGUF weights.
# Usage: bash tools/run_batch_tests.sh <gguf> <gidx> <label> <expected_size>
set -u

GGUF="$1"
GIDX="$2"
LABEL="$3"
EXPECTED="$4"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/_build/native/debug/build/moonkuda.exe"
EVIDENCE="$ROOT/docs/evidence"
LOG="$EVIDENCE/batch-$LABEL.log"

: > "$LOG"
run() {
  echo "$@" | tee -a "$LOG"
  "$@" 2>&1 | tee -a "$LOG"
}

echo "=== MoonKUDA batch tests: $LABEL ===" | tee -a "$LOG"
date | tee -a "$LOG"

# Batch A: weight integrity + index
ACTUAL=$(stat -c %s "$GGUF")
echo "--- A. integrity: actual=$ACTUAL expected=$EXPECTED ---" | tee -a "$LOG"
if [ "$ACTUAL" -eq "$EXPECTED" ]; then
  echo "A INTEGRITY: PASS" | tee -a "$LOG"
else
  echo "A INTEGRITY: FAIL (size mismatch)" | tee -a "$LOG"
fi
run "$BIN" ginfo "$GIDX"
run python3 "$ROOT/tools/check_expert_slice.py" "$GGUF" blk.1.ffn_gate_exps.weight 0
run python3 "$ROOT/tools/check_expert_slice.py" "$GGUF" blk.1.ffn_down_exps.weight 0

# Batch B: router + expert FFN
echo "--- B. router ---" | tee -a "$LOG"
run "$BIN" hyv3 "$GIDX"

# Batch C: full 48-layer forward (two tokens for distinctness)
echo "--- C. full forward ---" | tee -a "$LOG"
run "$BIN" hyfull "$GIDX" 1
run "$BIN" hyfull "$GIDX" 2

echo "=== DONE $LABEL ===" | tee -a "$LOG"
date | tee -a "$LOG"
