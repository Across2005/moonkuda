#!/usr/bin/env bash
# Convenience wrapper: build then run the MoonKUDA CLI without hardcoding the
# deep native artifact path. All args are forwarded to the engine.
# Usage: ./moonrun.sh ginfo docs/evidence/moonkuda/weights/hy-mt3.gidx
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
BIN="$ROOT/_build/native/debug/build/src/src.exe"
if [ ! -x "$BIN" ]; then
  moon build --target native
fi
exec "$BIN" "$@"
