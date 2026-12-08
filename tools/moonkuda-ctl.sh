#!/usr/bin/env bash
# MoonKUDA service switch and model check.
# Usage: ./tools/moonkuda-ctl.sh {start|stop|restart|status|models|test [model]|ui}
set -u

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$ROOT/_build/native/debug/build/src/src.exe"
CATALOG="${MOONKUDA_CATALOG:-E:/model/_snapshots/catalog.json}"
HOST="${MOONKUDA_HOST:-0.0.0.0}"
PORT="${MOONKUDA_PORT:-8642}"
IDLE="${MOONKUDA_IDLE_UNLOAD:-300}"
BASE="http://127.0.0.1:${PORT}"

health() { curl -sS --max-time 4 "${BASE}/health" 2>/dev/null; }

listen_pid() {
  netstat -ano 2>/dev/null | awk -v p=":${PORT}" \
    '$4=="LISTENING" && index($2,p)>0 {print $5; exit}'
}

start() {
  if health >/dev/null 2>&1; then
    echo "already running: ${BASE}/ui"
    return 0
  fi
  if [ ! -x "$BIN" ]; then
    (cd "$ROOT" && moon build --target native) || return 1
  fi
  WIN_BIN="$(cygpath -w "${BIN}" 2>/dev/null || echo "${BIN}")"
  powershell -NoProfile -Command \
    "\$p = Start-Process -FilePath '${WIN_BIN}' -WindowStyle Hidden -PassThru \
      -ArgumentList @('serve','--catalog','${CATALOG}','--host','${HOST}', \
                     '--port','${PORT}','--idle-unload','${IDLE}'); \$p.Id" >/dev/null
  local i
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if health >/dev/null 2>&1; then
      echo "running: ${BASE}/ui  pid=$(listen_pid)"
      return 0
    fi
    sleep 1
  done
  echo "start failed; run manually: ${BIN} serve --catalog ${CATALOG} --host ${HOST} --port ${PORT}"
  return 1
}

stop() {
  local pid
  pid="$(listen_pid)"
  if [ -z "$pid" ]; then echo "not running"; return 0; fi
  taskkill //PID "$pid" //F >/dev/null 2>&1 \
    && echo "stopped pid=${pid}" \
    || echo "failed to stop pid=${pid}"
}

status() {
  local h
  h="$(health)"
  if [ -z "$h" ]; then echo "OFFLINE (${BASE})"; return 1; fi
  echo "$h"
  echo "console: ${BASE}/ui"
}

models() {
  curl -sS --max-time 8 "${BASE}/v1/models" 2>/dev/null | python -c '
import sys, json
for m in json.load(sys.stdin)["data"]:
    state = "READY" if m["snapshot_ready"] else "NO-SNAP"
    print(state, m["id"], m["arch"], m["quant"])
'
}

test_model() {
  local id="${1:-qwen3-8-0-8b-distill-qwen3-8-0-8b-distill-q8-0-gguf}"
  curl -sS --max-time 120 -X POST "${BASE}/v1/completions" \
    -H 'Content-Type: application/json' \
    -d "{\"model\":\"${id}\",\"prompt_tokens\":[9419],\"max_tokens\":4,\"temperature\":0}"
  echo
}

case "${1:-status}" in
  start) start ;;
  stop) stop ;;
  restart) stop; sleep 1; start ;;
  status) status ;;
  models) models ;;
  test) test_model "${2:-}" ;;
  ui) echo "${BASE}/ui" ;;
  *) echo "usage: $0 {start|stop|restart|status|models|test [model]|ui}" ;;
esac
