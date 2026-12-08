#!/usr/bin/env bash
# One-command launcher for the public DEMO of StockHelpAgent101:
# fully offline, synthetic data, no Docker/Postgres/Redis and no real credentials required.
#
#   ./start_demo.sh               start the API and dashboard in the background (logs and PIDs in .run_demo/)
#   ./start_demo.sh --foreground  container mode (Dockerfile.demo): both processes in the foreground, logs on
#                                 stdout/stderr, nothing written to disk; exits when either process exits, and
#                                 stops both on SIGTERM/SIGINT.
#   DEMO_PUBLIC=true              (either mode) the read-only public demo: visitors cannot change the shared state.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"

FOREGROUND=false HEALTHCHECK=false
case "${1:-}" in
  "") ;;
  --foreground) FOREGROUND=true ;;
  --healthcheck) FOREGROUND=true HEALTHCHECK=true ;;     # container health check (Dockerfile.demo)
  *) echo "usage: $0 [--foreground | --healthcheck]" >&2; exit 2 ;;
esac

# Dedicated ports so the demo never collides with a real instance on 8010/8501.  The API always listens on
# loopback only: the dashboard is its only client.  In container mode the dashboard listens on the container's
# interface (default 0.0.0.0:8501) so the container network can reach it.
API_PORT=8011
if $FOREGROUND; then
  DASHBOARD_ADDRESS="${DEMO_DASHBOARD_ADDRESS:-0.0.0.0}"
  DASHBOARD_PORT="${DEMO_DASHBOARD_PORT:-8501}"
  BIN_PATH="/usr/local/bin:/usr/bin:/bin"
else
  DASHBOARD_ADDRESS=127.0.0.1
  DASHBOARD_PORT=8511
  BIN_PATH="$ROOT/venv/bin:/usr/local/bin:/usr/bin:/bin"
  if [[ ! -x venv/bin/python ]]; then
    echo "No virtualenv found. Create it first: python -m venv venv && venv/bin/pip install -r requirements.txt" >&2
    exit 1
  fi
fi

# Every demo process starts from an EMPTY environment plus this allowlist (env -i). Nothing exported in the
# calling shell -- a sourced .env, tokens, DATABASE_URL, a real API_KEY -- can reach the demo, and the app
# itself refuses to start if any production setting is present (src/demo_data.py), so the check cannot be
# skipped by launching differently. The API key below only gates the demo's own local API; it is not a secret.
DEMO_ENV=(env -i
  PATH="$BIN_PATH"
  HOME="${HOME:-/tmp}"
  LANG="${LANG:-C.UTF-8}"
  PYTHONPATH="$ROOT"
  DEMO_MODE=true
  DEMO_PUBLIC="${DEMO_PUBLIC:-false}"
  API_KEY="${DEMO_API_KEY:-demo-only-not-a-secret-change-me}"
  SEC_USER_AGENT="StockHelpAgent101 Demo demo@example.com"
)

API_CMD=(uvicorn backend.main:app --host 127.0.0.1 --port "$API_PORT" --workers 1)
DASHBOARD_CMD=(streamlit run src/dashboard.py --server.headless true
  --server.address "$DASHBOARD_ADDRESS" --server.port "$DASHBOARD_PORT" --browser.gatherUsageStats false)
if $FOREGROUND; then
  DEMO_ENV+=(PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1)        # read-only image; logs straight to stdout
  # Bounded: past 64 open connections the API answers 503 instead of queueing (the public gate in backend/main.py
  # bounds the expensive requests more tightly).  No file watching, no developer toolbar, no error details.
  API_CMD+=(--limit-concurrency 64 --timeout-keep-alive 5 --timeout-graceful-shutdown 5 --no-server-header)
  DASHBOARD_CMD+=(--server.fileWatcherType none --server.runOnSave false --client.toolbarMode viewer
    --client.showErrorDetails none --server.maxUploadSize 1 --server.maxMessageSize 16
    --server.enableXsrfProtection true --server.enableCORS true)
fi

# http_ok PORT PATH: true if http://127.0.0.1:PORT/PATH answers 200.  Pure bash, no process is started: under a
# container CPU limit, a polling loop that launched an interpreter every half second slowed the very startup it
# was waiting for.
http_ok() {
  local status=""
  exec 3<>"/dev/tcp/127.0.0.1/$1" 2>/dev/null || return 1
  printf 'GET %s HTTP/1.0\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n' "$2" >&3
  read -r -t 3 _ status _ <&3 || status=""
  exec 3<&- 3>&-
  [[ "$status" == "200" ]]
}

if [[ "$HEALTHCHECK" == true ]]; then           # container health: both processes answer
  http_ok "$API_PORT" /health && http_ok "$DASHBOARD_PORT" /_stcore/health
  exit $?
fi

# wait_until_ready NAME PID PORT PATH SECONDS: poll the local URL until it answers 200, failing fast if the process
# exits.
wait_until_ready() {
  local name=$1 pid=$2 port=$3 path=$4 seconds=$5 i
  for ((i = 0; i < seconds * 2; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then
      if $FOREGROUND; then
        echo "$name exited during startup (its output is above)." >&2
      else
        echo "$name exited during startup. Last log lines:" >&2
        tail -n 20 "$PID_DIR/$name.log" >&2
      fi
      return 1
    fi
    if http_ok "$port" "$path"; then
      return 0
    fi
    sleep 0.5
  done
  if $FOREGROUND; then
    echo "$name did not become ready within ${seconds}s" >&2
  else
    echo "$name did not become ready within ${seconds}s; see $PID_DIR/$name.log" >&2
  fi
  return 1
}

# All demo state (fictional portfolio, shortlist, startup scan, database) lives in the API's memory and is built
# before the API answers /health, so a restart is the reset. One worker: the state belongs to one process.
if $FOREGROUND; then
  API_PID="" DASHBOARD_PID=""
  stop_all() {
    trap - TERM INT
    if [[ -n "$DASHBOARD_PID" ]]; then kill -TERM "$DASHBOARD_PID" 2>/dev/null || true; fi
    if [[ -n "$API_PID" ]]; then kill -TERM "$API_PID" 2>/dev/null || true; fi
    wait 2>/dev/null || true
  }
  trap 'echo "[demo] stopping"; stop_all; exit 0' TERM INT

  echo "[demo] starting the API on 127.0.0.1:$API_PORT (read-only public mode: ${DEMO_PUBLIC:-false}); building the demo state"
  "${DEMO_ENV[@]}" "${API_CMD[@]}" &
  API_PID=$!
  wait_until_ready api "$API_PID" "$API_PORT" /health 120 || { stop_all; exit 1; }

  echo "[demo] starting the dashboard on $DASHBOARD_ADDRESS:$DASHBOARD_PORT"
  "${DEMO_ENV[@]}" API_URL="http://127.0.0.1:$API_PORT" "${DASHBOARD_CMD[@]}" &
  DASHBOARD_PID=$!
  wait_until_ready dashboard "$DASHBOARD_PID" "$DASHBOARD_PORT" /_stcore/health 60 \
    || { stop_all; exit 1; }
  echo "[demo] ready"

  # Whichever process exits first ends the demo: the other is stopped and the script exits non-zero, so a restart
  # policy (or the operator) starts a fresh, complete demo instead of leaving half of it running.
  status=0
  wait -n "$API_PID" "$DASHBOARD_PID" || status=$?
  echo "[demo] a demo process exited (status $status); stopping the other" >&2
  stop_all
  exit $(( status == 0 ? 1 : status ))
fi

PID_DIR=".run_demo"
mkdir -p "$PID_DIR"

echo "== Starting API (http://127.0.0.1:$API_PORT, docs at /docs) and building the demo state =="
"${DEMO_ENV[@]}" nohup "${API_CMD[@]}" > "$PID_DIR/api.log" 2>&1 &
API_PID=$!
echo "$API_PID" > "$PID_DIR/api.pid"
wait_until_ready api "$API_PID" "$API_PORT" /health 120 || exit 1

echo "== Starting dashboard (http://localhost:$DASHBOARD_PORT) =="
"${DEMO_ENV[@]}" API_URL="http://localhost:$API_PORT" nohup "${DASHBOARD_CMD[@]}" > "$PID_DIR/dashboard.log" 2>&1 &
DASHBOARD_PID=$!
echo "$DASHBOARD_PID" > "$PID_DIR/dashboard.pid"
wait_until_ready dashboard "$DASHBOARD_PID" "$DASHBOARD_PORT" /_stcore/health 60 \
  || { kill "$API_PID" 2>/dev/null; exit 1; }

echo ""
echo "Demo up (offline, synthetic data). API: http://localhost:$API_PORT/docs   Dashboard: http://localhost:$DASHBOARD_PORT"
echo "Logs: $PID_DIR/api.log, $PID_DIR/dashboard.log"
echo "Stop with: kill \$(cat $PID_DIR/api.pid) \$(cat $PID_DIR/dashboard.pid)"
