#!/usr/bin/env bash
# One-command launcher for the public DEMO of StockHelpAgent101:
# fully offline, synthetic data, no Docker/Postgres/Redis and no real credentials required.
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"

PID_DIR=".run_demo"
mkdir -p "$PID_DIR"

if [[ ! -x venv/bin/python ]]; then
  echo "No virtualenv found. Create it first: python -m venv venv && venv/bin/pip install -r requirements.txt" >&2
  exit 1
fi

# Dedicated ports so the demo never collides with a real instance on 8010/8501.
API_PORT=8011
DASHBOARD_PORT=8511

# Every demo process starts from an EMPTY environment plus this allowlist (env -i). Nothing exported in the
# calling shell -- a sourced .env, tokens, DATABASE_URL, a real API_KEY -- can reach the demo, and the app
# itself refuses to start if any production setting is present (src/demo_data.py), so the check cannot be
# skipped by launching differently. The API key below only gates the demo's own local API; it is not a secret.
DEMO_ENV=(env -i
  PATH="$ROOT/venv/bin:/usr/local/bin:/usr/bin:/bin"
  HOME="${HOME:-/tmp}"
  LANG="${LANG:-C.UTF-8}"
  PYTHONPATH="$ROOT"
  DEMO_MODE=true
  API_KEY="${DEMO_API_KEY:-demo-only-not-a-secret-change-me}"
  SEC_USER_AGENT="StockHelpAgent101 Demo demo@example.com"
)

# wait_until_ready NAME PID URL SECONDS: poll URL until it answers, failing fast if the process exits.
wait_until_ready() {
  local name=$1 pid=$2 url=$3 seconds=$4 i
  for ((i = 0; i < seconds * 2; i++)); do
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "$name exited during startup. Last log lines:" >&2
      tail -n 20 "$PID_DIR/$name.log" >&2
      return 1
    fi
    if "${DEMO_ENV[@]}" python -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=2)" \
        "$url" 2>/dev/null; then
      return 0
    fi
    sleep 0.5
  done
  echo "$name did not become ready within ${seconds}s; see $PID_DIR/$name.log" >&2
  return 1
}

# All demo state (fictional portfolio, shortlist, startup scan, database) lives in the API's memory and is built
# before the API answers /health, so a restart is the reset. One worker: the state belongs to one process.
echo "== Starting API (http://127.0.0.1:$API_PORT, docs at /docs) and building the demo state =="
"${DEMO_ENV[@]}" nohup uvicorn backend.main:app --host 127.0.0.1 --port "$API_PORT" --workers 1 \
  > "$PID_DIR/api.log" 2>&1 &
API_PID=$!
echo "$API_PID" > "$PID_DIR/api.pid"
wait_until_ready api "$API_PID" "http://127.0.0.1:$API_PORT/health" 120 || exit 1

echo "== Starting dashboard (http://localhost:$DASHBOARD_PORT) =="
"${DEMO_ENV[@]}" API_URL="http://localhost:$API_PORT" nohup streamlit run src/dashboard.py --server.headless true \
  --server.address 127.0.0.1 --server.port "$DASHBOARD_PORT" --browser.gatherUsageStats false \
  > "$PID_DIR/dashboard.log" 2>&1 &
DASHBOARD_PID=$!
echo "$DASHBOARD_PID" > "$PID_DIR/dashboard.pid"
wait_until_ready dashboard "$DASHBOARD_PID" "http://127.0.0.1:$DASHBOARD_PORT/_stcore/health" 60 \
  || { kill "$API_PID" 2>/dev/null; exit 1; }

echo ""
echo "Demo up (offline, synthetic data). API: http://localhost:$API_PORT/docs   Dashboard: http://localhost:$DASHBOARD_PORT"
echo "Logs: $PID_DIR/api.log, $PID_DIR/dashboard.log"
echo "Stop with: kill \$(cat $PID_DIR/api.pid) \$(cat $PID_DIR/dashboard.pid)"
