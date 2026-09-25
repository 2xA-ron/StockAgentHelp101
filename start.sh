#!/usr/bin/env bash
# One-command launcher for StockHelpAgent101:
# brings up postgres/redis, the FastAPI backend, and the Streamlit dashboard.
set -euo pipefail
cd "$(dirname "$0")"

PID_DIR=".run"
mkdir -p "$PID_DIR"

echo "== Starting postgres/redis (docker) =="
docker compose up -d postgres redis

echo "== Waiting for postgres to accept connections =="
for i in $(seq 1 30); do
  if docker exec stockhelpagent_postgres pg_isready -U postgres >/dev/null 2>&1; then
    break
  fi
  sleep 1
done

source venv/bin/activate

# Load .env (for API_KEY, etc.) into this shell so both child processes inherit it.
if [ -f .env ]; then
  set -a
  source .env
  set +a
fi
if [ -z "${API_KEY:-}" ]; then
  echo "ERROR: API_KEY is not set in .env. Generate one with:"
  echo '  python3 -c "import secrets; print(secrets.token_urlsafe(32))"'
  exit 1
fi

API_PORT=8010

echo "== Starting API (http://127.0.0.1:$API_PORT, docs at /docs) =="
# Bound to loopback only -- not reachable from the LAN.
nohup uvicorn backend.main:app --host 127.0.0.1 --port "$API_PORT" > "$PID_DIR/api.log" 2>&1 &
echo $! > "$PID_DIR/api.pid"

echo "== Starting dashboard (http://localhost:8501) =="
API_URL="http://localhost:$API_PORT" nohup streamlit run src/dashboard.py --server.headless true --server.address 127.0.0.1 > "$PID_DIR/dashboard.log" 2>&1 &
echo $! > "$PID_DIR/dashboard.pid"

echo "== Starting monitor (scans holdings + watchlist for cheap-and-heating-up news) =="
nohup python -u -m src.monitor > "$PID_DIR/monitor.log" 2>&1 &
echo $! > "$PID_DIR/monitor.pid"

sleep 2
echo ""
echo "Up. API: http://localhost:$API_PORT/docs   Dashboard: http://localhost:8501"
echo "Logs: $PID_DIR/api.log, $PID_DIR/dashboard.log, $PID_DIR/monitor.log"
echo "Stop with: ./stop.sh"
