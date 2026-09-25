#!/usr/bin/env bash
# One-command launcher for the public DEMO of StockHelpAgent101:
# fully offline, synthetic data, no Docker/Postgres/Redis and no real credentials required.
set -euo pipefail
cd "$(dirname "$0")"

PID_DIR=".run_demo"
mkdir -p "$PID_DIR"

source venv/bin/activate

# Demo mode is fully self-contained: it never sources the real .env (this checkout may also be
# running a real, non-demo instance with real credentials/DB), so every var it needs is exported
# explicitly here instead.
export DEMO_MODE=true
export API_KEY="${API_KEY:-demo-only-not-a-secret-change-me}"
export SEC_USER_AGENT="StockHelpAgent101 Demo demo@example.com"
unset DATABASE_URL REDIS_URL ROBINHOOD_USERNAME ROBINHOOD_PASSWORD NTFY_URL HF_TOKEN GITHUB_TOKEN NEWS_API_KEY

python scripts/seed_demo_portfolio.py

# Dedicated ports so the demo never collides with a real instance on 8010/8501.
API_PORT=8011
DASHBOARD_PORT=8511

echo "== Starting API (http://127.0.0.1:$API_PORT, docs at /docs) =="
DEMO_MODE=true nohup uvicorn backend.main:app --host 127.0.0.1 --port "$API_PORT" > "$PID_DIR/api.log" 2>&1 &
echo $! > "$PID_DIR/api.pid"

echo "== Starting dashboard (http://localhost:$DASHBOARD_PORT) =="
DEMO_MODE=true API_URL="http://localhost:$API_PORT" nohup streamlit run src/dashboard.py --server.headless true --server.address 127.0.0.1 --server.port "$DASHBOARD_PORT" > "$PID_DIR/dashboard.log" 2>&1 &
echo $! > "$PID_DIR/dashboard.pid"

sleep 2
echo ""
echo "Demo up (offline, synthetic data). API: http://localhost:$API_PORT/docs   Dashboard: http://localhost:$DASHBOARD_PORT"
echo "Logs: $PID_DIR/api.log, $PID_DIR/dashboard.log"
echo "Stop with: kill \$(cat $PID_DIR/api.pid) \$(cat $PID_DIR/dashboard.pid)"
