#!/usr/bin/env bash
# Checks that StockHelp//101 is actually working end to end.  Exit code 1 if anything FAILs.
# PASS = fine, WARN = works but degraded / needs attention, FAIL = broken.
cd "$(dirname "$0")"
API_PORT=8010
API="http://127.0.0.1:$API_PORT"
KEY=$(grep -E '^API_KEY=' .env 2>/dev/null | head -1 | cut -d= -f2-)
FAILS=0

pass() { printf "  \033[32mPASS\033[0m  %s\n" "$1"; }
warn() { printf "  \033[33mWARN\033[0m  %s\n" "$1"; }
fail() { printf "  \033[31mFAIL\033[0m  %s\n" "$1"; FAILS=$((FAILS+1)); }
jget() { python3 -c "import sys,json; d=json.load(sys.stdin); print($1)" 2>/dev/null; }
api()  { curl -s -m "${2:-30}" -H "X-API-Key: $KEY" "$API$1"; }

echo "Infrastructure"
for c in stockhelpagent_postgres stockhelpagent_redis; do
  if [ "$(docker inspect -f '{{.State.Running}}' $c 2>/dev/null)" = "true" ]; then pass "$c running"; else fail "$c is not running (./start.sh)"; fi
done
docker exec stockhelpagent_postgres pg_isready -U postgres >/dev/null 2>&1 && pass "postgres accepts connections" || fail "postgres not accepting connections"

echo "Services"
[ -n "$KEY" ] && pass "API_KEY is set in .env" || fail "API_KEY missing from .env"
h=$(curl -s -m 5 "$API/health")
[ "$h" = '{"status":"ok"}' ] && pass "API healthy on :$API_PORT" || fail "API not responding on :$API_PORT (see .run/api.log)"
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$API/portfolio/status")
[ "$code" = "401" ] && pass "API rejects requests without a key (401)" || fail "API auth: expected 401 without a key, got $code"
code=$(curl -s -m 10 -o /dev/null -w '%{http_code}' -H "X-API-Key: $KEY" "$API/portfolio/status")
[ "$code" = "200" ] && pass "API accepts the key" || fail "API rejected the key (HTTP $code)"
code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8501)
[ "$code" = "200" ] && pass "dashboard up on :8501" || fail "dashboard not responding on :8501 (see .run/dashboard.log)"
ss -tln 2>/dev/null | grep -E ":($API_PORT|8501) " | grep -qv "127.0.0.1" && fail "a service is listening beyond localhost" || pass "services bound to localhost only"

echo "Monitor"
pid=$(cat .run/monitor.pid 2>/dev/null)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then
  pass "monitor process running (pid $pid)"
  last=$(grep -E '^\[monitor\] [0-9]{4}-' .run/monitor.log 2>/dev/null | tail -1)
  if [ -z "$last" ]; then
    warn "monitor has not finished its first scan yet (watch .run/monitor.log)"
  else
    ts=$(echo "$last" | sed -E 's/^\[monitor\] ([^ ]+) .*/\1/')
    age=$(( ( $(date +%s) - $(date -d "$ts" +%s 2>/dev/null || echo 0) ) / 60 ))
    [ "$age" -le 90 ] && pass "last scan ${age} min ago: $(echo "$last" | sed -E 's/^\[monitor\] [^ ]+ //')" || warn "last scan was ${age} min ago (expected every ~30)"
  fi
  grep -q "scan failed" .run/monitor.log 2>/dev/null && warn "monitor logged scan failures: $(grep 'scan failed' .run/monitor.log | tail -1)"
else
  fail "monitor is not running (./start.sh)"
fi

sl=$(api "/monitor/shortlist" 30 | jget "'%d %s' % (len(d['candidates']), d['age_hours'])")
if [ -z "$sl" ] || [ "${sl%% *}" = "0" ]; then warn "underdog shortlist not built yet (the monitor builds it on its first run, a few minutes)"
else pass "underdog shortlist: ${sl%% *} candidates, ${sl##* }h old"; fi

if [ -f .cache/evidence.json ]; then
  ev=$(python3 -c "import json; d=json.load(open('.cache/evidence.json')); print('%d events, verdict %s' % (d['pattern']['n'], d['verdict']))" 2>/dev/null)
  age=$(( ( $(date +%s) - $(stat -c %Y .cache/evidence.json) ) / 86400 ))
  [ "$age" -le 9 ] && pass "historical evidence study: $ev (${age}d old)" || warn "historical evidence study is ${age} days old (the monitor refreshes it weekly)"
else warn "historical evidence study not built yet (the monitor builds it on its first run, about a minute)"; fi

if [ -f .cache/return_model.json ]; then
  ml=$(python3 -c "import json; d=json.load(open('.cache/return_model.json')); e=d.get('evaluation',{}); print('verdict %s, rank IC %s, t %s' % (d.get('verdict'), e.get('mean_rank_ic'), e.get('ic_t_stat')))" 2>/dev/null)
  age=$(( ( $(date +%s) - $(stat -c %Y .cache/return_model.json) ) / 86400 ))
  [ "$age" -le 17 ] && pass "return model: $ml (${age}d old)" || warn "return model is ${age} days old (the monitor retrains it every 14)"
else warn "return model not trained yet (the monitor trains it on its first run, a couple of minutes)"; fi

echo "Data"
d=$(api "/chart/SPY" 60 | jget "d['status'], len(d.get('dates', []))")
[ "${d%% *}" = "ok" ] && pass "prices: SPY chart ($d points)" || fail "price data failed (yfinance)"
n=$(api "/news/SPY" 60 | jget "d['status'], len(d.get('headlines', []))")
[ "${n%% *}" = "ok" ] && pass "news: SPY headlines ($n)" || fail "news feed failed"
a=$(api "/alerts" | jget "'%d stored' % len(d)")
[ -n "$a" ] && pass "alerts store readable ($a)" || fail "alerts endpoint failed"

echo "Portfolio"
src=$(api "/portfolio/status" | jget "d['active_source']")
case "$src" in
  robinhood) pass "Robinhood session live (read-only)";;
  manual)    warn "Robinhood session not active; using your manual portfolio (re-login: python -m src.robinhood_reader --login)";;
  *)         warn "no portfolio connected: enter holdings in the dashboard sidebar or log in to Robinhood";;
esac

echo
if [ $FAILS -eq 0 ]; then printf "\033[32mAll required checks passed.\033[0m\n"; else printf "\033[31m%d check(s) failed.\033[0m\n" $FAILS; exit 1; fi
