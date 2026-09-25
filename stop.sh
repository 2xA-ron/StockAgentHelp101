#!/usr/bin/env bash
# Stops the API and dashboard processes started by start.sh.
# Postgres/redis are left running (cheap, and other tools may use them);
# pass --all to also stop those containers.
set -uo pipefail
cd "$(dirname "$0")"

PID_DIR=".run"

for name in api dashboard monitor; do
  pid_file="$PID_DIR/$name.pid"
  if [ -f "$pid_file" ]; then
    pid=$(cat "$pid_file")
    if kill "$pid" 2>/dev/null; then
      echo "Stopped $name (pid $pid)"
    else
      echo "$name not running (stale pid $pid)"
    fi
    rm -f "$pid_file"
  else
    echo "$name was not started by start.sh (no pid file)"
  fi
done

if [ "${1:-}" = "--all" ]; then
  echo "== Stopping postgres/redis =="
  docker compose stop postgres redis
fi
