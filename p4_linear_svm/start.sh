#!/usr/bin/env bash
# Open the P4 dashboard in the browser (starts it first if it is not running).
#   ./start.sh            -> http://127.0.0.1:8807
#   ./start.sh 9000       -> another port
set -euo pipefail
cd "$(dirname "$0")"
PORT="${1:-8807}"
URL="http://127.0.0.1:${PORT}"

if [ ! -x .venv/bin/python ]; then
  echo "No .venv yet. Run ./setup.sh first." >&2
  exit 1
fi

# Already running (e.g. the p4-dashboard background service)? Just open it.
if curl -s -o /dev/null "$URL/api/runs"; then
  echo "Dashboard already running: $URL"
  xdg-open "$URL" >/dev/null 2>&1 || true
  exit 0
fi

if ! ls results/*/summary.json >/dev/null 2>&1; then
  echo "No results yet: running the experiments once (about 8 minutes)..."
  .venv/bin/python -m p4svm run --mode sample --n-jobs 2
fi

( sleep 2; xdg-open "$URL" >/dev/null 2>&1 || true ) &
echo "Dashboard: $URL   (Ctrl+C to stop)"
exec .venv/bin/python -m p4svm dashboard --port "$PORT"
