#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
O="$HOME/adajepa-visual-robustness/rep27"
if [ "${1:-}" = once ]; then
  ./cpu reconcile.py || echo "Review prior validation error"
  ./cpu inventory.py
  ./cpu current.py
  ./cpu health.py || echo "Incomplete health refresh, retaining verified tables"
  ./cpu probe_stats.py
  ./cpu expansion.py
  ./cpu results.py
  ./cpu sensitivity.py
  ./cpu snapshot.py
  ./cpu status27.py
  bash publish.sh
  exit
fi
exec 8>"$O/monitor.lock"
flock -n 8 || exit 1
while true; do
  date -Is
  if bash monitor.sh once; then
    if ! tmux has-session -t '=pb27_follow' 2>/dev/null && ! tmux has-session -t '=pb27_gpu0' 2>/dev/null; then break; fi
  fi
  sleep 7200
done
