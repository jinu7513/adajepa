#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
test -s manifest.json
k=$HOME/adajepa-visual-robustness/medium_gate01
for g in 1 2;do
 tmux has-session -t "=medium01_$g" 2>/dev/null || tmux new-session -d -s medium01_$g "cd $PWD && PYTHONDONTWRITEBYTECODE=1 $HOME/.venvs/adajepa/bin/python -u schedule.py $g >>$k/worker$g.log 2>&1"
done
tmux has-session -t '=medium01_watch' 2>/dev/null || tmux new-session -d -s medium01_watch "cd $PWD && bash watch.sh >>$k/watch.log 2>&1"
