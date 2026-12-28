#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
while tmux has-session -t '=pb27_gpu0' 2>/dev/null; do sleep 60; done
./cpu reconcile.py || echo 'Review earlier validations'
./cpu schedule.py admit
exec bash start.sh
