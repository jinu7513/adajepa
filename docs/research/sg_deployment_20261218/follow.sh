#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
root="$HOME/adajepa-visual-robustness"
exec 8>"$root/sg18/follow.lock"
flock -n 8
while true; do
 if bash refresh.sh --publish && grep -q '"primary_complete": true' validation.json && grep -q 'S7-SG,H1\|S7-SG,.*H1' diagnostics.csv && grep -q 'prepared' schedule.csv; then exit 0; fi
 sleep 7200
done
