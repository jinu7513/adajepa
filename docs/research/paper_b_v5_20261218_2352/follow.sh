#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
work="$HOME/adajepa-visual-robustness/v5_2352"
exec 7>"$work/follow.lock"
flock -n 7
while true; do
 sleep 7200
 if ! tmux has-session -t =v5_curves 2>/dev/null; then ./cpu curves.py || echo "curve check failed"; fi
 if [[ -f ../mechanisms_2026-12-15/endpoint_S7-SG.csv ]] && ! grep -q '^S7-SG,' decision_starts.csv; then
   ./cpu decision.py && ./cpu validate5.py || continue
 fi
 if [[ -f ../mechanisms_2026-12-15/endpoint_S7-SG.csv ]] && ! tmux has-session -t =v5_physcolor 2>/dev/null && ! grep -q '^S7-SG,H1,' physical_probes.csv; then
   tmux new-session -d -s v5_physcolor "cd $PWD && (./cpu physical_color.py && ./cpu physical5.py) >>$work/pc.log 2>&1"
 fi
 if bash refresh.sh --publish && grep -q '^all,panel,' color_paired.csv && grep -q '^Cross-Same,specificity' deployment_contrasts.csv && grep -q '^1+2,CS,redBlock' replication.csv && grep -q '^S7-SG,H1,' physical_probes.csv; then exit 0; fi
done
