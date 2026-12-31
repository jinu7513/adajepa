#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
work=$HOME/adajepa-visual-robustness/priority31
export SOURCE_DATE_EPOCH=1798718400
if [[ ${1:-} == once ]];then
 bash compute.sh
 bash gradients.sh
 "$cpu" "$PWD/independent.py"
 "$cpu" "$PWD/health31.py"
 "$cpu" "$PWD/analyze.py"
 "$cpu" "$PWD/../attenuation_20261228_0707/refresh.py" "$PWD"
 "$cpu" "$PWD/collect.py"
 "$cpu" "$PWD/seedstats.py"
 "$cpu" "$PWD/status31.py"
 bash publish.sh
 exit
fi
exec 8>"$work/watch.lock"
flock -n 8
while true;do
 sleep 7200
 date -Is
 if bash watch.sh once && grep -q '"complete": true' deployment_validation.json && grep -q '^S7-late,0,redBlock' control_minus_on.csv && grep -q '^S4 to S5,2,panel16' residual.csv && ! tmux has-session -t '=pb27_follow' 2>/dev/null;then break;fi
done
