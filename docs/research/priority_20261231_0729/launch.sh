#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
work=$HOME/adajepa-visual-robustness/priority31
if [[ ! -e repair.json ]];then "$cpu" "$PWD/repair.py" audit;fi
for g in 1 2;do
 tmux has-session -t "=p31_eval$g" 2>/dev/null || tmux new-session -d -s "p31_eval$g" "bash -c 'cd $PWD; $cpu $PWD/repair.py $g >>$work/eval$g.log 2>&1'"
done
