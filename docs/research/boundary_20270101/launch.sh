#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
T=$HOME/adajepa-visual-robustness/boundary01
for g in 1 2;do
 tmux has-session -t "=boundary01_$g" 2>/dev/null || tmux new-session -d -s boundary01_$g "cd $PWD; ../replication_20261227_2156/cpu $PWD/run01.py $g >>$T/eval$g.log 2>&1"
done
