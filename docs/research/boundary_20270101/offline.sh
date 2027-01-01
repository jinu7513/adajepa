#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
T=$HOME/adajepa-visual-robustness/boundary01
for i in 0 1 2 3;do "$cpu" "$PWD/h1.py" render "$i" >"$T/bank$i.log" 2>&1 & done
wait
for i in {0..14};do test -e "$T/bank$i.npz";done
for i in 0 1 2;do
 for m in S7 C7;do "$cpu" "$PWD/h1.py" "$m" "$i" >"$T/h1_${m}_$i.log" 2>&1 & done
done
wait
