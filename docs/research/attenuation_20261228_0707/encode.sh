#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
c=$HOME/adajepa-visual-robustness/attenuation_0707
"$cpu" "$PWD/features28.py" render >"$c/render.log" 2>&1
seq 0 17 | xargs -P18 -n1 bash -c '"$0" "$1/features28.py" "$3" >"$2/enc$3.log" 2>&1' "$cpu" "$PWD" "$c"
