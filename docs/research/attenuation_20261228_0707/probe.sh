#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
c=$HOME/adajepa-visual-robustness/attenuation_0707
seq 0 8 | xargs -P9 -n1 bash -c '"$0" "$1/probes28.py" "$3" >"$2/probe$3.log" 2>&1' ../replication_20261227_2156/cpu "$PWD" "$c"
