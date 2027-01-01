#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
T=$HOME/adajepa-visual-robustness/boundary01
for m in rim12 jump ramp rim8;do ../replication_20261227_2156/cpu "$PWD/test.py" "$m" >"$T/$m.log" 2>&1 & done
wait
../replication_20261227_2156/cpu "$PWD/run01.py" freeze
