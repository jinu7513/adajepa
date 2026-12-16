#!/bin/bash
set -eu
d=$HOME/adajepa-visual-robustness/residual_dr_v3_0301
./cpu curves.py -2
for k in 0 1 2 3 4 5;do ./cpu curves.py "$k" >"$d/curves$k.log" 2>&1 & done
wait
./cpu curves.py
