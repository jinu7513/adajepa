#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export INV=$PWD ROOT=$HOME/adajepa-visual-robustness/inverse0101
for g in C S D; do for s in 0 1 2; do for n in 4 5 6 7;do
 if test -f "$ROOT/${g}${n}_${s}_redBlock.json" && ! test -f "$ROOT/probes_${g}${n}_${s}.csv";then echo "$g$n $s";fi
done;done;done | xargs -r -P 6 -n 2 bash -c '"$INV/../replication_20261227_2156/cpu" "$INV/probes.py" "$1" "$2" > "$ROOT/probe_$1_$2.log" 2>&1' _
