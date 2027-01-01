#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export INV=$PWD ROOT=$HOME/adajepa-visual-robustness/inverse0101
test -f freeze.json
exec 9>"$ROOT/extract.lock"
flock -n 9
for g in C S D; do for s in 1 2 0; do for n in 4 5 6 7;do
 if grep -q "^${g}${n},$s,.*pass," inventory.csv;then echo "$g$n $s";fi
done;done;done | xargs -P 16 -n 2 bash -c '"$INV/../replication_20261227_2156/cpu" "$INV/encode.py" "$1" "$2" > "$ROOT/enc_$1_$2.log" 2>&1' _
