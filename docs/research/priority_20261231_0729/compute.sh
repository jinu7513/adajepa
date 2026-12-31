#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
work=$HOME/adajepa-visual-robustness/priority31
export PYGAME_HIDE_SUPPORT_PROMPT=1
"$cpu" "$PWD/design.py" | grep -E '^[SC][67](-SG|-late)? [0-2] [0-9]+$' | sort -k3,3nr | xargs -r -P4 -n3 bash -c '"$0" "$1/latent.py" "$3" "$4" "$5" >"$2/cpu_$3_$4_$5.log" 2>&1' "$cpu" "$PWD" "$work"
