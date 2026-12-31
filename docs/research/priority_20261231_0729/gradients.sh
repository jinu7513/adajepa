#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
work=$HOME/adajepa-visual-robustness/priority31
export PYGAME_HIDE_SUPPORT_PROMPT=1
"$cpu" "$PWD/grad31.py" | grep -E '^[CS]7(-SG|-late)? [0-9]+$' | xargs -r -P4 -n2 bash -c '"$0" "$1/grad31.py" "$3" "$4" >"$2/proj_$3_$4.log" 2>&1' "$cpu" "$PWD" "$work"
