#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
T=$HOME/adajepa-visual-robustness/inverse0101
while true;do
 bash runprobes.sh
 test $(find "$T" -name 'probes_??_?.csv'|wc -l) -lt 32 || break
 sleep 10
done
