#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
cpu=../replication_20261227_2156/cpu
for script in response stats cross figure verify;do
 "$cpu" "$PWD/$script.py"
done
