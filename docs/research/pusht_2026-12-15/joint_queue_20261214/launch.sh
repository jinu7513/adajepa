#!/bin/bash
set -eu
cd "$(dirname "$0")"
P=$HOME/.venvs/adajepa/bin/python
"$P" - <<'PY'
import json
from pathlib import Path
jobs=json.loads(Path('pusht_joint_training_seeds_jobs.json').read_text())
assert len(jobs)==28 and len({j['id'] for j in jobs})==28
assert all(j['family']=='pusht_joint' and 'joint_training_seeds_20261214' in j['completion'] for j in jobs)
PY
for gpu in 1 2; do
 name="pusht_joint14_gpu$gpu"
 if ! tmux has-session -t "$name" 2>/dev/null; then
 tmux new-session -d -s "$name" -c "$PWD" "exec $P -u $PWD/worker.py --gpu $gpu >> $PWD/worker$gpu.log 2>&1"
 fi
done
