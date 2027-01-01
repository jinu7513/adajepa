#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
m=$HOME/adajepa-point-maze
k=$HOME/adajepa-visual-robustness/medium_gate01
export CUDA_VISIBLE_DEVICES='' LP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy
export PYTHONPATH=$PWD/../pointmaze_replication_20261228_0235/upstream MPLCONFIGDIR=$k/mpl
bash "$m/maze_python.sh" "$PWD/evaluate.py" tasks >"$k/tasks.log" 2>&1
for model in release D0;do
 for mode in ${MODES:-frozen adaptive};do
  t=$k/smoke_${model}_$mode
  mkdir -p "$t"
  SMOKE01="$t" nice -n 14 bash "$m/maze_python.sh" "$PWD/evaluate.py" "$model" "$mode" 100 >"$t/log" 2>&1 &
 done
done
wait
