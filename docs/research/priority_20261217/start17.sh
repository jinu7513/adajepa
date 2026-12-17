#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' SDL_VIDEODRIVER=dummy WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
A=$HOME/adajepa-visual-robustness/priority17
P=$HOME/.venvs/adajepa/bin/python
for g in 1 2 0; do
 session="pb17_gpu$g"
 if ! tmux has-session -t "=$session" 2>/dev/null; then
  tmux new-session -d -s "$session" -c "$PWD" "exec env CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy WANDB_MODE=offline $P -u handover17.py $g >>$A/gpu$g.log 2>&1"
 fi
done
