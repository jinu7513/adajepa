#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 CUDA_VISIBLE_DEVICES='' SDL_VIDEODRIVER=dummy WANDB_MODE=offline PYTHONDONTWRITEBYTECODE=1
exec nice -n 15 ionice -c3 "$HOME/.venvs/adajepa/bin/python" -u "$@"
