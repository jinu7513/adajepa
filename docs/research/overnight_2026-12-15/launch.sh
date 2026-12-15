#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 SDL_VIDEODRIVER=dummy WANDB_MODE=offline MPLBACKEND=Agg
mkdir -p logs
exec "$HOME/.venvs/adajepa/bin/python" -u worker15.py >>logs/worker.log 2>&1
