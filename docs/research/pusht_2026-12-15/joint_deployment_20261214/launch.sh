#!/bin/bash
set -eu
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline SDL_VIDEODRIVER=dummy OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
exec "$HOME/.venvs/adajepa/bin/python" -u deploy.py run >>worker.log 2>&1
