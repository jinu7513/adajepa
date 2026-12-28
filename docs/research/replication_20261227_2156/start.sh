#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
exec "$HOME/.venvs/adajepa/bin/python" -u worker.py >>"$HOME/adajepa-visual-robustness/rep27/worker.log" 2>&1
