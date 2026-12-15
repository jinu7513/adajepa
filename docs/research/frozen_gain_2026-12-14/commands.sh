#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 SDL_VIDEODRIVER=dummy CUDA_VISIBLE_DEVICES=''
python_bin="$HOME/.venvs/adajepa/bin/python"
"$python_bin" audit.py
# Only this inference pass needs an idle GPU 0. Skip when retaining verified temporal CSVs.
CUDA_VISIBLE_DEVICES=0 "$python_bin" temporal.py
"$python_bin" candidates.py
"$python_bin" aggregate.py
"$python_bin" validate.py
"$python_bin" plots.py
