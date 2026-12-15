set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 OMP_NUM_THREADS=2 SDL_VIDEODRIVER=dummy
P="$HOME/.venvs/adajepa/bin/python"
"$P" gate.py
if [ "${ENCODE:-0}" = 1 ]; then
 CUDA_VISIBLE_DEVICES=0 "$P" -u encode.py
fi
"$P" -m unittest -v test_metrics
"$P" -u audit.py
"$P" report.py
