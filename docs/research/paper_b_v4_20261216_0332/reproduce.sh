#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES=''
./cpu archive_check.py
./cpu test_instrument.py
./cpu check_launch.py
./cpu versioned_queue.py
./cpu sidecar.py --test
./cpu replay4.py C6
./cpu paints.py
./cpu profile4.py
./cpu scenes.py
./cpu calibration.py
for m in C7 S7 D7; do ./cpu infer4.py "$m"; done
for m in C3 C7; do for part in 0 1; do ./cpu five4.py "$m" "$part"; done; done
for m in source C7 S7; do ./cpu paths4.py "$m"; done
for script in curves4 collect4 probes4 extend4 colors4 costs4 audit4 train_pixels future4 summarize4 plots4 verify4; do ./cpu "$script.py"; done
