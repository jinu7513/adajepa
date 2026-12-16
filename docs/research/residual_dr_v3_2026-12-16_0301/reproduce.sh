#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
D=$HOME/adajepa-visual-robustness/residual_dr_v3_0301
mkdir -p "$D"
if [ ! -f "$D/plan.sha" ];then sha256sum PLAN.md >"$D/plan.sha";fi
sha256sum -c "$D/plan.sha"
for script in init audit3 identity small adam3;do ./cpu "$script.py";done
for model in C7 S7;do ./cpu adam3.py "$model";done
bash run_curves.sh
./cpu actions.py
./cpu perturb.py
./cpu perturb.py render
./cpu perturb.py violet
for script in tracking sampler deploy3 deferred cfgtest combine figures extras status3 verify3;do ./cpu "$script.py";done
