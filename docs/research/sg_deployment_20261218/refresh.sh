#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python_path="$HOME/.venvs/adajepa/bin/python"
for file in deployment offline validate memo; do "$python_path" "$file.py"; done
if [[ "${1:-}" != --publish ]]; then exit 0; fi
exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
flock -w 120 9
branch=research/paper-b-predictor-compatible
test "$(git branch --show-current)" = "$branch"
test "$(git remote get-url --push origin)" = https://github.com/jinu7513/adajepa.git
files=(DECISION.md diagnostics.csv effects.csv geometry.csv interaction.csv ranking.csv ranking_starts.csv readout.csv schedule.csv success.csv tasks.csv validation.json)
git add -f -- "${files[@]}"
git diff --cached --check -- "${files[@]}"
if ! git diff --cached --quiet -- "${files[@]}"; then
 git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm 'Refresh validated skip-gradient diagnostics and matched control outcomes' -- "${files[@]}"
fi
git push origin "HEAD:refs/heads/$branch"
