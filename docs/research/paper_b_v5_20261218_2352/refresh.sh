#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
work="$HOME/adajepa-visual-robustness"
exec 8>"$work/v5_2352/refresh.lock"
flock -n 8
for stage in report aggregate horizon sweep status5 figures; do ./cpu "$stage.py"; done
if [[ "${1:-}" != --publish ]]; then exit 0; fi
exec 9>"$work/mechanisms15/publisher.lock"
flock -w 180 9
branch=research/paper-b-predictor-compatible
test "$(git branch --show-current)" = "$branch"
test "$(git remote get-url --push origin)" = https://github.com/jinu7513/adajepa.git
files=(*.csv *.png *.json)
git add -f -- "${files[@]}"
git diff --cached --check -- "${files[@]}"
if ! git diff --cached --quiet -- "${files[@]}"; then
 git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm 'Refresh validated v5 evidence and availability' -- "${files[@]}"
fi
git push origin "HEAD:refs/heads/$branch"
