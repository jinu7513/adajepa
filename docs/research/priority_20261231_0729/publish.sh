#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
flock -w 100 9
branch=research/paper-b-predictor-compatible
test "$(git branch --show-current)" = "$branch"
files=(*.py *.sh *.md *.csv *.json *.png *.pdf)
git add -f -- "${files[@]}"
git diff --cached --check -- "${files[@]}"
if ! git diff --cached --quiet -- "${files[@]}";then
 git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "PushT deployment recovery and matched skip-gradient evidence" -- "${files[@]}"
fi
git push origin HEAD:refs/heads/"$branch"
git rev-parse HEAD
test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/"$branch"|cut -f1)"
