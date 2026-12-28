#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
flock -w 100 9
branch=research/paper-b-predictor-compatible
test "$(git branch --show-current)" = "$branch"
git add -f -- *.csv *.json *.py *.md *.png *.sh cpu
git diff --cached --check -- .
if ! git diff --cached --quiet -- .; then
 git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "Paper B replication evidence and gated decision experiments" -- .
fi
git push origin HEAD:refs/heads/"$branch"
git ls-remote origin refs/heads/"$branch"
