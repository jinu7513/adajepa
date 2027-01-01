#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
T=$HOME/adajepa-visual-robustness/boundary01
if [[ ${1:-} == once ]];then
 ../replication_20261227_2156/cpu "$PWD/summary01.py"
 exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
 flock -w 100 9
 branch=research/paper-b-predictor-compatible
 test "$(git branch --show-current)" = "$branch"
 files=(*.py *.sh *.md *.csv *.json *.png)
 git add -f -- "${files[@]}"
 git diff --cached --check -- "${files[@]}"
 if ! git diff --cached --quiet -- "${files[@]}";then
  git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "PushT matched black contour and real-time appearance monitoring" -- "${files[@]}"
 fi
 git push origin HEAD:refs/heads/"$branch"
 git rev-parse HEAD
 test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/"$branch"|cut -f1)"
 exit
fi
exec 8>"$T/monitor.lock"
flock -n 8
while true;do
 sleep 7200
 date -Is
 if bash watch.sh once && grep -q 'Validated 24/24' STATUS.md;then break;fi
done
