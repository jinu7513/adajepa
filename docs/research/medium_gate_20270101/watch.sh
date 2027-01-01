#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
work=$HOME/adajepa-visual-robustness/medium_gate01
if [[ ${1:-} == once ]];then
 ../replication_20261227_2156/cpu "$PWD/report.py"
 exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
 flock -w 100 9
 branch=research/paper-b-predictor-compatible
 test "$(git branch --show-current)" = "$branch"
 files=(*.py *.sh *.md *.csv *.json)
 git add -f -- "${files[@]}"
 git diff --cached --check -- "${files[@]}"
 if ! git diff --cached --quiet -- "${files[@]}";then
  git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "PointMaze Medium D0 reproduction checks and conditional seed zero fits" -- "${files[@]}"
 fi
 git push origin HEAD:refs/heads/"$branch"
 git rev-parse HEAD
 test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/"$branch"|cut -f1)"
 exit
fi
exec 8>"$work/monitor.lock"
flock -n 8
while true;do
 sleep 7200
 date -Is
 if bash watch.sh once && ! tmux has-session -t '=medium01_1' 2>/dev/null && ! tmux has-session -t '=medium01_2' 2>/dev/null;then break;fi
done
