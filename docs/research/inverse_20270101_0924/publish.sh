#!/bin/bash
set -euo pipefail
cd "$(dirname "$(realpath "$0")")"
T=$HOME/adajepa-visual-robustness/inverse0101
cpu=../replication_20261227_2156/cpu
if [[ ${1:-} == once ]]; then
 "$cpu" "$PWD/follow.py" update
 "$cpu" "$PWD/verify.py"
 exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
 flock -w 100 9
 branch=research/paper-b-predictor-compatible
 test "$(git branch --show-current)" = "$branch"
 files=(*.py *.md *.txt *.csv *.csv.gz *.json *.sh inverse_effects.pdf inverse_effects.png)
 git add -f -- "${files[@]}"
 git diff --cached --check -- "${files[@]}"
 if ! git diff --cached --quiet -- "${files[@]}";then
  git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "PushT inverse replication across decoding, physical prediction and adaptive control" -- "${files[@]}"
 fi
 git push origin HEAD:refs/heads/"$branch"
 git rev-parse HEAD
 test "$(git rev-parse HEAD)" = "$(git ls-remote origin refs/heads/"$branch"|cut -f1)"
 exit
fi
exec 8>"$T/publisher.lock"
flock -n 8
while true;do
 sleep 7200
 date -Is
 if bash publish.sh once && "$cpu" "$PWD/follow.py" done;then break;fi
done
