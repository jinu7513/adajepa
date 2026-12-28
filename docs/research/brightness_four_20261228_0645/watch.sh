#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
O="$HOME/adajepa-visual-robustness/rep27"
exec 8>"$O/brightness4_monitor.lock"
flock -n 8 || exit 1
while true;do
 date -Is
 (
 set -e
 terminal=$(../replication_20261227_2156/cpu "$PWD/combined.py")
 exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
 flock -w 100 9
 branch=research/paper-b-predictor-compatible
 test "$(git branch --show-current)" = "$branch"
 files=(PLAN.md README.md STATUS.md pilot.py run.py reserve.py watch.sh combined.py offline.csv admission.json preflight.json four_colors.csv)
 if test -s paired.csv;then files+=(matched_tasks.csv paired.csv);fi
 git add -f -- "${files[@]}"
 git diff --cached --check -- "${files[@]}"
 if ! git diff --cached --quiet -- "${files[@]}";then
  git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "Paper B PushT four-color matched brightness deployment" -- "${files[@]}"
 fi
 git push origin HEAD:refs/heads/"$branch"
 if [[ "$terminal" == 8 ]];then touch "$O/four_complete";fi
 ) &
 if wait $! && test -e "$O/four_complete";then break;fi
 sleep 7200
done
