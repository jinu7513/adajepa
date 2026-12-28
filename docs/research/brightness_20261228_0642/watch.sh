#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
O=$HOME/adajepa-visual-robustness/rep27
exec 8>"$O/brightness_monitor.lock"
flock -n 8 || exit 1
refresh() {
  local finished=0 state cell j
  local body='# PushT 청록색 deployment'
  for cell in S7_0_H195V60 S7_0_H195V90 C7_0_H195V60 C7_0_H195V90;do
    j=$O/jobs/$cell
    if test -f "$j/done.json" && test -f "$j/verified.json";then state=검증완료;finished=$((finished+1))
    elif test -f "$j/failed.json";then state=검토필요;finished=$((finished+1))
    elif test -f "$j/active.json";then state=실행중
    else state=예약;fi
    body+=$'\n\n- '"$cell · $state"
  done
  if test -s success.csv;then body+=$'\n\n[성공률과 대응 비교](success.csv) · [과제별 결과](outcomes.csv)';fi
  printf '%s\n' "$body" > STATUS.md
  (
    set -e
    exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
    flock -w 100 9
    branch=research/paper-b-predictor-compatible
    test "$(git branch --show-current)" = "$branch"
    files=(PLAN.md README.md STATUS.md pilot.py run.py reserve.py watch.sh offline.csv admission.json preflight.json)
    if test -s success.csv;then files+=(outcomes.csv success.csv);fi
    git add -f -- "${files[@]}"
    git diff --cached --check -- "${files[@]}"
    if ! git diff --cached --quiet -- "${files[@]}";then
      git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "Paper B PushT matched cyan brightness pilot" -- "${files[@]}"
    fi
    git push origin HEAD:refs/heads/"$branch"
  )
  if ((finished==4));then touch "$O/brightness_monitor_finished";fi
}
while true; do
 date -Is
 (set -e; refresh) &
 if wait $! && test -e "$O/brightness_monitor_finished";then break;fi
 sleep 7200
done
