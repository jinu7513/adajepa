#!/bin/bash
set -eu
cd "$(dirname "$(realpath "$0")")"
O="$HOME/adajepa-visual-robustness/rep27"
cpu=../replication_20261227_2156/cpu
if [[ ${1:-} == once ]];then
 "$cpu" "$PWD/report.py"
 if grep -q '"complete": true' validation.json;then
  "$cpu" "$PWD/verify.py" --complete
 fi
 exec 9>"$HOME/adajepa-visual-robustness/mechanisms15/publisher.lock"
 flock -w 100 9
 branch=research/paper-b-predictor-compatible
 test "$(git branch --show-current)" = "$branch"
 files=(PLAN.md STATUS.md README.md TABLE.md renderer_audit.md admission.json configs.json freeze.json images.json manifest.json parity.json validation.json aligned.png interaction.png contact.png admit.py analysis36.py check.py offline.py plots.py red_gpu.py reference.py render.py report.py run36.py smoke.py study.py verify.py recovery.py watch.sh cells.csv contrasts.csv discordance.csv h1.csv offline_join.csv outcomes.csv pilot.csv pooled.csv reconciliation.csv references.csv replication.csv smoke_C7.csv smoke_D7.csv smoke_Red.csv smoke_S7.csv summary.csv)
 if test -f gpu_check.json;then files+=(gpu_check.json);fi
 git add -f -- "${files[@]}"
 git diff --cached --check -- "${files[@]}"
 if ! git diff --cached --quiet -- "${files[@]}";then
  git -c user.name=Codex -c user.email=codex@openai.com commit --only -qm "PushT matched four-color deployment coverage and paired analyses" -- "${files[@]}"
 fi
 git push origin HEAD:refs/heads/"$branch"
 exit 0
fi
exec 8>"$O/four36_monitor.lock"
flock -n 8 || exit 1
while true;do
 date -Is
 if bash watch.sh once && grep -q '"complete": true' validation.json;then break;fi
 sleep 7200
done
