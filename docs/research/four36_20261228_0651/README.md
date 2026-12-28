# PushT 네 색상 폐루프 평가

[검증 현황](STATUS.md) · [성공률과 해석](TABLE.md) · [사전 계획](PLAN.md) · [렌더링 검증](renderer_audit.md) · [36건 대조표](reconciliation.csv)

2026-12-28 동부시간에 기존 8건과 별도로 28건을 한 번에 등록했다. 기존 49개 항목을 같은 순서로 보존했다. 절대 순번 18–25가 원래 파일럿, 50–65가 S7·C7 복제, 66–77이 D7이다. 원래 49번 작업은 조건에 따라 후속 작업을 동적으로 추가한다. 초기 기록에서 네 색상의 실측 성공률은 없었다. 모든 현재 수치는 위 현황과 표를 기준으로 읽는다. 검증한 셀만 분석한다.

## 확인한 사실

기존 50과제에서 Default와 Red의 학습 seed 평균 성공률은 D7 90.0%와 8.0%, S7 87.3%와 77.3%, C7 84.7%와 78.7%였다. Red의 모델 차이가 다른 네 색상에서도 유지되는지는 각 열에서 따로 판단한다. S7과 C7의 평균이 가깝거나 차이 구간에 0이 포함되어도 동등성을 입증하지 않는다.

PushT H1에서 ID 12의 실제 동작 에너지는 Default 대비 D7 5.3%, S7 10.3%, C7 8.1%였다. 이때 S7의 tracking NSE는 0.373이지만 response NSE는 1.524로 영 반응 예측보다 오차가 크다. C7은 각각 0.302와 0.875다. ID 4에서 S7의 tracking NSE는 0.980이고 response NSE는 0.333이다. 두 지표는 서로 다른 질문에 답한다. ID 12의 제어 성능을 판단할 때 같은 색상각의 ID 4 및 같은 HSV Value의 ID 8과 비교한다.

## 자료와 해석

- [과제 기록](outcomes.csv)은 새 평가 전용이다. [과거 참조](references.csv)는 900행이다. native terminal score는 성공 1, 시간 초과 0이다. 마지막 상태 거리도 별도로 저장한다. 원천 에피소드가 두 번 등장하는 경우 두 과제를 함께 재표집한다.
- [셀](cells.csv), [평균](summary.csv), [차이](contrasts.csv), [대응표](discordance.csv)에서 first_only는 뺄 조건만 성공한 수, second_only는 앞에 적은 조건만 성공한 수다. O와 C에서 first는 어두운 조건이다. [파일럿](pilot.csv), [복제](replication.csv), [전체](pooled.csv)를 분리했다. D7 seed 0은 맥락용이다. 연산 순서와 불확실성은 PLAN.md에 고정했다.
- [오프라인 결합](offline_join.csv)은 별도 PushT H1의 15개 시작점 × 32개 후보를 사용한다. 상태별로 후보 평균을 제거한 뒤 제곱합을 모았다. U_D는 appearance_sum/default_sum, tracking은 error_sum/appearance_sum, response는 response_error_sum/actual_sum이다. action_energy는 actual_sum/radius_sum, relative_energy는 actual_sum/default_sum이다. remove_response_tracking은 비교 색상의 예측 반응만 0으로 둔 오차를 appearance_sum으로 나눈 값이다. 색상 간 차이를 0으로 두면 tracking 기준이 1이고 동작 반응을 0으로 두면 response 기준이 1이다. 분모가 0이면 비워 둔다.
- 135개 패널 파일의 장면·체크포인트 해시, bank.json과 H1 수치를 대조했다. color_review 디렉터리에서는 PushT 집계만 사용했다. 모델·학습 seed·색상 수준의 탐색적 비교다. 과제 단위 상관, 인과 경로, 정보 손실이나 16색 전체로의 일반화를 주장하지 않는다.
- 최근 Cycle과 P23의 50과제 소요 시간은 433.112, 576.970, 466.973, 527.212초였다. 36건 단순 환산은 4.3–5.8시간이다. D7에서 20회 재계획 제한에 자주 도달하면 더 길어진다. 기존 학습과 진단 대기는 별도다.

## 서버에서 확인 및 복구

```bash
cd ~/adajepa-paper-b/docs/research/four36_20261228_0651
cpu=../replication_20261227_2156/cpu
O=~/adajepa-visual-robustness/rep27
cat STATUS.md
tail "$O/worker.log" "$O/four36_watch.log"
"$cpu" "$PWD/admit.py" dry
"$cpu" "$PWD/report.py"
"$cpu" "$PWD/verify.py"
# all 36 required
"$cpu" "$PWD/verify.py" --complete
```

초기 등록은 같은 경로에서 `"$cpu" "$PWD/admit.py" apply`로 수행했다. 실행 중인 워커는 매 작업마다 큐를 다시 읽는다. GitHub 갱신 주기는 7200초다. 새 결과를 두 시간마다 검사하고 36건 독립 검증과 push에 성공하면 종료한다. 워커가 유지되는 동안 별도로 GPU 명령을 실행하지 않는다. 감시기만 종료된 경우 아래와 같이 복구한다.

```bash
tmux has-session -t '=pb28_36' || tmux new-session -d -s pb28_36 "bash $PWD/watch.sh >>$HOME/adajepa-visual-robustness/rep27/four36_watch.log 2>&1"
```

실패 시 jobs/해당ID/log, failed.json, active.json 및 four36_trace_difference.json을 먼저 확인한다. Red 불일치나 수치 오류는 검토 전 재시도하지 않는다. 작업 도중 인프라 장애가 확인되고 워커가 종료된 경우에만 아래 절차를 사용한다. 원본 로그는 four36_attempts에 보존한다. native planner는 전체 과제가 끝나야 과제별 파일을 확정한다. 중단된 셀은 원래 50개 순서와 각 과제의 seed로 처음부터 재생하며 완료된 셀은 건너뛴다. per_iter_logs.json이 남으면 재실행 전에 원본 검증을 우선한다. 일반 timeout은 그대로 실패 점수로 유지한다.

```bash
# Set ID and diagnosed reason first. Recovery requires an idle owner lock.
"$cpu" "$PWD/recovery.py" "${ID:?}" "${REASON:?}"
# Only if the original shared worker is offline
tmux has-session -t '=pb27_follow' || tmux new-session -d -s pb27_follow "bash $PWD/../replication_20261227_2156/start.sh"
```
