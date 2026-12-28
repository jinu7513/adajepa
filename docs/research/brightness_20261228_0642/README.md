# PushT 명도 비교 · 2026-12-28

[고정 계획](PLAN.md) · [등록 순서](admission.json) · [사전 검사](preflight.json) · [동일 seed 오프라인 결과](offline.csv) · [진행 현황](STATUS.md)

두 색상을 본문 사례로 제시한다. [기존 16색 분석](../paper_b_v5_20261218_2352/color_paired.csv)은 전체 색상에 대한 보조 근거로 보존한다. 사전 지정된 두 색상각 중 오프라인 반응 에너지가 크게 달라진 청록색을 골랐다. 이 선택은 탐색적이다. HEX 반올림으로 실제 채도는 미세하게 다를 수 있다.

| 조건 | S7 반응 에너지 | C7 반응 에너지 | S7 반응 NSE | C7 반응 NSE |
|---|---:|---:|---:|---:|
| ID 4 · #267C99 | 0.322 | 0.330 | 0.315 | 0.248 |
| ID 12 · #39BAE6 | 0.034 | 0.026 | 1.303 | 0.896 |

학습 seed 0의 epoch 5 모델이다. 오프라인에서는 15개 시작점별로 32개 후보의 실제 visual latent에서 행동 평균을 빼고 제곱 노름을 평균한 뒤 TRAIN 반경 제곱으로 나누었다. 밝은 조건에서 관측된 에너지 감소가 적응형 폐루프 제어에도 나타나는지가 검증 질문이다. 두 모델의 기존 Default/Red 성공 수는 S7 47/38, C7 45/42로 각각 50과제 기준이다.

기존 GPU 0 worker가 공유 잠금과 장치 확인을 담당한다. 각 작업은 50개 종료 기록, 설정, 물리 시작점과 목표 해시, 렌더링 RGB, 체크포인트를 검증하고 outcomes.csv 및 success.csv를 갱신한다. success.csv의 모델별 변화는 밝은 조건에서 어두운 조건을 뺀 퍼센트포인트다. 상호작용은 두 변화의 차이다. 개별 성공 수는 count_or_net 열에 표시한다. gains와 losses는 모델별 밝기 변화 행에서만 과제 전환 수로 해석한다. 실패한 실행과 미완료 실행을 성공률 분모에 넣지 않으며 각 셀이 50개 모두 끝나야 결과를 표시한다.

서버에서 아래 명령으로 재집계할 수 있다. reserve.py는 최초 큐 등록용이다.

```bash
cd ~/adajepa-paper-b/docs/research/brightness_20261228_0642
../replication_20261227_2156/cpu "$PWD/run.py" report
tail -n 15 ~/adajepa-visual-robustness/rep27/worker.log
```
