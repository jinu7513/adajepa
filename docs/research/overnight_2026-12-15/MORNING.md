# Push-T 야간 실험

2026-12-16T07:59:28-05:00

상태 waiting_gpu · PID 3339956 · 물리 GPU 0 전용 GPU-9ab701a1-91b6-1a8d-5a27-b17d2ec5962e

기존 seed 100 배포 40/40 · GPU 1/2 기존 큐 유지

완료 2 · 실행 0 · 대기 25 · 차단 0 · 실패 0 · 재사용 7

기존 배포 잔여 약 0.0시간. 신규 큐 약 120.2시간. S7/C7 실측 22.76/23.60시간 기준. 추가 seed 도착 및 실패에 따라 변동.

오늘 아침까지는 S0 SNP1과 S6 일부 학습 예상. 단일 모델도 약 23시간 소요.

실행 중 []

다음 ['S6_0_diagnose', 'S6_0_default', 'S6_0_redBlock', 'P50_0_train', 'P50_0_diagnose']

검증된 신규 결과와 실패 기록

- S0_0_snp1 complete {'model': 'S0', 'seed': 0, 'color': 'snp1', 'output': '/home/jinwoo/adajepa-visual-robustness/overnight15/eval/28cb4d99f5d8ac5e2bf3f633e3f3fa1769231b0acabc676d2b87c124947d594b/attempt1', 'checkpoint': 'f976349ccd0feded7cd424b6fd4e4d10c5e6133ae89271f9

- S6_0_train complete {'epoch': 5, 'optimizer_steps': 309645, 'sha256': 'c97588e0fc1ecddfd5b20773cb13d7b0c77c303b7c7c8925b3cb0cfd6c671c1a'}

CPU 추가 캐시 19개 · 분석 경고 []

아직 미집계한 진단 []



## 해석

1. seed 0에서 Red 0→7 상호작용은 S−D +60%p, C−D +44%p. Red에서 Default를 빼면 +4, +44%p. C−D 6→7은 +54%p이고 D의 하락이 6%p 기여한다.

2. H1 S7은 색상 차이를 추적하고 C7은 작은 차이와 유의미한 행동 에너지를 함께 보인다. S0의 Red 상태 분산은 TRAIN 대비 0.03% 미만으로 비율 해석에 주의한다.

3. 단일 평가 seed와 제한된 시작점에서 인과성, 최적 p, 일반화나 두 방식의 동등성은 확정할 수 없다.
