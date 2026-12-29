# Paper B · 검증된 결과

새 결과가 확인될 때 갱신합니다. 시간과 배치 진행률만 바뀐 경우는 생략합니다.

[5단계 분석](README.md) · [배포 결과](../overnight_2026-12-15/cells.csv) · [OFF 비교](off_contrasts.csv) · [페어링 실험](../overnight_2026-12-15/sweep.csv)

## 추가 학습 완료 기록

아래 오차는 검증 데이터에서 계산했습니다. Red 배포 성공률은 별도 표에 기록합니다.

|모델|학습 seed|epoch|정규화 오차|gate|체크포인트 SHA-256 앞 12자리|
|---|---|---|---|---|---|
|C0|1|5|0.02217|5|859aa8ccae96|
|C1|1|5|55243.26241|None|f28a6e13d167|
|C2|1|5|0.01417|5|abaf116fa278|
|C3|1|5|0.05827|None|a2a3c8bad85d|
|C4|1|5|0.04776|5|2c9e6f635014|
|C5|1|5|0.01273|5|c941f1462290|
|C6|1|5|0.08416|5|a986af4fd189|
|D1|1|5|27837.16369|None|b323864d1324|
|D2|1|5|0.01857|5|54c7a51fd07a|
|D3|1|5|0.05406|None|dedf4bf8873a|
|D4|1|5|0.05662|5|c416023ab205|
|D5|1|5|0.00793|5|1c0aa15d6dd0|
|D6|1|5|0.04834|5|eebbe1dadcdd|
|S0|1|5|0.00365|None|6b8ac07241be|
|S6|1|5|0.02409|5|c19243730aa5|
|C0|2|5|0.03106|5|cec450b9abc1|
|C1|2|5|50823.08618|None|c490442094e1|
|C2|2|5|0.01762|5|9fff35a5ef78|
|C3|2|5|0.05950|None|72b66254b7d0|
|C4|2|5|0.04935|5|02d7c44c0701|
|C5|2|5|0.01744|5|46b85b46f5b7|
|C6|2|5|0.09476|5|5e59182dae2a|
|D1|2|5|16513.81609|None|bde5804eb248|
|D2|2|5|0.02194|None|e850f4c152e1|
|D3|2|5|0.06083|None|975e4c13d5dd|
|D4|2|5|0.05877|5|255978d2d64d|
|D5|2|5|0.00956|5|29d319eb0959|
|D6|2|5|0.05062|5|46e393aea204|
|S0|2|5|0.00979|None|0cde04050341|
|S6|2|5|0.02929|5|eea28a8a732a|

## 야간 실험 및 추가 검증

S6_1_default · S6_1_redBlock · C0_1_default · C0_1_redBlock · C6_1_default · C6_1_redBlock · S6_2_default · S6_2_redBlock · C0_2_default · C0_2_redBlock · C6_2_default · C6_2_redBlock · S6_1_diagnose · C0_1_diagnose · C6_1_diagnose · S6_2_diagnose · C0_2_diagnose · C6_2_diagnose · P50_0_train · P50_0_diagnose · P50_0_default · P50_0_redBlock · P25_0_train · P25_0_diagnose · P25_0_default · P25_0_redBlock · P75_0_train · P75_0_diagnose · P75_0_default · P75_0_redBlock · S5_0_train · S5_0_diagnose · S5_0_default · S5_0_redBlock · S4_0_train · S4_0_diagnose · S4_0_default · S4_0_redBlock · S0_1_default · S0_1_redBlock · S0_0_snp1 · S0_1_snp1 · C0_1_snp1 · C0_2_snp1 · S0_1_diagnose · S6_0_train · S6_0_diagnose · S6_0_default · S6_0_redBlock · S0_0_snp5 · S0_1_snp5 · C0_1_snp5 · C0_2_snp5 · S0_0_L · S0_1_L · C0_1_L · C0_2_L

## 추가 배포 성공률 · 평가 seed 100

|모델|학습 seed|조건|성공 수|성공률|
|---|---|---|---|---|
|S6|1|default|31/50|62%|
|S6|1|redBlock|29/50|58%|
|C0|1|default|33/50|66%|
|C0|1|redBlock|23/50|46%|
|C6|1|default|33/50|66%|
|C6|1|redBlock|21/50|42%|
|S6|2|default|37/50|74%|
|S6|2|redBlock|27/50|54%|
|C0|2|default|32/50|64%|
|C0|2|redBlock|21/50|42%|
|C6|2|default|33/50|66%|
|C6|2|redBlock|23/50|46%|
|P50|0|default|42/50|84%|
|P50|0|redBlock|40/50|80%|
|P25|0|default|41/50|82%|
|P25|0|redBlock|40/50|80%|
|P75|0|default|43/50|86%|
|P75|0|redBlock|40/50|80%|
|S5|0|default|42/50|84%|
|S5|0|redBlock|23/50|46%|
|S4|0|default|36/50|72%|
|S4|0|redBlock|18/50|36%|
|S0|1|default|9/50|18%|
|S0|1|redBlock|10/50|20%|
|S0|0|snp1|9/50|18%|
|S0|1|snp1|4/50|8%|
|C0|1|snp1|29/50|58%|
|C0|2|snp1|25/50|50%|
|S6|0|default|34/50|68%|
|S6|0|redBlock|25/50|50%|
|S0|0|snp5|7/50|14%|
|S0|1|snp5|6/50|12%|
|C0|1|snp5|31/50|62%|
|C0|2|snp5|29/50|58%|
|S0|0|L|15/50|30%|
|S0|1|L|11/50|22%|
|C0|1|L|28/50|56%|
|C0|2|L|30/50|60%|

[학습 도중 기록된 진단값](training_diagnostics.csv) · 최종 학습 완료 여부는 작업표 참조

C7-SG · seed 0 · fit · a5886d522055

C7-SG · seed 0 · offline · 3ec1667c4bfa

C7-ref · seed 0 · fit · 864081f021a6

S7-SG · seed 0 · fit · 7252faae140d

S7-SG · seed 0 · offline · f5c17895ae4f

S7-ref · seed 0 · fit · 52840302fb23

P23 · seed 0 · fit · db0671633e53

P23 · seed 0 · offline · b362620f2a6c

Cycle · seed 0 · fit · 998f95c9129b

Cycle · seed 0 · offline · 589d8fcaf63e

D7 · seed 1 · default · 5574a750070a

D7 · seed 1 · redBlock · cf24e6f3f75a

S7 · seed 1 · default · 7996bf1e2067

S7 · seed 1 · redBlock · cecae9f3cf4b

C7 · seed 1 · default · fcff3b5f2d40

C7 · seed 1 · redBlock · 9a363208076e

D7 · seed 2 · default · 6b1900ffd07b

D7 · seed 2 · redBlock · 57d9dc05a3cb

S7 · seed 2 · default · 3782dc2483cc

S7 · seed 2 · redBlock · c8e232335243

C7 · seed 2 · default · f9b265617baa

C7 · seed 2 · redBlock · f1f86baf6307

## D6와 C6의 seed 1 오프라인 결과

|모델|평가|Red Q|Red 응답 NSE|색상 차이 추적 NSE|
|---|---|---|---|---|
|C6|temporal|0.442|0.442|1.002|
|C6|H1|0.564|0.601|1.061|
|D6|temporal|3.780|3.780|1.984|
|D6|H1|3.645|2.231|1.338|
