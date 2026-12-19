# Paper B · Residual visual skip gradient

## 판단

Epoch 5에서 두 효과의 부호가 서로 다르다.

C7-SG에서 Default와 Red 모두 temporal Q가 1을 넘는다. 오프라인 예측 성능 저하가 Red에만 국한된다는 설명과 맞지 않는다. 이 개입만으로 appearance suppression이 제어 성능 변화를 매개한다고 결론 내릴 수 없다.

C7에서 SG로 바꾸면 Default와 Red 모두 물리 목표 기준 후보 선택 후회값이 증가한다. 반면 H1 offset 추적 NSE는 낮아진다. 실제 offset 에너지가 크게 커져 분모가 달라졌으므로 절대 추적 오차도 함께 봐야 한다.

C7 Default 성능 변화 -90.0%p [-98.0, -81.2]. 구간이 0과 분리된다.

C7 Red 성능 변화 -82.0%p [-92.0, -70.8]. 구간이 0과 분리된다.

C7 Red 추가 성능 저하 -8.0%p [-19.6, 2.0]. 구간에 0이 포함된다.

S7 Default 성능 변화 -46.0%p [-59.2, -32.1]. 구간이 0과 분리된다.

S7 Red 성능 변화 -36.0%p [-50.0, -22.0]. 구간이 0과 분리된다.

S7 Red 추가 성능 저하 -10.0%p [-25.0, 4.2]. 구간에 0이 포함된다.

## 적응형 CEM 배포

학습 seed 0, 평가 seed 100, 50개 과제. 신뢰구간은 48개 원본 episode를 10,000회 짝지어 재표집한 95% 백분위 구간이다. 학습 seed 간 불확실성은 포함하지 않는다. Violet은 별도 후속 평가다.

|model|color|successes|tasks|estimate|lo|hi|
|---|---|---|---|---|---|---|
|C7|default|45|50|90|81.25|97.959|
|C7|redBlock|42|50|84|73.469|94|
|S7|default|47|50|94|87.273|100|
|S7|redBlock|38|50|76|64|87.755|
|C7-SG|default|0|50|0|0|0|
|C7-SG|redBlock|1|50|2|0|6.1224|
|S7-SG|default|24|50|48|34|62.5|
|S7-SG|redBlock|20|50|40|26.531|54|

변화량 단위는 %p다. Default 변화가 음수이면 기본 조건에서 성능이 하락했다. gap은 Default 성공률에서 Red 성공률을 뺀 값이다. gap 변화가 양수이면 Red에서 추가 하락이 관찰된다.

|regime|contrast|estimate|lo|hi|
|---|---|---|---|---|
|C7|default_SG_minus_ON|-90|-97.959|-81.25|
|C7|redBlock_SG_minus_ON|-82|-92|-70.833|
|C7|C7_Default_minus_Red|6|-4|16.327|
|C7|C7-SG_Default_minus_Red|-2|-6.1224|0|
|C7|gap_SG_minus_ON|-8|-19.608|2.0408|
|S7|default_SG_minus_ON|-46|-59.184|-32.075|
|S7|redBlock_SG_minus_ON|-36|-50|-22|
|S7|S7_Default_minus_Red|18|8|29.173|
|S7|S7-SG_Default_minus_Red|8|-2.0833|19.231|
|S7|gap_SG_minus_ON|-10|-25|4.1667|

## TRAIN geometry

Epoch 1의 표준 모델 체크포인트가 없어 해당 행에서는 SG 간 관측만 가능하다. D_C와 D_S는 각 조건의 SG에서 표준 값을 뺀 값이다. I는 D_C에서 D_S를 뺀 값이다.

|epoch|D_C|D_S|I|opposite_signs|
|---|---|---|---|---|
|1|대기|대기|대기|대기|
|3|0.8577|-0.50684|1.3645|True|
|5|0.87622|-0.44804|1.3243|True|

|epoch|model|F|app|state|transition|action|
|---|---|---|---|---|---|---|
|1|C7-SG|0.79912|313.23|78.739|143.37|97.243|
|1|S7-SG|0.0036345|1.2474|341.97|360.71|205.78|
|3|C7|4.4323e-05|0.012729|287.17|27.538|36.426|
|3|S7|0.50998|153.27|147.26|25.041|30.558|
|3|C7-SG|0.85774|322.78|53.534|142.46|96.514|
|3|S7-SG|0.0031415|1.1193|355.17|629.47|255.23|
|5|C7|3.481e-05|0.010075|289.42|28.544|40.249|
|5|S7|0.45012|135.95|166.09|22.568|31.175|
|5|C7-SG|0.87625|324.39|45.812|139.04|97.803|
|5|S7-SG|0.0020716|0.75142|361.97|725.01|264.07|

## Epoch 5 오프라인 진단

|model|bank|A|E|NSE|DQ|RQ|DNSE|RNSE|
|---|---|---|---|---|---|---|---|---|
|C7|temporal|0.0097629|0.00929|0.95156|0.03074|0.06578|||
|C7|H1|0.014156|0.019719|1.3929|||0.24492|0.29111|
|S7|temporal|0.090812|0.032683|0.35989|0.031845|0.18607|||
|S7|H1|0.17941|0.078831|0.4394|||0.23751|0.36787|
|C7-SG|temporal|0.87995|3.0169|3.4285|3.4251|2.9039|||
|C7-SG|H1|0.60859|0.71761|1.1791|||1.1184|1.0157|
|S7-SG|temporal|1.0518|0.67962|0.64613|0.30932|0.4673|||
|S7-SG|H1|0.42857|0.45398|1.0593|||0.74274|0.79897|

## 후보 선택 후회값

|model|color|native|physical|
|---|---|---|---|
|C7|default|0.12855|4.506|
|C7|redBlock|0.13658|5.2607|
|S7|default|0.099192|5.2207|
|S7|redBlock|0.10635|5.265|
|C7-SG|default|0.9101|16.714|
|C7-SG|redBlock|0.88793|12.463|
|S7-SG|default|0.085815|1.9409|
|S7-SG|redBlock|0.26473|5.5334|

## 물리량 판독 오차

|model|color|source|kind|xy_rmse_px|angle_rmse_rad|
|---|---|---|---|---|---|
|C7|default|current|pose|9.9944|0.09286|
|C7|default|observed|pose|9.0103|0.086495|
|C7|default|observed|change|5.2783|0.12633|
|C7|default|predicted|pose|8.9072|0.085381|
|C7|default|predicted|change|4.8836|0.10158|
|C7|redBlock|current|pose|13.934|0.15831|
|C7|redBlock|observed|pose|12.695|0.1482|
|C7|redBlock|observed|change|6.4463|0.15029|
|C7|redBlock|predicted|pose|13.553|0.16209|
|C7|redBlock|predicted|change|5.067|0.092049|
|S7|default|current|pose|10.03|0.086833|
|S7|default|observed|pose|9.2162|0.081841|
|S7|default|observed|change|5.6447|0.16383|
|S7|default|predicted|pose|9.5065|0.084271|
|S7|default|predicted|change|5.2089|0.12522|
|S7|redBlock|current|pose|71.633|0.81757|
|S7|redBlock|observed|pose|71.75|0.8134|
|S7|redBlock|observed|change|18.101|0.3485|
|S7|redBlock|predicted|pose|71.656|0.82414|
|S7|redBlock|predicted|change|15.119|0.30039|
|C7-SG|default|current|pose|29.712|0.33575|
|C7-SG|default|observed|pose|28.832|0.31975|
|C7-SG|default|observed|change|15.129|0.22395|
|C7-SG|default|predicted|pose|51.134|0.99055|
|C7-SG|default|predicted|change|27.997|0.34701|
|C7-SG|redBlock|current|pose|56.734|0.87916|
|C7-SG|redBlock|observed|pose|54.138|0.77811|
|C7-SG|redBlock|observed|change|18.498|0.27563|
|C7-SG|redBlock|predicted|pose|46.538|1.0211|
|C7-SG|redBlock|predicted|change|23.235|0.28148|
|S7-SG|default|current|pose|25.794|0.30952|
|S7-SG|default|observed|pose|25.549|0.30371|
|S7-SG|default|observed|change|15.561|0.20809|
|S7-SG|default|predicted|pose|23.921|0.28255|
|S7-SG|default|predicted|change|12.675|0.18035|
|S7-SG|redBlock|current|pose|40.211|0.68433|
|S7-SG|redBlock|observed|pose|39.975|0.66966|
|S7-SG|redBlock|observed|change|15.851|0.21692|
|S7-SG|redBlock|predicted|pose|33.558|0.58506|
|S7-SG|redBlock|predicted|change|13.054|0.19418|
