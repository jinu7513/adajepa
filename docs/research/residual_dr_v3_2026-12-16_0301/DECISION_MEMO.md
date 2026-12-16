# Paper B · 2026-12-16 연구 판단

|가설|판정|지지하는 관측|반대 증거와 한계|
|---|---|---|---|
|H1 초기 불일치와 붕괴|초기 불일치 지지, 원인 유보|[32개 배치](initial_pooled.csv)에서 Cross visual Q가 Direct 0.951에서 Residual 2.189로 증가했다. C1의 epoch 5 상태 분산은 1.26×10⁻¹²이다.|Blue→Blue에서는 Direct 24.19, Residual 22.28로 순서가 바뀐다. [small](calibration.csv)은 초기 오차와 gradient를 동시에 바꾼다. C1-small 미학습.|
|H2 Cross skip의 선택적 수축|초기 단계 지지, 장기 유보|[초기 평균 gradient](gradient_mean.csv)의 정렬 0.980, ρ 0.202, κ −0.019. [Adam](adam_summary.csv)의 독립 probe 상대 변화 대비는 외형 −3.30%, 상태 −1.38%였다.|상태도 줄었다. CPU FP32의 세 배치다. 초기 효과와 장기 학습 결과는 다를 수 있다. SG 작업은 대기 중이다.|
|H3 Inverse와 행동 정보|선형 복원 지지, 제어 기여는 조건부|[Red](factorial.csv)에서 C4→6의 R²가 .452→.726, C5→7은 .597→.762였다.|C4→6은 응답 NSE .508→.593, 성공률 40→36%였다. C5→7은 .478→.291, 58→84%였다. D5→7은 R² +.019, 성공률 −8%p였다.|
|H4 S7의 추적과 C7의 억제|Red에서 지지, 다른 색과 계획에서 제한|[H1](tracking_mean.csv)에서 S7 NSE .431, 8개 주성분 제거 후 .441이었다. C7의 실제 offset energy는 .0168이다.|[보라색](violet_mean.csv) 한 seed에서 S7 NSE .944 [.854, 1.055], C7 energy .109였다. [응답 교체](ranking.csv)로 S7의 regret이 유의하게 커지지 않았다.|
|H5 C와 D의 조합 이득 차이|재현 판정 유보|[seed 0](interactions.csv) Red +44%p [27.45,60.78], Default 0%p, Red 특이성 +44%p [18,70.59].|C0 seed 1·2의 검증된 배포가 없다. D0는 세 seed에서 gate를 통과하지 못했다. 이 차이에는 단색에서 다색으로 바뀐 효과도 들어 있다.|

## 교수님 질문에 대한 답

**Residual**은 현재 좌표를 다음 출력에 더하는 파라미터화다. 같은 초기 predictor를 유지하면 현재 latent 크기만큼 오차가 이동한다. 초기 Cross에서 색상 차이를 줄이는 별도 gradient 성분이 존재했고, Adam 한 스텝에서도 외형 분산이 상태 분산보다 상대적으로 더 줄었다. C7-SG와 S7-SG가 끝나야 지속성과 보상 경로를 평가할 수 있다.

**SIGReg**의 효과는 표현 붕괴가 심한 팔에서 두드러졌다. [epoch 5](learning_curves.csv) C1→C5의 상태 분산은 1.26×10⁻¹²→286.4, Red 행동 R²는 −.002→.597, 성공률은 2→58%였다. 반면 C0→C4는 R² .532→.452, 성공률 46→40%였다. C3→C7은 성공률 56→84%로 올랐으나 R²는 .768→.762였다. 전체 크기가 매우 작은 C3에서도 선형 복원이 가능했다. 분산, 유효 순위, 정보와 제어를 개별적으로 봐야 한다.

**Inverse**는 동일 source 색의 관측 변위에서 행동을 복원한다. Red의 visual delta만으로도 C7 R² .762, 현재 proprio만으로 .480, 결합 시 .859였다. 시간상 미래 관측을 사용하는 복원은 진단용이다. [투영](subspace_means.csv)에서 C7의 decoder 공간은 실제 응답 에너지의 2.38%, 무작위 평균은 2.61%였다. [대칭 교란](perturb_means.csv) 5%에서 응답 변화 에너지는 각각 .000639와 .000133이었다. 복원 공간에 민감하다는 사실이 계획 성공률을 매개한다는 증명은 아니다.

## 초록과 다음 판별

관측 범위에서 쓸 수 있는 문장이다.

> On Push-T, same-window and cross-window models both achieved high closed-loop success on the tested Red shift. The same-window model tracked much of the appearance-dependent action response, whereas this response had lower energy in the cross-window model.

세 joint seed의 Red 성공률은 D7 8.0%, S7 77.3%, C7 78.7%였다. 각 모델의 평가 seed는 100으로 고정했다. 학습 분포 밖의 모든 색에 대한 일반화, 장기 학습 원인, 제어 성능의 매개효과는 초록에서 제외한다.

**다음 추천은 C0 seed 1·2의 기존 예약을 유지하면서 배포가 끝나는 즉시 고정한 판정식을 적용하는 것이다.** I_Red = 71 − mean(C0_Red)이다. 51% 이하는 크기 조건만 만족한다. 신뢰구간 하한도 양수여야 한다. [PLAN](PLAN.md)에 판정 규칙을 고정했다.
