from shared import *
def table(file,cols):
 out=['|'+'|'.join(cols)+'|','|'+'---|'*len(cols)]
 for r in rows(D/file):
  def fmt(k):
   if not r[k]:return '대기' if k in ['D_C','D_S','I','opposite_signs'] else ''
   try:return f'{float(r[k]):.5g}'
   except ValueError:return r[k]
  out.append('|'+'|'.join(map(fmt,cols))+'|')
 return '\n'.join(out)
def memo():
 a=rows(D/'interaction.csv')[-1]
 assert a['epoch']=='5'
 s=['# Paper B · Residual visual skip gradient','## 판단']
 if a['D_S']:
  s.append('Epoch 5에서 두 효과의 부호가 '+('서로 다르다.' if a['opposite_signs']=='True' else '반대라는 가설은 지지되지 않는다.'))
 else:s.append('Epoch 5에서 Cross의 appearance fraction은 SG에서 증가했다. Same의 최종 효과와 상호작용은 아직 판정할 수 없다.')
 s.append('C7-SG에서 Default와 Red 모두 temporal Q가 1을 넘는다. 오프라인 예측 성능 저하가 Red에만 국한된다는 설명과 맞지 않는다. 이 개입만으로 appearance suppression이 제어 성능 변화를 매개한다고 결론 내릴 수 없다.')
 s.append('C7에서 SG로 바꾸면 Default와 Red 모두 물리 목표 기준 후보 선택 후회값이 증가한다. 반면 H1 offset 추적 NSE는 낮아진다. 실제 offset 에너지가 크게 커져 분모가 달라졌으므로 절대 추적 오차도 함께 봐야 한다.')
 effects=rows(D/'effects.csv')
 for m in models[:2]:
  r={x['contrast']:x for x in effects if x['regime']==m}
  if 'gap_SG_minus_ON' not in r:
   s.append(m+'의 SG 배포 비교는 미완료다.');continue
  for k,label in [('default_SG_minus_ON','Default 성능 변화'),('redBlock_SG_minus_ON','Red 성능 변화'),('gap_SG_minus_ON','Red 추가 성능 저하')]:
   x=r[k];lo,hi=float(x['lo']),float(x['hi'])
   s.append(f"{m} {label} {float(x['estimate']):+.1f}%p [{lo:.1f}, {hi:.1f}]. "+('구간에 0이 포함된다.' if lo<=0<=hi else '구간이 0과 분리된다.'))
 s+=['## 적응형 CEM 배포','학습 seed 0, 평가 seed 100, 50개 과제. 신뢰구간은 48개 원본 episode를 10,000회 짝지어 재표집한 95% 백분위 구간이다. 학습 seed 간 불확실성은 포함하지 않는다. Violet은 별도 후속 평가다.',
 table('success.csv',['model','color','successes','tasks','estimate','lo','hi']),
 '변화량 단위는 %p다. Default 변화가 음수이면 기본 조건에서 성능이 하락했다. gap은 Default 성공률에서 Red 성공률을 뺀 값이다. gap 변화가 양수이면 Red에서 추가 하락이 관찰된다.',
 table('effects.csv',['regime','contrast','estimate','lo','hi']),
 '## TRAIN geometry','Epoch 1의 표준 모델 체크포인트가 없어 해당 행에서는 SG 간 관측만 가능하다. D_C와 D_S는 각 조건의 SG에서 표준 값을 뺀 값이다. I는 D_C에서 D_S를 뺀 값이다.',
 table('interaction.csv',['epoch','D_C','D_S','I','opposite_signs']),
 table('geometry.csv',['epoch','model','F','app','state','transition','action']),
 '## Epoch 5 오프라인 진단',table('diagnostics.csv',['model','bank','A','E','NSE','DQ','RQ','DNSE','RNSE']),
 '## 후보 선택 후회값',table('ranking.csv',['model','color','native','physical']),
 '## 물리량 판독 오차',table('readout.csv',['model','color','source','kind','xy_rmse_px','angle_rmse_rad'])]
 put(D/'DECISION.md','\n\n'.join(s)+'\n')
if __name__=='__main__':memo()
