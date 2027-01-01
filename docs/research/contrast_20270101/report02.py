from run02 import *
import run01
assert read(spec02)['pins']==pins() and run01.pin()==read(run01.spec)['pins']
assert frozen()['matrix_hash']==read(spec02)['origin']
w=np.vstack([np.ones(50)/50,weights(ev.episodes)])
assert len(set(ev.episodes))==48 and w.shape==(10001,50)
data={};jobs=[];tasks=[];effects=[];joint=[]
native={'Red':'redBlock','Default':'default','12':12,'4':4,'8':8}
labels={'Red':'Red','redBlack':'Red black','12':'Bright Cyan','rim12':'Bright Cyan black','4':'Dark Cyan','8':'Bright Orange','rim8':'Bright Orange black','yellow':'Bright Yellow','Default':'Default'}
for m in ('S7','C7'):
 for i in range(3):
  h=refs[m,i,'redBlock']['checkpoint'];assert h==read(spec02)['checkpoints'][f'{m}_{i}']
  for c in conditions:
   if c in native:
    k=native[c];ref=isinstance(k,str)
    d=Path(refs[m,i,k]['source']) if ref else root(m,i,k)
    rec=record((m,i,k),d,ref)
   else:
    new=c in paints;d=(dest if new else folder)(m,i,c)
    state='reserved'
    if (d/'failed.json').exists():state='failed'
    elif (d/'done.json').exists():state='verified'
    elif (d/'job.json').exists():state='running' if Path('/proc',str(read(d/'job.json')['pid'])).exists() else 'incomplete'
    jobs.append(dict(model=m,seed=i,color=c,study='new' if new else 'boundary',state=state))
    if state!='verified':continue
    assert sha(d/'tasks.csv')==read(d/'done.json')['hash'] and read(d/'job.json')['registration']==sha(spec02 if new else run01.spec)
    rec=(verify02 if new else run01.verify)(m,i,c)
    assert [int(q['success']) for q in rows(d/'tasks.csv')]==[q['success'] for q in rec]
   assert len(rec)==50
   for t,r in zip(ev.tasks,rec):
    assert r['checkpoint']==h and all(t[k]==r[k] for k in t)
    tasks.append(dict(model=m,seed=i,color=c,**t,success=r['success'],replans=r['replans'],checkpoint=h))
   data[m,i,c]=np.array([r['success'] for r in rec],float)
   assert set(data[m,i,c])<={0.,1.}
  print('checked',m,i)
write(here02/'jobs.csv',jobs);write(here02/'tasks.csv',tasks)
metrics={(r['model'],r['seed'],r['color'],r['metric']):float(r['value']) for r in rows(here02/'metrics.csv')}
count=lambda k:sum(x['study']==k and x['state']=='verified' for x in jobs)
lines=['# PushT · 색상과 검정 테두리',f"Validated {count('new')}/12 new and {count('boundary')}/12 boundary evaluations. Native references 30/30.",'[작업 상태](jobs.csv) · [계획](PLAN.md) · [과제별 성공](tasks.csv) · [성공률 차이](effects.csv) · [오프라인 차이](offline_changes.csv) · [전체 표](joint.csv)','성공률은 %이며 대기 중인 평가는 — 로 표시합니다. R과 P는 동일 모델 Default 대비 실제·예측 행동 반응 에너지 비율입니다. 위치는 좌표당 RMSE, 각도는 원형 오차 RMSE(도)입니다. Default 판독기를 모든 조건에 공통 적용한 결과와, 조건별로 별도 학습한 판독기의 결과를 함께 표시합니다.']
for i in ['rep',0,1,2]:
 lines.append('## '+('독립 학습 seed 1·2 평균' if i=='rep' else f'학습 seed {i}'))
 lines.append('|모델|조건|성공 %|R|P|NSE ↓|cos ↑|조건별 실제 위치|조건별 예측 위치|조건별 실제 각도|조건별 예측 각도|Default 실제 위치|Default 예측 위치|Default 실제 각도|Default 예측 각도|\n|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|')
 for m in ('S7','C7'):
  for c in labels:
   if i=='rep' and all((m,j,c) in data for j in [1,2]):data[m,i,c]=(data[m,1,c]+data[m,2,c])/2
   a=data.get((m,i,c));lo,hi=ci(100*w[1:]@a) if a is not None else ('','')
   s=round(100*a.mean(),5) if a is not None else ''
   vals={k:metrics[m,str(i),c,k] for k in ['observed','predicted','NSE','cos',*[f'{method}_{t}_{src}_all' for method in ['within','Default'] for t in ['xy','deg'] for src in ['observed','predicted']]]}
   joint.append(dict(model=m,seed=i,color=c,label=labels[c],success_pct=s,n_success=int(round(a.sum()*(2 if i=='rep' else 1))) if a is not None else '',n=100 if i=='rep' else 50,lo=lo,hi=hi,**vals))
   lines.append(f"|{m}|{labels[c]}|{s if a is not None else '—'}|"+'|'.join(f'{v:.3f}' for v in list(vals.values()))+'|')
  for a,b in contrasts+[('rim12-redBlack','12-Red')]:
   try:
    def lookup(k):return sum((-1)**j*data[m,i,col] for j,col in enumerate(k.split('-')))
    diff=lookup(a)-lookup(b)
   except KeyError:continue
   est=100*w@diff;lo,hi=ci(est[1:]);paired=i!='rep' and a in labels
   effects.append(dict(model=m,seed=i,treatment=a,reference=b,change_pp=est[0],lo=lo,hi=hi,gains=int((diff>0).sum()) if paired else '',losses=int((diff<0).sum()) if paired else ''))
 lines.append('')
write(here02/'effects.csv',effects);write(here02/'joint.csv',joint)
put(here02/'STATUS.md','\n\n'.join(lines[:4])+'\n\n'+'\n'.join(lines[4:]).rstrip()+'\n')
