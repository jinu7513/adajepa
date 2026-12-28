from pilot import *
cyan=here.parent/'brightness_20261228_0642'
source={15:here,195:cyan}
def summarize(y,w):
 out=[]
 def row(label,model,x):
  lo,hi=ci(100*(w@x))
  out.append(dict(comparison=label,model=model,estimate=100*x.mean(),lo=lo,hi=hi,units='%' if label.startswith('ID ') else 'pp'))
 for (m,k),x in y.items():row(f'ID {k}',m,x)
 z={}
 for hue,k in [(15,0),(195,4)]:
  for m in ['S7','C7']:
   if (m,k) in y and (m,k+8) in y:
    z[m,hue]=y[m,k+8]-y[m,k]
    row(f'bright-dark {hue}',m,z[m,hue])
  if all((m,hue) in z for m in ['S7','C7']):row(f'bright-dark {hue}','S7-C7',z['S7',hue]-z['C7',hue])
 for m in ['S7','C7']:
  if all((m,h) in z for h in source):
   row('bright-dark mean',m,(z[m,195]+z[m,15])/2)
   row('change 195 minus 15',m,z[m,195]-z[m,15])
 return out
def main():
 ref=read(here/'preflight.json')
 queue=read(O/'queue.json')
 status=['# 네 색상 평가 현황','','|모델|ID|색상|상태|성공 수 / 50|','|---|---:|---|---|---:|']
 data=[];y={};obs=[];terminal=0
 for hue,path0 in source.items():
  ref0=read(path0/'preflight.json')
  assert ref0['tasks']==ref['tasks']==ident(p.ev.tasks) and ref0['checkpoint']==ref['checkpoint']
  for r in rows(path0/'offline.csv'):
   m=r['model'];k=int(r['id']);key=f"{m}_0_H{hue:03}V{60 if k<8 else 90}";d=O/'jobs'/key
   assert sum(t['id']==key for t in queue)==1
   v='예약';total='—'
   if (d/'done.json').exists():
    assert read(d/'verified.json')['hash']==sha(d/'tasks.csv')
    q=rows(d/'tasks.csv');assert len(q)==50
    for task,t in zip(p.ev.tasks,q):
     assert all(str(value)==t[n] for n,value in task.items()) and t['checkpoint']==ref['checkpoint'][m] and t['model']==m and int(t['color'])==k
    data+=q;arr=np.array([int(t['success']) for t in q]);assert set(arr)<={0,1}
    y[m,k]=arr;total=int(arr.sum());v='검증 완료';terminal+=1
   elif (d/'failed.json').exists():v='검토 필요';terminal+=1
   elif (d/'active.json').exists():v='실행 중'
   status.append(f"|{m}|{k}|{r['hex']}|{v}|{total}|");obs.append(dict(**r,success_count=total,stage=v))
 assert len(obs)==8
 write(here/'four_colors.csv',obs)
 if y:
  write(here/'matched_tasks.csv',data);write(here/'paired.csv',summarize(y,weights(p.ev.episodes)))
  status+=['','[성공률과 대응 차이](paired.csv) · [과제별 결과](matched_tasks.csv)']
 put(here/'STATUS.md','\n'.join(status)+'\n')
 print(terminal)
if __name__=='__main__':main()
