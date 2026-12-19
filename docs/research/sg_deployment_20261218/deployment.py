from protocol import *
def interval(x,w):
 lo,hi=ci(w@x)
 return dict(estimate=float(x.mean()),lo=float(lo),hi=float(hi))
def analyze():
 preflight()
 w=weights(ev.episodes)
 assert w.shape==(10000,50)
 jobs=read(E/'queue.json')['jobs']
 vals={};out=[];cells=[];effects=[]
 for m in models:
  for c in colors:
   if (m,c) in old:
    r=old[m,c];p=Path(r['source'])
   else:
    r=next(j for j in jobs if j['model']==m and j['color']==c)
    if r['state']!='verified':continue
    p=Path(r['path'])
   h=r['checkpoint'];x=validate(m,c,p,h)
   key=dict(model=m,training_seed=0,epoch=5,checkpoint=h,color=c,eval_seed=100)
   out.extend(dict(**key,**t,success=int(s)) for t,s in zip(ev.tasks,x))
   vals[m,c]=100.*x
   cells.append(dict(**key,successes=int(x.sum()),tasks=len(x),config=sha(p/'.hydra/config.yaml'),physical=ev.physical[c],**interval(100.*x,w)))
 for m in models[:2]:
  dif={}
  for c in colors:
   if (m+'-SG',c) in vals:
    dif[c]=vals[m+'-SG',c]-vals[m,c]
    effects.append(dict(regime=m,contrast=c+'_SG_minus_ON',**interval(dif[c],w)))
  for a in (m,m+'-SG'):
   if all((a,c) in vals for c in colors):
    effects.append(dict(regime=m,contrast=a+'_Default_minus_Red',**interval(vals[a,'default']-vals[a,'redBlock'],w)))
  if len(dif)==2:
   effects.append(dict(regime=m,contrast='gap_SG_minus_ON',**interval(dif['default']-dif['redBlock'],w)))
 write(D/'tasks.csv',out);write(D/'success.csv',cells);write(D/'effects.csv',effects)
 write(D/'schedule.csv',[{k:j.get(k,'') for k in ['model','color','stage','training_seed','epoch','eval_seed','id','state','checkpoint']} for j in jobs])
 assert len(out)==50*len(cells)
 save(D/'validation.json',dict(protocol=sha(J/'protocol.json'),cohort=ident(ev.tasks),settings=ev.base.SETTINGS,matched_configs=True,physical=ev.physical['default'],episodes=48,bootstrap=10000,rng=1215,verified_cells=len(cells),unique_jobs=len(set(j['id'] for j in jobs)),primary_complete=len(cells)==8))
if __name__=='__main__':analyze()
