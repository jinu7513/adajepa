"""Hold TRAIN fits fixed and rerun the validation readouts with historical alternate features."""
from probes import train,test,load02,cv
from base import *
out=[]
for row in rows(I/'parity.csv'):
 if row['component']!='z':continue
 m,i,c=row['model'],int(row['seed']),row['color'];alt=np.load(row['reference'])[c].astype(float)
 tr=load02(m,i,'train',train);v=load02(m,i,c,test)
 a=tr['next_z']-tr['z'];b=v['next_z']-v['z']
 hit=test['contact'].ravel()>0
 for k in ['actions','displacement']:
  w,bias,l=cv(a,tr['actions'] if k=='actions' else train[k],train['episode'])
  def score(x):
   y=v['actions'] if k=='actions' else test[k]
   se=(x@w+bias-y)**2
   return 1-se.sum()/sq(ctr(y.T)).sum() if k=='actions' else np.sqrt(se[hit].mean())
  for label,x,z in [('observed',b,alt[1]-alt[0]),('predicted',v['predicted_delta'],alt[2]-alt[0])]:
   original=score(x);other=score(z)
   out.append(dict(model=m,seed=i,color=c,target=k,source=label,metric='R2' if k=='actions' else 'contact_RMSE',main=original,alternative=other,change=other-original))
write(I/'sensitivity.csv',out)
