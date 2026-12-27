from env5 import *
import pair15
a=[];out=[]
for m,p in [('S7',0),('P25',.25),('P50',.5),('P23',2/3),('P75',.75),('C7',1),('Cycle',1)]:
 d=V/'fits'/m if m in ['P23','Cycle'] else folder(m)
 if m in ['P23','Cycle']:assert read(Y/'fit_specs.json')[m]['law']==('independent_uniform' if m=='P23' else 'legacy_C_source_then_cycle')
 counts=[]
 for e in range(1,6):
  f=d/f'appearance_pairs_epoch_{e}.json'
  if not f.exists():break
  t=read(f)['pair_counts'];mat=np.array([[t.get(u+'->'+v,0) for v in pair15.C] for u in pair15.C])
  if m!='Cycle':pair15.check(t,p)
  else:assert all(mat[k,(k+1)%3]==mat[k].sum() for k in range(3))
  counts.append(mat)
  a.append(dict(model=m,epoch=e,p=p,**{u+'_'+v:mat[i,j] for i,u in enumerate(pair15.C) for j,v in enumerate(pair15.C)}))
 if len(counts)<5:continue
 total=sum(counts)
 r=next((z for z in rows(X/'sg_endpoint.csv') if z['model']==m and z['seed']=='0'),{})
 if not r:
  src=Y/f'endpoint_{m}.csv' if m in ['P23','Cycle'] else N/'mechanism.csv'
  r=next((z for z in rows(src) if z['model']==m and z['seed']=='0' and z['mode']=='joint' and z['bank']=='H1'),{}) if src.exists() else {}
  r['F']=next((z['F'] for z in rows(X/'sg_curves.csv') if z['model']==m and z['step']=='309645'),None)
 cells={z['color']:z['percent'] for z in rows(N/'cells.csv') if z['model']==m and z['seed']=='0'}
 out.append(dict(model=m,p=p,realized=1-total.trace()/total.sum(),F=r.get('F'),A=r.get('A'),E=r.get('E'),response=r.get('RNSE'),default=cells.get('default'),red=cells.get('redBlock')))
write(X/'pair_counts.csv',a);write(X/'sweep.csv',out)
