from common15 import *
w=weights(range(15));rs=rows('physical.csv');out=[]
for m,n in [('S7','D7'),('C7','D7'),('C7','S7'),('S7','S7'),('C7','C7'),('D7','D7')]:
 for mode in (['residual'] if m==n else ['direct','residual']):
  for mod in ['native','visual','proprio']:
   def vals(mm,s):
    g=[r for r in rs if (r['model'],r['mode'],r['repair'],r['modality'])==(mm,s,'base',mod)]
    assert [(int(r['start']),int(r['init'])) for r in g]==list(itertools.product(range(15),range(3)))
    return np.array([float(r['block']) for r in g]).reshape(15,3)
   second='direct' if m==n else mode
   d=vals(m,mode)-vals(n,second);z=d.mean(1);lo,hi=ci(w@z)
   out.append(dict(model=m,mode=mode,reference=n,other=second,modality=mod,diff=d.mean(),lo=lo,hi=hi,sd_init=d.mean(0).std(ddof=1),omit0=z[1:].mean(),omit0and3=np.delete(z,[0,3]).mean(),median_start=np.median(z),start0_fraction=z[0]/z.sum()))
write('physical_paired.csv',out)
g=rows('clusters.csv');summary=[]
for m in ['S7','C7','D7']:
 for bank in ['temporal','H1']:
  rr=[r for r in g if r['mode']=='joint' and r['model']==m and r['bank']==bank]
  assert len(rr)==45
  def b(k):return np.array([float(r[k]) for r in rr]).reshape(3,15)
  for k in ['A','NSE','swap_minus_native']+(['regret_change','Red_action_energy'] if bank=='H1' else []):
   num,den={'A':('actual','radius2'),'NSE':('error','actual'),'swap_minus_native':('swap_error','Renergy'),'regret_change':('delta_regret',None),'Red_action_energy':('Renergy','radius2')}[k]
   x=b(num)-(b('Rloss') if k=='swap_minus_native' else 0);y=b(den) if den else np.ones_like(x)
   p=x.mean(1)/y.mean(1);lo,hi=ci(((w@x.T)/(w@y.T)).mean(1))
   summary.append(dict(model=m,bank=bank,metric=k,mean=p.mean(),lo=lo,hi=hi,sd=p.std(ddof=1)))
write('joint_paired.csv',summary)
