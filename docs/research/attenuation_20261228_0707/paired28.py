from common import *
from aggregate28 import join
def run():
 locked()
 outrows=[];pa=collections.defaultdict(list)
 def putv(m,c,t,x):
  pa[m,c,t].append(x.copy())
 for m,i in fits:
  e=rows(cache/f'errors_{m}_{i}.csv');scores={};base={}
  for t in e:
   if t['group']!='contact':continue
   k=t['color'],t['source'],t['target'],t['mode']
   if k not in scores:scores[k]=np.zeros(15)
   scores[k][int(t['start'])]=float(t['sse'])
  hit=np.stack([banks(j)['contact'].any(1) for j in range(15)])
  n=draw@hit.sum(1)
  keys=list(scores);a=np.stack(list(scores.values()))
  rmse=dict(zip(keys,np.sqrt((draw@a.T)/n[:,None]).T))
  for c in C:
   for s in ['observed','predicted']:
    for t in ['block_delta','agent_delta','angle','block_xy']:
     v=rmse[c,s,t,'within']
     putv(m,c,s+'_'+t+'_within-transfer',v-rmse[c,s,t,'transfer'])
     putv(m,c,s+'_'+t+'_within-Default',v-rmse['Default',s,t,'within'])
     if (c,s,t,'scaled') in rmse:putv(m,c,s+'_'+t+'_scaled-transfer',rmse[c,s,t,'scaled']-rmse[c,s,t,'transfer'])
     if c in ['10','12','13','14']:putv(m,c,s+'_'+t+'_within-same_hue_dark',v-rmse[str(int(c)-8),s,t,'within'])
    for mode in ['within','transfer']:
     putv(m,c,s+'_'+mode+'_block_agent_rmse',rmse[c,s,'block_extra',mode])
  for u in rows(cache/f'probe_{m}_{i}.csv'):
   if u['group']=='contact' and u['target']=='block_extra' and u['mode'] in ['within','transfer']:
    k=m,u['color'],u['source']+'_'+u['mode']+'_block_agent_rmse'
    assert np.isclose(pa[k][-1][0],float(u['rmse']))
  totals=rows(cache/f'energy_{m}_{i}.csv')
  for c in C:
   sub=[r for r in totals if r['color']==c and r['center']=='within']
   mats=[]
   for group in ['contact','free']:
    x=np.zeros((15,4))
    for r in sub:
     if r['group']==group:x[int(r['start'])]=[float(r[t]) for t in ('R','P','L','D')]
    R0,P0,L0,D0=(draw@x).T;mats.append((R0/D0,L0/R0,P0/R0))
   for t,x,y in zip(['rho','response','P_R'],*mats):putv(m,c,'free-contact_'+t,y-x)
  print(m,i)
 summarize({k:v for k,v in pa.items() if len(v)==3},'paired_diagnostics.csv')
if __name__=='__main__':run()
