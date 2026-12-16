from v3 import *
import eval15 as ev
from omegaconf import OmegaConf as OC
ep=ev.episodes
assert len(set(ep))==48 and len(ep)==50
w=np.random.default_rng(1215).multinomial(48,np.ones(48)/48,10000)[:,np.unique(ep,return_inverse=True)[1]]
w=np.vstack([np.ones(50),w]);n=w.sum(1)
z={};fields=[];cells=[];tasks=[];gates={}
for r in rows(N/'cells.csv'):
 m,i,c=r['model'],int(r['seed']),r['color'];p=Path(r['source']);h=folder(m,i)
 assert r['physical']==ev.physical[c]
 key=m,i,c
 assert key not in z
 cfg=OC.load(p/'.hydra/config.yaml')
 assert OC.load(h/"hydra.yaml").frameskip==5 and cfg.objective.mode=="staged"
 obs=ev.verify(m,i,c,p)
 assert len(obs)==50 and np.isclose(100*obs.mean(),float(r['percent'])) and r['checkpoint']==ev.checkpoint(m,i)
 sel=h/'selection.json';gate='unknown'
 if sel.exists():
  a=read(sel);q=a['checkpoint_metrics']['5'];b=a['baseline']
  assert q['sha256']==r['checkpoint']
  gate='pass' if q['feature_variance']>=.5*b['feature_variance'] and q['effective_rank']>=.5*b['effective_rank'] else 'failed'
  gates[m,i]=dict(model=m,training_seed=i,gate=gate,selected=a['selected_epoch'],variance=q['feature_variance'],rank=q['effective_rank'],variance_ratio=q['feature_variance']/b['feature_variance'],rank_ratio=q['effective_rank']/b['effective_rank'])
 keydata=dict(model=m,training_seed=i,evaluation_seed=100,epoch=5,color=c,gate=gate)
 tasks.extend(dict(**keydata,**v,success=int(y)) for v,y in zip(ev.tasks,obs))
 s=w@obs;z[key]=np.array([s/n*100,np.log((s+.5)/(n-s+.5))])
 cells.append(dict(**keydata,success=int(obs.sum()),percent=100*obs.mean(),n=50,checkpoint=r['checkpoint'],config=r['config'],physical=r['physical'],frameskip=OC.load(h/'hydra.yaml').frameskip,staged=cfg.objective.mode))
write('deployment_cells.csv',tasks);write('deployment_summary.csv',cells);write('gates.csv',gates.values());write('same.csv',[v for v in cells if v['model'] in ['S0','S7']])
save('planner.json',dict(settings=ev.base.SETTINGS,eval=100,seed=1215,replicates=10000,source_episodes=48,bootstrap_task_min=n.min(),bootstrap_task_max=n.max(),task_sha=sha(N/'tasks.csv')))
for m,i,c in list(z):
 if c=='redBlock' and (m,i,'default') in z:z[m,i,'specificity']=z[m,i,c]-z[m,i,'default']
out=[]
for ab,k,c in itertools.product(['CD','SD','CS'],['07','45','67','46','57','T'],list(ev.colors)+['specificity']):
 for tag,ids in [('discovery',[0]),('seed1',[1]),('seed2',[2]),('replication',[1,2]),('all',[0,1,2])]:
  keys=[a+j for a in ab for j in ('4567' if k=='T' else k)]
  miss=[m+'_'+str(i) for m in keys for i in ids if (m,i,c) not in z]
  r=dict(regimes=ab,pair=k,color=c,scope=tag,missing=' '.join(miss))
  if miss:out.append(dict(**r,decision='pending'));continue
  def effect(a,i):
   val=lambda j:z[a+j,i,c]
   return val('7')-val('6')-val('5')+val('4') if k=='T' else val(k[1])-val(k[0])
  X,Y0=[np.stack([effect(a,i) for i in ids]) for a in ab]
  t=(X-Y0).mean(0);lo,hi=ci(t[0,1:])
  label='exploratory'
  if ab=='CD' and k=='07' and c=='redBlock' and tag=='replication':label='small' if t[0,0]<20-1e-10 else 'replicated' if lo>0 else 'uncertain'
  out.append(dict(**r,first=X[:,0,0].mean(),second=Y0[:,0,0].mean(),I=t[0,0],lo=lo,hi=hi,logit=t[1,0],logit_lo=ci(t[1,1:])[0],logit_hi=ci(t[1,1:])[1],sd=(X[:,0,0]-Y0[:,0,0]).std(ddof=1) if len(ids)>1 else 'NA',decision=label))
for r in out:
 if r['regimes']=='CD' and r['scope']=='discovery' and r['pair'] in ['07','T'] and r['color'] in ['redBlock','default']:
  if r['pair']=='07':
   assert np.isclose(r['I'],44 if r['color']=='redBlock' else 0)
   if r['color']=='redBlock':assert round(r['logit'],3)==2.619
  elif r['color']=='redBlock':assert np.isclose(r['I'],46)
write('interactions.csv',out)
v=np.mean([z['C7',i,'redBlock'][0,0]-z['D7',i,'redBlock'][0,0]+z['D0',i,'redBlock'][0,0] for i in (1,2)])
print('constant',v,'cells',len(cells));assert np.isclose(v,71)
