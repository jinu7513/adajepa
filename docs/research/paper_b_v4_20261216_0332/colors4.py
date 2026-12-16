from probes4 import *
from scenes import conditions
w=paired(range(15));meta=[original(j) for j in range(15)]
assert len({r['episode'] for b,r in meta})==15
truth=np.stack([b['end'] for b,r in meta]).astype(float)
labs=[r for j in range(15) for r in read(K/f'scenes{j}.json')['labels']]
l=lambda k:np.array([r[k] for r in labs]).reshape(15,32)
dist=l('distance')
masks=dict(all=dist>=0,near=dist<60,mid=(dist>=60)&(dist<120),far=dist>=120)
for k in ['overlap','occluded','contact']:
 masks[k]=l(k)>0;masks['no_'+k]=l(k)==0
out=[];raw=[];starts=[];effects=[];pool={}
def agg(x):return w@x.mean(1)
def effect(m,c,t,v,name,claim):
 effects.append(dict(claim=claim,scope='retrospective' if claim=='H4/B1' else 'prospective new colors',model=m,seed=0,condition=c,latent=t,metric=name,**summary(v)))
for m in ['C7','S7','D7']:
 r2=radius(m);dec=probes(m)
 q,_=lib['load'](m,'train');s,_=labels(q,'train');relative_spread=np.linalg.norm((s[:,2:4]-s[:,:2]).std(0))
 Z0=[]
 for j in range(15):
  p=K/f'{m}_{j}.npz';assert read(p.with_suffix('.json'))['hash']==sha(p)
  Z0.append(np.load(p)['z'][...,:384])
 Z0=ctr(np.array(Z0,float).transpose(1,2,0,3,4))
 for c,(color,agent) in enumerate(conditions):
  key=dict(model=m,seed=0,color=color,agent=agent)
  y,z=Z0[c];d,u=Z0[3 if 3<=c<6 else 0]
  en=dict(E=sq(y),L=sq(z-y),A=sq(y-d),T=sq(z-u-y+d),ED=sq(d),LD=sq(u-d),P=sq(z-u))
  for j in range(15):
   a={k:v[j].mean() for k,v in en.items()}
   starts.append(dict(**key,start=j,radius2=r2,**a))
   if c in (1,2):
    old=next((r for r in rows(U/('violet.csv' if c==2 else 'tracking_starts.csv')) if r['model']==m and r['seed']=='0' and int(r['start'])==j and r.get('bank','H1')=='H1' and r.get('basis','full')=='full'),None)
    if old:np.testing.assert_allclose([a[k]/r2 for k in ['A','P','T']],[float(old[k]) for k in ['A','P','E']],rtol=.002,atol=1e-6)
  a={k:agg(v) for k,v in en.items()}
  stats=dict(**{k+'_norm':v/r2 for k,v in a.items()},U_D=a['A']/a['ED'],retention=a['E']/a['ED'],response=a['L']/a['E'],excess=(a['L']-a['LD'])/r2)
  if a['A'][0]:stats['tracking']=a['T']/a['A']
  for name,v in stats.items():effect(m,color+'_'+agent,'response',v,name,'H4/B1' if c<3 else 'H4/B2')
  pool[m,c,'response']=stats
  for t in ['observed','predicted']:
   idx=int(t=='predicted')
   if c==0 and not idx:uncentered=np.stack([np.load(K/f'{m}_{j}.npz')['z'][...,:384] for j in range(15)]).astype(float)
   x=uncentered[:,c,idx]
   pred={k:x@a+b for k,(a,b,_,_) in dec.items()}
   err={k:pred[k]-truth[:,:,s] for k,s in [('block',slice(2,4)),('agent',slice(0,2))]}
   rel=truth[:,:,2:4]-truth[:,:,:2];err['relative']=err['block']-err['agent']
   ang=np.angle(np.exp(1j*(np.arctan2(*pred['angle'].transpose(2,0,1))-truth[:,:,4])))
   ms={k:sq(v) for k,v in err.items()};ms['angle']=ang**2
   for j in range(15):raw.append(dict(**key,latent=t,start=j,**{k+'_mse':v[j].mean() for k,v in ms.items()}))
   pool[m,c,t]={k:np.sqrt(agg(v)) for k,v in ms.items()}
   for name,h in masks.items():
    if not h.any():continue
    for k,v in ms.items():
     rm=np.sqrt(v[h].mean());row=dict(**key,latent=t,stratum=name,n=h.sum(),starts=h.any(1).sum(),target=k,rmse=rm,alpha=dec[k][2] if k in dec else '')
     if name=='all':row.update(summary(pool[m,c,t][k]))
     if k=='angle':row.update(mae=np.abs(ang[h]).mean(),bias=ang[h].mean(),normalized=np.sqrt((2-2*np.cos(ang[h])).mean())/dec[k][3])
     else:
      e=err[k][h];true=dict(block=truth[:,:,2:4],agent=truth[:,:,:2],relative=rel)[k][h]
      if k=='relative':
       spread=relative_spread
      else:spread=dec[k][3]
      row['normalized']=rm/spread
      for i,axis in enumerate('xy'):
       var=true[:,i].var();row['R2_'+axis]=1-(e[:,i]**2).mean()/var if var>1e-10 else ''
       row['bias_'+axis]=e[:,i].mean()
      if k!='relative' and row['starts']>=3:row['toward_px']=((e*rel[h]).sum(-1)/np.linalg.norm(rel[h],axis=1)).mean()*(1 if k=='agent' else -1)
     out.append(row)
 for t in ['observed','predicted','response']:
  for k in (['response','retention'] if t=='response' else ['agent','block','relative','angle']):
   v=lambda c:pool[m,c,t][k]
   for name,x in [('Violet_blue-alt',v(2)-v(5)),('Default_blue-alt',v(0)-v(3)),('rescue',v(2)-v(5)-v(0)+v(3)),('novel-Violet',v(6)-v(2))]:effect(m,name,t,x,k,'H4/B2')
for c in [1,2]:
 for k in ['U_D','excess','tracking','response']:
  v=pool['S7',c,'response'][k]-pool['C7',c,'response'][k]
  effect('S7-C7',conditions[c][0],'response',v,k,'H4/B1')
  if k in ['U_D','excess']:assert abs(v[0]-dict(U_D=[0,.577,.499],excess=[0,.044,-.039])[k][c])<.002
for f,a in [('object_probes',out),('object_starts',raw),('color_starts',starts)]:
 for r in a:r.update(claim='H4/B2' if r['agent']=='alt' or r['color']=='novel' else 'H4/B1',scope='prospective new colors' if r['agent']=='alt' or r['color']=='novel' else 'retrospective')
 write(f+'.csv',a)
write('violet_contrasts.csv',effects)
