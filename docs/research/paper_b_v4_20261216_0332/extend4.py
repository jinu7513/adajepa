from probes4 import *
from collections import defaultdict
w=paired(range(15))
validation=[];per=[];pairs=[];inputs={}
for r in rows('h3_pairs.csv'):
 m=r['model'];col=r['color']
 q,x=lib['load'](m,'train');v,y=lib['load'](m,col)
 for c in ['train',col]:
  p,k=lib['gate'].cache(m,0,c)
  if p.name not in inputs:inputs[p.name]=sha(p)
 s,ct=labels(q,'train');h,cv=labels(v,col)
 def targets3(d,c):
  a=d['physical_delta'][:,2]
  return dict(actions=d['actions'],contact=c.astype(float)[:,None],displacement=d['physical_delta'][:,:2],angle=np.c_[np.sin(a),np.cos(a)],**{f'step{j}':b for j,b in enumerate(np.split(d['actions'],5,axis=1))})
 ref=targets3(v,cv)
 for k,t in targets3(q,ct).items():
  a,b,l=lib['cv'](x['delta'],t,q['episode']);p=y['delta']@a+b;u=ref[k]
  residual=(p-u)**2
  for label,ix in [('all',np.ones(len(u),bool)),('contact',cv),('free',~cv)]:
   var=u[ix].var(0).mean();mse=residual[ix].mean()
   row=dict(model=m,seed=0,color=col,target=k,stratum=label,penalty=l,n=ix.sum(),episodes=len(set(v['episode'][ix])),MSE=mse,variance=var,unexplained=mse/var if var else '',R2=1-mse/var if var else '',mean_MSE=((u[ix]-t.mean(0))**2).mean())
   if k=='angle':row['wrapped_mae']=np.abs(np.angle(np.exp(1j*(np.arctan2(*p[ix].T)-np.arctan2(*u[ix].T))))).mean()
   validation.append(row)
   if label=='all' and k=='actions':
    old=next(d for d in rows(U/'actions.csv') if d['seed']=='0' and d['model']==m and d['color']==col and d['control']=='-1' and d['probe']=='delta')
    assert np.isclose(row['R2'],float(old['R2']))
    r['action_R2']=row['R2']
  for e in np.unique(v['episode']):
   idx=v['episode']==e;per.append(dict(model=m,seed=0,color=col,target=k,episode=e,MSE=residual[idx].mean()))
 with source(m) as f:
  for j in range(15):
   a,b=ctr(f[f'1_{j}_{int(col=="redBlock")}'][1:,:,:384].astype(float))
   pairs.append(dict(model=m,seed=0,color=col,start=j,E=sq(a).mean(),L=sq(a-b).mean()))
 print(m,col)
summary3=[]
for col,reg,pair in itertools.product(['default','redBlock'],'DC',['46','57']):
 for metric in ['NSE','actions','angle','contact','displacement']+['step'+str(i) for i in range(5)]:
  def val(m):
   if metric=='NSE':
    d=[r for r in pairs if r['model']==m and r['color']==col]
    return (w@[r['L'] for r in d])/(w@[r['E'] for r in d])
   return w@[r['MSE'] for r in per if r['model']==m and r['color']==col and r['target']==metric]
  a,b=map(lambda n:val(reg+n),pair)
  summary3.append(dict(regime=reg,pair=pair,seed=0,color=col,metric=metric if metric=='NSE' else metric+'_MSE',before=a[0],after=b[0],**summary(b-a)))
for f,a in [('h3_color_probes',validation),('h3_color_episodes',per),('h3_starts',pairs),('h3_effects',summary3)]:tab(f+'.csv',a,'H3')
save(K/'probe_inputs.json',inputs)
