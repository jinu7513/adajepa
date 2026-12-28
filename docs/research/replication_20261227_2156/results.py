from gate27 import *
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
lockplan()
W1=d.W5
ep=defaultdict(list)
for t in rows(M/'tasks.csv'):ep[t['model'],int(t['seed']),t['color']].append(t)
starts=defaultdict(list)
for pattern in ['metric_*csv','red_*csv']:
 for f in sorted(O.glob(pattern)):
  for r in rows(f):
   key=r['model'],int(r['seed']),r['color']
   if pattern.startswith('red') and key in starts and starts[key][0]['kind']=='panel':continue
   starts[key].append(dict(**r,kind='panel' if pattern.startswith('metric') else 'anchor'))
out=[];stats=[];runs=[];store={};raw={}
def summary(x):
 if not np.isfinite(x[0]):return dict(value='',lo='',hi='',loo_min='',loo_max='')
 lo,hi=ci(x[1:10001])
 return dict(value=x[0],lo=lo,hi=hi,loo_min=x[-15:].min() if len(x)==10016 else '',loo_max=x[-15:].max() if len(x)==10016 else '')
def record(m,i,c,metric,x,**kw):
 store[m,i,c,metric]=x
 runs.append(dict(model=m,seed=i,color=c,metric=metric,**summary(x),**kw))
for (m,i,c),r in starts.items():
 assert [int(v['start']) for v in r]==list(range(15));out+=r
 def val(k):return np.array([float(a[k]) for a in r])
 for k,n,e in [('A','sumA','B'),('E','sumE','B'),('U_D','sumA','D'),('tracking','sumE','sumA'),('response','loss','R'),('rawA','sumA',None),('rawE','sumE',None),('offset','mean_offset',None)]:
  u=val(n);v=val(e)*(32 if e=='B' else 1) if e else np.full(15,1 if k=='offset' else 32)
  a,b=W1@u,W1@v
  record(m,i,c,k,np.divide(a,b,out=np.full_like(a,np.nan),where=b>0),num=sum(u),den=sum(v),zero=int(b[0]==0))
write(M/'starts.csv',out)
for (m,i,c),r in ep.items():
 assert len(r)==50 and [int(a['task']) for a in r]==list(range(50))
 ids=[int(a['episode']) for a in r];assert len(set(ids))==48
 w=np.vstack([np.ones(50)/50,weights(ids)])
 x=np.array([int(a['success']) for a in r]);raw[m,i,c]=x
 record(m,i,c,'success_pp',100*w@x,num=sum(x),den=50)
 record(m,i,c,'logit',np.log((50*w@x+.5)/(50*(w@(1-x))+.5)))
for m,i in {(k[0],k[1]) for k in starts}:
 for k in ['A','E','U_D','tracking','response','rawA','rawE']:
  a=[store.get((m,i,c,k)) for c in colors[5:]]
  if all(v is not None for v in a):record(m,i,'panel',k,np.mean(a,axis=0))
write(M/'runs.csv',runs)
def contrast(name,seed,c,k,x,**kw):stats.append(dict(contrast=name,seed=seed,color=c,metric=k,**summary(x),**kw))
for group,ii in [('0',[0]),('1',[1]),('2',[2]),('rep12',[1,2]),('all012',[0,1,2])]:
 def get(m,c,k):
  if c=='gap':return get(m,'redBlock',k)-get(m,'default',k)
  return np.mean([store[m,i,c,k] for i in ii],axis=0)
 for c in ['panel','Red','default','redBlock','gap']:
  for k in (['success_pp','logit'] if c in ('default','redBlock','gap') else ['A','rawA','E','rawE','tracking','response','U_D']):
   v={};sg={}
   for x in ['S','C']:
    for s,b in [(7,6),(5,4)]:
     try:
      val=get(x+str(s),c,k)-get(x+str(b),c,k);v[x,s]=val
      meta={}
      if len(ii)==1 and k=='success_pp' and c!='gap':
       a=raw[x+str(s),ii[0],c]-raw[x+str(b),ii[0],c];meta=dict(wins=sum(a>0),losses=sum(a<0))
      contrast(x+str(b)+'to'+str(s),group,c,k,val,**meta)
     except KeyError:pass
    if (x,7) in v and (x,5) in v:
     v[x]=v[x,7]-v[x,5];contrast('J_'+x,group,c,k,v[x],reversal=int(v[x,7][0]*v[x,5][0]<0))
    for mode in ['SG','late']:
     try:
      m=x+'7';a=get(m+'-'+mode,c,k)-get(m,c,k);sg[x,mode]=a;meta={}
      if len(ii)==1 and k=='success_pp' and c!='gap':
       ar=raw[m+'-'+mode,ii[0],c]-raw[m,ii[0],c];meta=dict(wins=sum(ar>0),losses=sum(ar<0))
      contrast(x+'_'+mode,group,c,k,a,**meta)
     except KeyError:pass
   for mode in ['SG','late']:
    if ('C',mode) in sg and ('S',mode) in sg:contrast('I_'+mode,group,c,k,sg['C',mode]-sg['S',mode])
   if 'S' in v and 'C' in v:contrast('J_C-J_S',group,c,k,v['C']-v['S'])
   if ('C',7) in v and ('S',7) in v:contrast('C67-S67',group,c,k,v['C',7]-v['S',7])
   if c=='panel' and k=='U_D':
    a=get('S7',c,k)-get('C7',c,k);contrast('V5_S7-C7',group,c,k,a)
    if group=='all012':
     np.testing.assert_allclose([a[0],*ci(a[1:10001])],[.322,.278,.360],atol=.0005)
     assert sum(get('S7',j,'tracking')[0]<1 for j in colors[5:])==14
write(M/'contrasts.csv',stats)
def at(name,c,k):return next(v['value'] for v in stats if (v['seed'],v['contrast'],v['color'],v['metric'])==('0',name,c,k))
np.testing.assert_allclose([at('J_S','redBlock','success_pp'),at('J_C','redBlock','success_pp'),at('J_C','default','success_pp'),at('J_S','Red','A')],[16,30,6,.147],atol=.001)
fig,axs=plt.subplots(1,4,figsize=(14,3.7),layout='constrained')
for ax,i in zip(axs[1:],range(3)):
 for x,color in [('C','#00867b'),('S','#ad4e17'),('D','#536383')]:
  for j in (4,6):
   pts=[(x+str(n),i,'Red') for n in (j,j+1)]
   for m,_,c in pts:
    if (m,i,c,'A') in store:
     axs[0].scatter(store[m,i,c,'A'][0],store[m,i,c,'E'][0],c=color,marker=['o','s','^'][i],s=26)
   if all((*v,'A') in store for v in pts):
    ax.plot([0,1],[store[(*v,'A')][0] for v in pts],marker='o',linestyle='--' if j==4 else '-',color=color,label=x+str(j)+'→'+str(j+1))
 ax.set(xticks=[0,1],xticklabels=['Direct','Residual'],title=f'Red · seed {i}',ylim=(0,.22),ylabel='A');ax.legend(fontsize=7)
axs[0].plot([0,.28],[0,.28],':',color='.4');axs[0].set(xlabel='A',ylabel='E',title='Red · E = A reference')
fig.savefig(M/'factorial.png',dpi=160);plt.close()
traj=[]
for x in 'SC':
 for i in [0,1]:
  for mode in ['ON','SG','late']:
   if i and mode=='late':continue
   label=x+'7'+('-ref' if mode in ['ON','late'] else '-SG')
   for step in [0,100,300,1000,3000,61929,185787,309645]:
    f=(K if not i else H/(label+'_1'))/'observations'/label/f'{step}.json'
    if mode=='late':f=O/'continuation'/label/'late/observations'/label/f'{step}.json'
    if mode=='ON' and (step>=61929 or i):f=K/f'curve_{x}7_{step}.json' if not i else O/f'curve_{x}7_{i}_{step}.json'
    t=read(f) if f.exists() else {}
    traj.append(dict(pair=x,seed=i,mode=mode,step=step,available=bool(t),**{k:t.get(k) for k in ['F','app','state','transition','action','weights','checkpoint','rng','gpu_rng','history','target','action_hash','proprio_hash']}))
write(M/'trajectory.csv',traj)
fig,axes=plt.subplots(2,3,figsize=(11,5.7),layout='constrained')
for axrow,x in zip(axes,'SC'):
 for ax,k in zip(axrow,['F','app','state']):
  for mode in ['ON','SG','late']:
   for seed in range(2):
    rr=[r for r in traj if r['pair']==x and r['seed']==seed and r['mode']==mode and r['available']]
    if rr:ax.scatter([1+t['step'] for t in rr],[t[k] for t in rr],label=mode+str(seed),s=27)
  ax.set(xscale='log',yscale='log',title=x+' · '+k,xlabel='Completed updates + 1');ax.legend(fontsize=7)
fig.savefig(M/'trajectory.png',dpi=155);plt.close()
fig,ax=plt.subplots(figsize=(7,3.3),layout='constrained')
for j,r in enumerate(t for t in stats if t['contrast'] in ['S_SG','C_SG','S_late','C_late'] and t['metric']=='success_pp' and t['seed'] in ('0','1')):
 ax.plot([r['lo'],r['hi']],[j,j],color='#326b86');ax.scatter(r['value'],j,color='#326b86');ax.text(1,j,'  '.join([r['contrast'],r['seed'],r['color']]),va='center',fontsize=8)
ax.set(xlim=(-105,75),yticks=[],xlabel='Adaptive success change (pp) · paired 95% interval');ax.axvline(0,color='.7');fig.savefig(M/'effects.png',dpi=155);plt.close()
