from design import *
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
def stat(x):
 lo,hi=ci(x[1:]);return dict(value=x[0],lo=lo,hi=hi)
def output(k,r):
 if r:write(here/(k+'.csv'),r)
w=np.vstack([np.ones(15)/15,weights(range(15))])
def trajectory():
 raw=[];traj=[];contr=[];f={};missing=[];checks=[]
 for m in ['S7','C7']:
  a=O/'continuation'/(m+'-ref');b=path(m+'-late')
  assert read(a/'resume/parity.json')['passed'] and read(b/'switch.json')['first_modified_update']==301
  for k in ['before300','before301','after301','after302']:
   h=read(a/'prefix'/(k+'.json'));assert h==read(a/'resume'/(k+'.json'))
   if k=='before300':assert h==read(b/(k+'.json'))
   checks.append(dict(model=m,event=k,digest=h,resume=True,late_checked=k=='before300'))
 output('resume',checks)
 for m,i in fits:
  for s in steps if not i and m in conditions else [309645]:
   file=dst(m,i,s)
   if not file.exists():
    missing.append(dict(model=m,seed=i,step=s,status='analysis pending' if loc(m,i,s).exists() else 'no checkpoint'));continue
   a=read(file.with_suffix('.json'));assert sha(file)==a['cache'] and sha(loc(m,i,s))==a['hash']
   y=ctr(np.load(file)['y'].astype(float));d,r=y[:,0,0],y[:,1,0];p0,u=y[:,0,1],y[:,1,1]
   z=np.stack([sq(t).sum(1) for t in [d,r,r-d,p0-d,u-r,u-p0-r+d]],1)
   names=['D','R','offset','lossD','lossR','tracking_loss']
   for j,t in enumerate(z):raw.append(dict(model=m,seed=i,step=s,start=j,**dict(zip(names,t))))
   a.update(dict(zip(names,z.sum(0))))
   D0,R0,A0,l,e,h=(w@z).T
   for k,v in dict(offset_raw=A0/32,offset_scaled=A0/32/a['total'],response_D=l/D0,response_R=e/R0,tracking=h/A0).items():
    for key,value in stat(v).items():a[k+('' if key=='value' else '_'+key)]=value
   traj.append(a)
   if i==0:f[m,s]=a['F']
 for t in steps:
  for mode in ['-SG','-late']:
   def delta(m):return f[m+mode,t]-f[m,t] if (m+mode,t) in f and (m,t) in f else None
   x,y=delta('S7'),delta('C7')
   if mode=='-late' and t<=300 and None not in (x,y):assert max(abs(x),abs(y))<1e-6
   contr.append(dict(step=t,mode=mode,D_S=x,D_C=y,D_pair=y-x if None not in (x,y) else None))
 for k,r in [('trajectory',traj),('h1_raw',raw),('unavailable',missing),('interaction',contr)]:output(k,r)
 fig,axes=plt.subplots(2,2,figsize=(12,6),sharex=True,layout='constrained')
 for j,q in enumerate('SC'):
  for i,k in enumerate(['F','state']):
   ax=axes[i,j]
   for suffix,c,symbol in zip(['','-SG','-late'],['#16557d','#c34230','#098866'],['o','x','+']):
    a=[t for t in traj if t['model']==q+'7'+suffix and not t['seed']]
    ax.scatter([steps.index(t['step']) for t in a],[t[k] for t in a],label=suffix[1:] or 'ON',marker=symbol,color=c,s=60)
   ax.set_title(('Same' if j==0 else 'Cross')+' · '+('appearance fraction' if i==0 else 'state variance'));ax.grid(alpha=.2);ax.set_xticks(range(10),['0','100','300','1k','3k','E1','E2','E3','E4','E5'])
 axes[0,0].legend();fig.savefig(here/'trajectory.png',dpi=160);plt.close()
def health_plot():
 fig,axes=plt.subplots(2,2,figsize=(12,6),layout='constrained')
 ms=list(dict.fromkeys(m for m,i in fits))
 for ax,(col,target) in zip(axes.flat,[(k,t) for t in ['block','delta'] for k in ['Default','Red']]):
  for i,src in enumerate(['observed','predicted']):
   r=[a for a in rows(here/'health.csv') if [a[k] for k in ['color','target','trained','group','source']]==[col,target,'Default','all',src]]
   x=[ms.index(a['model'])+.22*i+.04*int(a['seed'])-.15 for a in r]
   y,l,h=[np.array([float(a[k]) for a in r]) for k in ['rmse','lo','hi']]
   ax.errorbar(x,y,yerr=[y-l,h-y],fmt='.',label=src,alpha=.8)
  ax.set_xticks(range(len(ms)),ms,rotation=20);ax.set_title(col+' · block '+('position' if target=='block' else 'displacement')+' RMSE');ax.grid(axis='y',alpha=.2)
 axes[0,0].legend();fig.savefig(here/'health.png',dpi=160);plt.close()
def control():
 d=defaultdict(list);out=[]
 for t in rows(M/'tasks.csv'):
  if t['model'] in conditions:d[t['model'],int(t['seed']),t['color']].append(t)
 for (m,i,c),r in sorted(d.items()):
  if c not in ['default','redBlock']:continue
  b=d[m[:2],i,c];assert len(b)==len(r)==50
  for t,u in zip(r,b):assert all(t[k]==u[k] for k in ['episode','offset','segment_index','task','rollout_and_planner_seed'])
  a=np.array([int(t['success']) for t in r]);v=a-[int(t['success']) for t in b]
  w0=np.vstack([np.ones(50)/50,weights([int(t['episode']) for t in r])])
  out.append(dict(model=m,seed=i,color=c,checkpoint=r[0]['checkpoint'],success=a.sum(),n=50,percent=2*a.sum(),**stat(100*w0@v)))
 output('control_minus_on',out)
def factorial():
 d=defaultdict(list);out=[];a={};contr=[]
 for r in rows(M/'starts.csv'):
  if r['color']=='Red' or r['color'].isdigit():d[r['model'],int(r['seed']),r['color']].append(r)
 from extend import extra
 extra(d)
 for (m,i,c),r in d.items():
  assert [int(t['start']) for t in r]==list(range(15))
  x=np.array([[float(t[k]) for k in ['sumA','sumE','D','R','B']] for t in r]);x[:,4]*=32
  for k,j,l in [('A',0,4),('E',1,4),('tracking',1,0),('retention',3,2)]:
   u=w@x[:,j]/(w@x[:,l]);a[m,i,c,k]=u
   out.append(dict(model=m,seed=i,color=c,metric=k,num=x[:,j].sum(),den=x[:,l].sum(),**stat(u)))
 for m,i in sorted(set(k[:2] for k in a)):
  for k in ['A','E','tracking','retention']:
   if all((m,i,str(j),k) in a for j in range(16)):
    v=a[m,i,'panel16',k]=np.mean([a[m,i,str(j),k] for j in range(16)],0)
    out.append(dict(model=m,seed=i,color='panel16',metric=k,num=16*v[0],den=16,**stat(v)))
   if len(m)==2 and m[1] in '1357':
    n=m[0]+str(int(m[1])-1)
    for c in ['Red','panel16']:
     if (m,i,c,k) in a and (n,i,c,k) in a:contr.append(dict(pair=n+' to '+m,seed=i,color=c,metric=k,**stat(a[m,i,c,k]-a[n,i,c,k])))
 output('factorial',out);output('residual',contr)
if __name__=='__main__':control();factorial();trajectory();health_plot()
