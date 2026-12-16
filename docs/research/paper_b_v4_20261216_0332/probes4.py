from cache4 import *
lib={}
exec((U/'actions.py').read_text().split('\nout=[];sub=[]')[0],lib)
os.chdir(F)
def labels(q,c):
 ts=lib['tr' if c=='train' else 'val']
 idx=[(ts[int(i)],5*int(j)) for i,j in zip(q['episode'],q['transition'])]
 a=np.array([t['states'][j] for t,j in idx])
 co=np.array([t['contact'][j:j+5].any() for t,j in idx])
 return a,co
def targets(s):
 return dict(block=s[:,2:4],agent=s[:,:2],angle=np.c_[np.sin(s[:,4]),np.cos(s[:,4])])
def probes(m):
 q,_=lib['load'](m,'train')
 return {k:(*lib['cv'](q['z'],v,q['episode']),np.linalg.norm(v.std(0))) for k,v in targets(labels(q,'train')[0]).items()}
if __name__=='__main__':
 out=[];pair=[];detail=[]
 for prefix in 'DC':
  for n in range(4,8):
   m=prefix+str(n);data=[]
   for c in ['train','default']:
    q,x=lib['load'](m,c);s,co=labels(q,c);a=q['physical_delta'][:,2]
    data.append((x['delta'],q['episode'],co,dict(displacement=q['physical_delta'][:,:2],angle=np.c_[np.sin(a),np.cos(a)],contact=co[:,None].astype(float),**{'step'+str(i):v for i,v in enumerate(np.split(q['actions'],5,1))},actions=q['actions'])))
   x,i,_,t=data[0];z,ep,co,y=data[1]
   for k,v in t.items():
    w,b,l=lib['cv'](x,v,i);pred=z@w+b
    for group,h in [('all',np.ones_like(co)),('contact',co),('free',~co)]:
     e=(pred-y[k])[h];a=y[k][h];var=a.var(0).mean();mse=(e**2).mean()
     out.append(dict(model=m,seed=0,probe=k,stratum=group,n=len(e),episodes=len(set(ep[h])),penalty=l,MSE=mse,variance=var,unexplained=mse/var if var else '',R2=1-mse/var if var else '',mean_MSE=((a-v.mean(0))**2).mean()))
    for j in np.unique(ep):
     h=ep==j;detail.append(dict(model=m,seed=0,probe=k,episode=j,n=h.sum(),MSE=((pred[h]-y[k][h])**2).mean()))
   for c,col in enumerate(['default','redBlock']):
    r=next(r for r in rows(U/'factorial.csv') if r['model']==m and r['color']==col)
    with source(m) as f:
     d,z=ctr(np.stack([f[f'1_{j}_{c}'][1:,:,:384] for j in range(15)]).astype(float)).transpose(1,0,2,3)
    e=lambda x:sq(x).mean()/radius(m)
    pair.append(dict(pair='46' if n%2==0 else '57',model=m,seed=0,color=col,gate=r['gate'],default_action_R2=out[-3]['R2'],actual=e(d),predicted=e(z),error=e(d-z),NSE=e(d-z)/e(d),cos=(d*z).sum()/np.linalg.norm(d)/np.linalg.norm(z),success=r['success']))
   print(m)
 tab('h3_probes.csv',out,'H3');tab('h3_episodes.csv',detail,'H3');tab('h3_pairs.csv',sorted(pair,key=lambda r:(r['color'],r['pair'],r['model'])),'H3')
