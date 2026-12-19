from env5 import *
from scipy.stats import kendalltau
check()
W5=np.vstack([np.ones(15)/15,weights(range(15)),(1-np.eye(15))/14])
def summary(v,d=None):
 v=np.asarray(v,float);d=np.ones(15) if d is None else np.asarray(d,float)
 num=W5@v;den=W5@d
 if not np.all(np.isfinite(v)) or den[0]<=0:return dict(reason='nonfinite input or flat pooled denominator')
 q=np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)
 lo,hi=np.nanpercentile(q[1:10001],[2.5,97.5])
 return dict(value=q[0],lo=lo,hi=hi,loo_min=np.nanmin(q[-15:]),loo_max=np.nanmax(q[-15:]),influential=np.nanargmax(abs(q[-15:]-q[0])),largest=np.argmax(abs(v)),max_share=abs(v).max()/max(abs(v).sum(),1e-30),num=v.sum(),den=d.sum(),invalid_draws=int(np.isnan(q[1:10001]).sum()))
def ratio(n,d):return n/d if d else np.nan
def gap(x):return (x[:,None]-x)[np.triu_indices(len(x),1)]
def energy(x):return sq(x).mean()
def best(c):return np.flatnonzero(c==c.min())
def order(c):return np.argsort(c,kind='stable')
def rank(d,r):
 a,b=d-d.mean(),r-r.mean()
 return dict(tau=kendalltau(d,r).statistic,cos=ratio(a@b,np.linalg.norm(a)*np.linalg.norm(b)),top5=len(set(order(d)[:5])&set(order(r)[:5]))/5,agree=int(np.array_equal(best(d),best(r))))
def diff(d,r):
 x=gap(d);y=gap(r-d)
 np.testing.assert_allclose([x@x,y@y],[len(d)*sq(d-d.mean()),len(d)*sq(r-d-(r-d).mean())],atol=1e-9,rtol=1e-8)
 return dict(num=y@y,den=x@x,Adec=ratio(y@y,x@x),flat=int(np.ptp(d)==0),near=int(np.ptp(d)<=1e-10 or x@x<=1e-12),**rank(d,r))
def decomp(y,g):
 mu=y.mean(1);u=mu-g;r=ctr(y);b=u[1]-u[0];d=r[1]-r[0]
 dd,rd,dr,rr=[sq(u[i]+r[k]) for i,k in [(0,0),(1,0),(0,1),(1,1)]]
 a,p,t=rd-dd,dr-dd,2*(d@b)
 np.testing.assert_allclose(rr-rd-dr+dd,t,atol=1e-9,rtol=1e-8)
 np.testing.assert_allclose([dd,rr],sq(y-g[:,None]),atol=1e-9,rtol=1e-8)
 np.testing.assert_allclose(gap(rr-dd),gap(a+p+t),atol=1e-9,rtol=1e-8)
 return dict(DD=dd,RD=rd,DR=dr,RR=rr,common=a,response=p,interaction=t),dict(mean2=sq(mu[1]-mu[0]),goal2=sq(g[1]-g[0]),b2=sq(b),centered=energy(d))
def tests():
 q=np.arange(32.);assert diff(q,100*q)['Adec']==9801 and rank(q,100*q)['agree']==1
 assert np.isnan(diff(q*0,q)['Adec']) and len(best(q*0))==32
 assert best(np.array([1+1e-12,1]))[0]==1
 y=np.arange(96.).reshape(32,3);g=np.ones(3)
 for j,k in [(0,0),(4,4),(4,0)]:
  a,_=decomp(np.stack([y,y+j]),np.stack([g,g+k]))
  assert np.array_equal(a['RR'],a['DD'])==(j==k)
  assert np.all(a['interaction']==0)
 ix=np.random.default_rng(1215).permutation(32);np.testing.assert_array_equal(gap(q[ix][np.argsort(ix)]),gap(q))
def cache(m,i):
 if m in ('D7','S7','C7'):
  p=W/f'action_offset_cache14/{m}_{i}.npz';assert sha(p)==read(p.parent/'files.json')[str(p)]
 else:
  p=(V if '-' in m else Z)/f'{m}_{i}.npz'
  meta=read(p.with_suffix('.json'));assert sha(p)==meta['cache'] and sha(directory(m,i)/'checkpoints/model_5.pth')==meta['checkpoint']
 return p
def refrows():
 return [r for r in rows(Y/'repeat6.csv') if r['model']=='D6' and r['bank']=='H1' and not any(t['model']=='D6' and t['seed']=='1' for t in rows(N/'mechanism.csv'))]+[r for p in [N/'mechanism.csv',*Y.glob('endpoint_*-SG.csv')] for r in rows(p) if r['mode']=='joint' and r['bank']=='H1' and r['model'] in ['S7','C7','D7','C6','S6','D6','P50','C7-SG','S7-SG']]
def physical(b):
 a=b['end'].astype(float)-b['goal_state'].astype(float)
 block=sq(a[:,2:4])/400+(np.arctan2(np.sin(a[:,4]),np.cos(a[:,4]))/(np.pi/9))**2
 return block,block+sq(a[:,:2])/400
def base(j):
 p=bank/f'start_{j:03}.npz';assert sha(p)==read(X/'bank.json')[p.name]
 b=dict(np.load(p));assert len(np.unique(b['actions'],axis=0))==32
 return b
def expand(r):return {k+'_'+s:y for k,t in r.items() for s,y in t.items()}
def main():
 tests();cand=[];starts=[];dec=[];summ=[];validation={}
 legacy={(r['model'],int(r['seed']),int(r['start']),int(r['color'])):r for r in rows(A/'decisions.csv') if r['mode']=='joint' and r['h']=='1' and r['goal']=='15'}
 banks=[base(j) for j in range(15)]
 for ref in refrows():
  m=ref['model'];i=int(ref['seed']);key=dict(model=m,seed=i);B2=float(ref['radius2']);path=cache(m,i)
  z=np.load(path);data=[]
  for j,b in enumerate(banks):
   ids=dict(**key,start=j);block,pose=physical(b)
   if f'state{j}' in z:np.testing.assert_array_equal(z[f'state{j}'][0],b['goal_state'])
   x,y,p=np.stack([z[f'1_{j}_{c}'] for c in range(2)],1).astype(float)
   g=np.array([z[f'goal{j}_{c}'][0] for c in range(2)],float)
   np.testing.assert_allclose(y[0,:,384:],y[1,:,384:],atol=1e-5)
   d,r=ctr(y[:,:,:384]);v,u=ctr(p[:,:,:384]);a=energy(r-d);err=energy(u-v-r+d)
   record=dict(**ids,B=B2,actual=a,error=err,A=a/B2,E=err/B2,U_D=ratio(a,energy(d)),D_energy=energy(d),R_energy=energy(r),response_loss=energy(u-r),swap_loss=energy(v-r))
   cols=dict(block=block,pose=pose)
   for label,t in [('obs',y),('pred',p)]:
    vis,geo=decomp(t[:,:,:384],g[:,:384]);non=sq(t[:,:,384:]-g[:,None,384:])/10
    terms=[gap(vis[k])/384 for k in ['common','response','interaction']]+[gap(non[1]-non[0])]
    mix={f't{l}{k}':(1 if l==k else 2)*(terms[l]@terms[k]) for l in range(4) for k in range(l,4)}
    sub={k:vis[k]/384+non[1] for k in ['DD','RD','DR','RR']}
    native=sq(t[:,:,:384]-g[:,None,:384])/384+non
    np.testing.assert_allclose(sum(mix.values()),sq(gap(native[1]-native[0])),atol=1e-9,rtol=1e-8)
    dec.append(dict(**ids,source=label,**geo,**mix))
    cols.update({label+'_'+k:arr for k,arr in {**vis,**{'fixed_'+k:w for k,w in sub.items()},'D':native[0],'R':native[1],'nonD':non[0],'nonR':non[1]}.items()})
    record.update(expand({label+'_native':diff(*native),label+'_visual':diff(vis['DD']/384,vis['RR']/384),label+'_swap':diff(sub['RR'],sub['RD'])}))
    record[label+'_b2']=geo['b2']
   for c,k in enumerate('DR'):
    true=cols['obs_'+k];pr=cols['pred_'+k];ix=best(pr)
    record[k+'_block']=block[ix].mean()-block.min()
    record[k+'_native']=ratio(true[ix].mean()-true.min(),np.ptp(true))
    if (m,i,j,c) in legacy:
     old=legacy[m,i,j,c]
     np.testing.assert_allclose([record[k+'_native'],record[k+'_block']],[float(old['regret']),float(old['block'])],atol=1e-6)
   true=cols['obs_R'];idx=order(true);five=idx[1:5];opt=idx[0]
   record.update(ties=len(best(true)),margin=true[idx[1]]-true[opt])
   for k in ['DD','RD','DR','RR']:
    pr=cols['pred_fixed_'+k];ix=best(pr)
    record.update(expand({k:dict(chosen=int(ix[0]),ties=len(ix),block=block[ix].mean()-block.min(),pose=pose[ix].mean()-pose.min(),native=ratio(true[ix].mean()-true.min(),np.ptp(true)),winner_gap=true[ix].mean()-true.min(),inv=np.mean(pr[five]<pr[opt]),local_mse=np.mean(((pr[five]-pr[opt])-(true[five]-true[opt]))**2))}))
   for k in ['native','visual']:
    def shift(l):return gap(cols[l+'_R']-cols[l+'_D']) if k=='native' else gap(cols[l+'_RR']-cols[l+'_DD'])/384
    record[k+'_shift_error']=sq(shift('pred')-shift('obs'))
   record.update(switch=1-record['pred_swap_agree'],**{k+'_delta':record['RD_'+k]-record['RR_'+k] for k in ('block','native','pose')})
   for l in range(32):cand.append(dict(**ids,candidate=l,**{k:arr[l] for k,arr in cols.items()}))
   data.append(record)
  z.close();starts+=data
  def arr(k):return np.array([r[k] for r in data])
  np.testing.assert_allclose([arr(k).mean() for k in ['A','E','R_native','RD_native']],[float(ref[k]) for k in ['A','E','native','transfer']],atol=1e-6)
  validation[m+str(i)]=dict(cache=sha(path),starts=15,anchors=['A','E','native','transfer'])
  ratios={'tracking':('error','actual'),'response':('response_loss','R_energy'),'swap':('swap_loss','R_energy'),'U_D':('actual','D_energy')}
  for k in ('visual','native'):ratios[k+'_shift_NSE']=(k+'_shift_error','obs_'+k+'_num')
  for k in data[0]:
   if k.endswith('_Adec'):ratios[k]=(k[:-4]+'num',k[:-4]+'den')
  for k in [k for k in data[0] if k not in ids and k not in ratios and not k.endswith('_chosen')]+list(ratios):
   summ.append(dict(**key,metric=k,**(summary(*(arr(t) for t in ratios[k])) if k in ratios else summary(arr(k)))))
  print(m,i,*[round(arr(k).mean(),4) for k in ['RR_block','RD_block','switch']])
 write(X/'decision_candidates.csv',cand);write(X/'decision_starts.csv',starts);write(X/'decision_summary.csv',summ);write(X/'cost_decomposition.csv',dec)
 save(X/'decision_validation.json',dict(validation=validation,atol=1e-9,rtol=1e-8,tests='identity, shared and candidate translation, scaling, flat, tie, near tie, permutation, 2bt, signed cross terms'))
if __name__=='__main__':main()
