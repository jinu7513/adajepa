from shared import *
bank=B/'transition_geometry_followup/20261201_v2/full_h1/bank'
wrap=lambda x:np.arctan2(np.sin(x),np.cos(x))
def labels(split):
 states=[];eps=[]
 for f in sorted((B/'C7/contact_diagnostics/replays').glob(split+'_*.npz')):
  with np.load(f) as z:
   states.append(z['states'][::5,2:5]);eps.append(int(z['episode']))
 s=np.asarray(states,float)
 assert s.shape==(48 if split=='train' else 15,21,3)
 return s,np.array(eps)
train,te=labels('train')
val,ve=labels('val')
assert not set(te)&set(ve)
def ridge(x,y):
 a=x.mean(0);b=y.mean(0);s=max(np.sqrt(((x-a)**2).mean()),1e-6)
 u=(x-a)/s
 w=np.linalg.solve(u.T@u+np.eye(x.shape[1]),u.T@(y-b))
 return lambda v:(v-a)/s@w+b
def pose(s):return np.column_stack((s[:,:2],np.cos(s[:,2]),np.sin(s[:,2])))
def change(s):
 d=np.diff(s,axis=1).reshape(-1,3)
 d[:,2]=wrap(d[:,2])
 return d
def geometry():
 out=[];effects=[]
 for epoch in (1,3,5):
  vals={}
  for m in models:
   step=61929*epoch
   if '-' in m:
    p=K/'observations'/m/f'{step}.json'
    r=K/'retained'/m/f'model_{epoch}.json'
    if not (p.exists() and r.exists()):continue
    if epoch==5 and not ready(m):continue
    a=read(p);h=read(r)['hash']
    assert a['probe']==read(R/'residual_dr_v3_2026-12-16_0301/manifest.json')['palette']
   else:
    p=K/f'curve_{m}_{step}.json'
    if not p.exists():continue
    a=read(p);h=a['checkpoint']
   assert a['step']==step and a['model']==m and np.isclose(a['F'],a['app']/a['total'])
   assert sha(run(m)/f'checkpoints/model_{epoch}.pth')==h
   vals[m]=a['F']
   out.append(dict(epoch=epoch,model=m,step=step,checkpoint=h,**{k:a[k] for k in ('F','app','state','total','transition','action')}))
  dif=[vals[m+'-SG']-vals[m] if m in vals and m+'-SG' in vals else None for m in models[:2]]
  dc,ds=dif;ok=None not in dif
  effects.append(dict(epoch=epoch,D_C=dc,D_S=ds,I=dc-ds if ok else None,opposite_signs=dc*ds<0 if ok else None))
 write(D/'geometry.csv',out);write(D/'interaction.csv',effects)
def analyze():
 geometry()
 metrics=[];readouts=[];ranks=[];agg=[]
 phys=[]
 for j in range(15):
  p=bank/f'start_{j:03}.npz'
  assert sha(p)==read(p.with_suffix('.json'))['bank_sha256']
  with np.load(p) as z:
   b=z['end'].astype(float)-z['goal_state'].astype(float)
   phys.append(sq(b[:,2:4])/400+(wrap(b[:,4])/(np.pi/9))**2)
 for m in models:
  if not ready(m):continue
  h=sha(ck(m));p=E/f'{m}_0.npz'
  if '-' in m and (V/p.name).exists():p=V/p.name
  if not p.exists():continue
  q=read(p.with_suffix('.json'))
  assert q['cache']==sha(p) and q['checkpoint']==h
  key=dict(model=m,checkpoint=h)
  with np.load(p) as z:
   np.testing.assert_array_equal(z['ep'],ve.repeat(18))
   tr=z['tr'].astype(float);r2=sq(ctr(tr)).mean()
   assert tr.shape==(864,384)
   posefit=ridge(tr,pose(train[:,2:20].reshape(-1,3)))
   deltafit=ridge(np.diff(tr.reshape(48,18,384),axis=1).reshape(-1,384),change(train[:,2:20]))
   for c,color in enumerate(['default','redBlock']):
    x,y,pred=z[color].astype(float)
    for src,v,target in [('current',x,val[:,2:20]),('observed',y,val[:,3:21]),('predicted',pred,val[:,3:21])]:
     est=posefit(v);t=target.reshape(-1,3)
     errors=[('pose',est[:,:2]-t[:,:2],wrap(np.arctan2(est[:,3],est[:,2])-t[:,2]))]
     if src!='current':
      d=deltafit(v-x)-change(val[:,2:21])
      errors.append(('change',d[:,:2],wrap(d[:,2])))
     for kind,xy,angle in errors:
      readouts.append(dict(**key,color=color,source=src,kind=kind,n=len(t),xy_sse=sq(xy).sum(),angle_sse=(angle**2).sum(),xy_rmse_px=np.sqrt(sq(xy).mean()),angle_rmse_rad=np.sqrt((angle**2).mean())))
    subset=[]
    for j in range(15):
     _,y,pred=z[f'1_{j}_{c}'].astype(float);g=z[f'goal{j}_{c}'].astype(float)
     def cost(x):return sq(x[:,:384]-g[:,:384])/384+sq(x[:,384:]-g[:,384:])/10
     true=cost(y);pc=cost(pred);ix=pc==pc.min();b=phys[j]
     assert np.ptp(true)>0
     row=dict(**key,color=color,start=j,chosen=' '.join(map(str,np.flatnonzero(ix))),native_excess=true[ix].mean()-true.min(),native_range=np.ptp(true),physical_selected=b[ix].mean(),physical_best=b.min())
     row.update(native=row['native_excess']/row['native_range'],physical=row['physical_selected']-row['physical_best'])
     subset.append(row);ranks.append(row)
    agg.append(dict(**key,color=color,n=15,**{k:np.mean([r[k] for r in subset]) for k in ('native','physical')}))
   for name in ['temporal','H1']:
    if name=='temporal':a=np.stack([z[c] for c in ('default','redBlock')])
    else:a=np.array([[z[f'1_{j}_{c}'] for j in range(15)] for c in range(2)]).transpose(0,2,1,3,4)
    x,y,pred=a[...,:384].astype(float).swapaxes(0,1)
    f=ctr if name=='H1' else lambda x:x
    d=f(y-x);err=f(pred-y)
    energy=lambda x:sq(x).mean()
    actual=energy(d[1]-d[0]);loss=energy(err[1]-err[0])
    row=dict(**key,bank=name,radius2=r2,actual=actual,error=loss,A=actual/r2,E=loss/r2,NSE=loss/actual)
    for i,c in enumerate('DR'):
     den=energy(d[i]);num=energy(err[i])
     row.update({c+'_den':den,c+'_num':num,c+('Q' if name=='temporal' else 'NSE'):num/den})
    ref=next(r for r in rows(Y/f'endpoint_{m}.csv' if '-' in m else N/'mechanism.csv') if r['model']==m and r['mode']=='joint' and r['seed']=='0' and r['bank']==name)
    for k in ('A','E','NSE','DQ','RQ','DNSE','RNSE'):
     if k in row:np.testing.assert_allclose(row[k],float(ref[k]),rtol=.005,atol=.0001,err_msg=m+' '+k)
    metrics.append(row)
 assert metrics
 for fn,items in [('diagnostics',metrics),('readout',readouts),('ranking_starts',ranks),('ranking',agg)]:
  write(D/(fn+'.csv'),items)
if __name__=='__main__':analyze()
