from decision import *
def shared():
 out=[]
 for m in ['D7','S7','C7']:
  s=rows(X/'decision_starts.csv')
  def ar(k):return np.array([[float(r[k]) for r in s if r['model']==m and int(r['seed'])==i] for i in range(3)])
  for name,num,den in [('response','response_loss','R_energy'),('swap','swap_loss','R_energy'),('Adec','obs_native_num','obs_native_den'),('predicted_Adec','pred_native_num','pred_native_den'),('shift_NSE','native_shift_error','obs_native_num'),('A','actual','B'),('E','error','B'),('tracking','error','actual')]+[(k,k,None) for k in ['RR_block','RD_block','block_delta','native_delta','pose_delta','switch','pred_native_agree','obs_native_agree','pred_swap_tau','pred_swap_cos','pred_swap_top5','pred_swap_agree','RR_inv','RD_inv','margin','RR_winner_gap','RD_winner_gap']]:
   v=ar(num);q=W5@v.T
   if den:q/=W5@ar(den).T
   x=q.mean(1);lo,hi=ci(x[1:10001]);loo=x[-15:]
   out.append(dict(model=m,metric=name,mean=x[0],lo=lo,hi=hi,loo_min=loo.min(),loo_max=loo.max(),influential=np.argmax(abs(loo-x[0])),largest=np.argmax(abs(v.mean(0))),max_share=abs(v.mean(0)).max()/max(abs(v.mean(0)).sum(),1e-20),seed0=q[0,0],seed1=q[0,1],seed2=q[0,2]))
 write(X/'decision_paired.csv',out)
def panelresults():
 out=[];raw=[];pool={};audit=[]
 banks=[base(j) for j in range(15)]
 for ref in refrows():
  m=ref['model'];i=int(ref['seed']);B2=float(ref['radius2'])
  files=[H/f'panel_{m}_{i}_{j}.npz' for j in range(15)]
  if not all(p.with_suffix('.json').exists() for p in files):
   audit.append(dict(model=m,seed=i,status='missing starts'));continue
  worst=0.;passed=True
  z=np.load(cache(m,i));ys=[];gs=[]
  for j,p in enumerate(files):
   assert sha(p)==read(p.with_suffix('.json'))['hash']
   with np.load(p) as a:y=a['y'].astype(float);g=a['g'].astype(float)
   for c in (0,1):
    for obs,ref0 in [(y[c],z[f'1_{j}_{c}'][1:]),(g[c],z[f'goal{j}_{c}'][0])]:
     assert np.isfinite(obs).all() and np.isfinite(ref0).all()
     worst=max(worst,float(abs(obs-ref0).max()))
     passed &= np.allclose(obs,ref0,rtol=1e-7,atol=.002)
   ys.append(y);gs.append(g)
  audit.append(dict(model=m,seed=i,status='verified' if passed else 'excluded reference mismatch',max_abs=worst))
  if not passed:continue
  ys=np.stack(ys,1);gs=np.stack(gs,1)
  for c,name in enumerate(['Default','Red','Violet','Blue','Green']+list(range(16))):
   key=dict(model=m,seed=i,color=name);a=[]
   for j,b in enumerate(banks):
    block,_=physical(b)
    (yd,pd),(yr,pr)=ys[[0,c],j];gd,gr=gs[[0,c],j]
    def cost(x,g):return sq(x[:,:384]-g[:384])/384+sq(x[:,384:]-g[384:])/10
    d,r,v,u=[ctr(x[:,:384]) for x in [yd,yr,pd,pr]]
    A=energy(r-d);E=energy(u-v-r+d);mu=sq((yr[:,:384]-yd[:,:384]).mean(0))
    pair=np.stack([yd[:,:384],yr[:,:384]]);state=energy(ctr(pair.mean(0)))
    np.testing.assert_allclose(mu+A,energy(pair[1]-pair[0]))
    ld,lr=cost(pd,gd),cost(pr,gr);change=diff(cost(yd,gd),cost(yr,gr))
    entry=dict(**key,start=j,B=B2,offset=A,err=E,mean_offset=mu,total=A+mu,state=state,app=(mu+A)/4,D=energy(d),R=energy(r),Dloss=energy(v-d),Rloss=energy(u-r),num=change['num'],den=change['den'],agreement=int(np.array_equal(best(ld),best(lr))),block=block[best(lr)].mean()-block.min())
    raw.append(entry);a.append(entry)
   def vals(k):return W5@np.array([r[k] for r in a])
   met={k:vals(k) for k in ['B','offset','err','mean_offset','total','app','state','D','R','Dloss','Rloss','num','den','agreement','block']}
   v=vals('offset')
   met.update(U_D=v/vals('D'),A=v/B2,E=vals('err')/B2,retention=vals('R')/vals('D'),response=vals('Rloss')/vals('R'),excess=vals('Rloss')/vals('R')-vals('Dloss')/vals('D'),Adec=vals('num')/vals('den'),pair_fraction=vals('app')/(vals('app')+vals('state')))
   if c:met.update(tracking=vals('err')/v,centered=v/vals('total'))
   row=dict(**key,small=int(v[0]<.001*B2))
   for k,x in met.items():
    row[k]=x[0];row[k+'_lo'],row[k+'_hi']=ci(x[1:10001])
    row[k+'_loo_min']=x[-15:].min();row[k+'_loo_max']=x[-15:].max()
   out.append(row)
   if type(name)==int:pool[m,i,name]=(met['U_D'],met['tracking'])
 write(X/"panel_audit.csv",audit)
 if out:
  write(X/'color_results.csv',out);write(H/'color_starts.csv',raw)
  write(X/'pair_geometry.csv',[r for r in out if type(r['color'])==str])
 paired=[]
 for seed in [0,1,2,'all']:
  ids=[seed] if seed!='all' else range(3)
  if not all((m,i,j) in pool for m in ['S7','C7'] for i in ids for j in range(16)):continue
  effects=[];tracks=[]
  for j in range(16):
   effects.append(np.mean([pool['S7',i,j][0]-pool['C7',i,j][0] for i in ids],0))
   tracks.append(np.mean([pool['S7',i,j][1] for i in ids],0))
  for j,x,t in [*zip(range(16),effects,tracks),('panel',np.mean(effects,0),np.median(tracks,0))]:
   paired.append(dict(seed=seed,color=j,delta=x[0],lo=ci(x[1:10001])[0],hi=ci(x[1:10001])[1],S7_NSE=t[0],NSE_lo=ci(t[1:10001])[0],NSE_hi=ci(t[1:10001])[1],fraction_below=np.mean([z[0]<1 for z in tracks]),fraction_upper_below=np.mean([ci(z[1:10001])[1]<1 for z in tracks])))
 if paired:write(X/'color_paired.csv',paired)
if __name__=='__main__':shared();panelresults()
