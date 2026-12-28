from common import *
def analyze():
 locked()
 ref={(r['model'],int(r['seed']),int(r['start']),int(r['candidate'])):r for r in rows(X/'decision_candidates.csv')}
 costs=[];audit=[];raw=[];boot=collections.defaultdict(list);ii,jj=np.triu_indices(32,1)
 for m,i in fits:
  tmp=collections.defaultdict(list)
  f=W/f"action_offset_cache14/{m}_{i}.npz";assert sha(f)==read(f.parent/"files.json")[str(f)];anchor=np.load(f)
  for j in range(15):
   b=banks(j);diff=b['end'].astype(float)-b['goal_state']
   block=sq(diff[:,2:4])/400+(np.arctan2(np.sin(diff[:,4]),np.cos(diff[:,4]))/(np.pi/9))**2
   y,g=loadpanel(m,i,j)
   x=y[...,:384];r=ctr(x);h=x.mean(2)-g[:,None,:384]
   v=sq(x-g[:,None,None,:384])/384
   non=sq(y[...,384:]-g[:,None,None,384:])/10
   native=v+non
   for l,src in enumerate(['obs','pred']):
    for k,c in enumerate(['D','R']):
     a=np.array([float(ref[m,i,j,n][src+'_'+c]) for n in range(32)])
     t=native[k,l]
     z=anchor[f"1_{j}_{k}"][l+1].astype(float);goal=anchor[f"goal{j}_{k}"][0].astype(float)
     np.testing.assert_allclose(z,y[k,l],rtol=1e-7,atol=.002);np.testing.assert_allclose(goal,g[k],rtol=1e-7,atol=.002)
     exact=sq(z[:,:384]-goal[:384])/384+sq(z[:,384:]-goal[384:])/10
     np.testing.assert_array_equal(exact,a)
     audit.append(dict(model=m,seed=i,start=j,color=c,source=src,anchor_exact=True,panel_cost_pass=bool(np.allclose(a,t,rtol=1e-7,atol=1e-6)),max_abs=abs(t-a).max(),same_order=int(np.array_equal(np.argsort(t),np.argsort(a))),same_best=int(t.argmin()==a.argmin())))
   known=native[:,0];choice=np.argmin(native,axis=-1)
   for l,lab in enumerate(['observed','predicted']):
    p=r[:,l];u=h[:,l]
    lin=2*(u[:,None]*p).sum(-1)/384;quad=sq(p)/384
    gap=lambda x:x[:,ii]-x[:,jj]
    np.testing.assert_allclose(gap(v[:,l]),gap(lin)+gap(quad),atol=1e-12)
    w=non[:,l];t=native[:,l];z=v[:,l]
    var=lambda a:a.var(-1)
    cov=2*((z-z.mean(-1,keepdims=True))*(w-w.mean(-1,keepdims=True))).mean(-1)
    np.testing.assert_allclose(var(z)+var(w)+cov,var(t),atol=1e-12)
    scalar=np.sqrt(sq(p).sum(-1)/sq(p[0]).sum())
    stat=dict(varV=var(z),varP=var(w),twice_cov=cov,varTotal=var(t),rankV=corr(t,z),rankP=corr(t,w),rankDefault=corr(t,t[:1]),rankActual=corr(t,known),h2=sq(u),h2_ratio=sq(u)/sq(u[0]),scale=scalar,linear_gap2=(gap(lin)**2).mean(-1),quad_gap2=(gap(quad)**2).mean(-1),gap_cross=2*(gap(lin)*gap(quad)).mean(-1),visual_gap2=(gap(z)**2).mean(-1),mean_norm2=sq(x[:,l].mean(1)),goal_norm2=sq(g[:,:384]))
    for k,c in enumerate(C):
     for n in range(32):raw.append(dict(**key(m,i,k),start=j,source=lab,candidate=n,V=z[k,n],P=w[k,n],total=t[k,n],linear=lin[k,n],quadratic=quad[k,n],block=block[n]))
     a=scalar[k]
     tests=dict(native=t[k],visual=z[k],proprio=w[k],response_scale=a*lin[0]+a*a*quad[0]+w[0],joint_scale=a*a*z[0]+w[0])
     for mode,val in tests.items():
      ix=np.flatnonzero(val==val.min())
      r0=dict(**key(m,i,k),start=j,source=lab,mode=mode,chosen=int(ix[0]),ties=len(ix),switch_default=int(choice[0,l] not in ix),switch_color=int(choice[k,l] not in ix),block_regret=block[ix].mean()-block.min(),native_regret=div(known[k,ix].mean()-known[k].min(),np.ptp(known[k])).item(),vs_default=float(corr(val,t[0])),vs_native=float(corr(val,t[k])))
      if mode=='native':r0.update({f:a0[k] for f,a0 in stat.items()})
      costs.append(r0)
      for f in ['switch_default','switch_color','block_regret','native_regret','vs_default','vs_native']+ (list(stat) if mode=='native' else []):
       tmp[c,lab+'_'+mode+'_'+f].append(r0[f])
  for (c,t),vals in zip(tmp, (draw@np.array(list(tmp.values())).T).T):boot[m,c,t].append(vals)
  print(m,i)
 write(out/'cost_audit.csv',audit);write(out/'costs.csv',costs);write(cache/'candidate_costs.csv',raw)
 print('reference differences',sum(not x['same_order'] for x in audit),sum(not x['same_best'] for x in audit))
 summarize(boot,'cost_summary.csv')
if __name__=='__main__':analyze()
