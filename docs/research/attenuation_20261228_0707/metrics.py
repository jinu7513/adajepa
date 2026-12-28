from common import *
def energies(r,p):
 e=p-r;d=r-r[:,:1];dot=lambda a,b:(a*b).sum((-1,-2))
 return dict(R=dot(r,r),P=dot(p,p),L=dot(e,e),A0=dot(d,d),E0=dot(e-e[:,:1],e-e[:,:1]),dotR=dot(r,r[:,:1]),dotE=dot(e,e[:,:1]),zeroP=dot(-p[:,:1]-d,-p[:,:1]-d))
def ratios(a,b):
 R,P,L,A,E,V,Z,Q=a.values()
 D,F,G=R[...,0:1],P[...,0:1],L[...,0:1]
 rho=div(R,D);cos=div(V,np.sqrt(R*D));base=div(G,D)+np.zeros_like(R);tr=div(E,A)
 return dict(rho=rho,rho_hat=div(P,F),P_RD=div(P,D),P_R=div(P,R),A=A/b,E=E/b,U_D=div(A,D),tracking=tr,response=div(L,R),L_RD=div(L,D),cos=cos,default_term=div(G,A),shift_term=div(L,A),cross_term=div(-2*Z,A),limit=base,gap=tr-base,zero_difference_gap=tr-1,zero_response_tracking=div(Q,A),removal_gap=div(E-Q,A),residual_U=div(A,D)-(1+rho-2*np.sqrt(rho)*cos),residual_tracking=tr-div(G+L-2*Z,A))
def geom(z):
 dot=lambda x,y:(x*y).sum((-1,-2))
 D=dot(z[:,:1],z[:,:1]);R=dot(z,z);s=dot(z,z[:,:1])
 a=np.maximum(0,div(s,D));cv=np.maximum(0,div(s.sum(0)-s,D.sum(0)-D))
 loss=lambda b:np.maximum(0,R-2*b*s+b*b*D)
 dist=np.stack([[pdist(v) for v in start] for start in z])
 return dict(alpha=a,root_rho=np.sqrt(div(R,D)),oracle=div(loss(a),R),cv_alpha=cv,heldout=div(loss(cv),R),rank=corr(dist,dist[:,:1]),raw=R,oracle_sum=loss(a),heldout_sum=loss(cv))
def main():
 v=locked();raw=[];metrics=[];terms=[];geometry=[];gs=[];boot=collections.defaultdict(list)
 starts={(t['model'],int(t['seed']),int(t['start']),t['color']):t for t in rows(M/'starts.csv') if t['kind']=='panel'}
 ref={(t['model'],int(t['seed']),t['color'],t['metric']):t for t in rows(M/'runs.csv')}
 for m,i in fits:
  z=np.stack([loadpanel(m,i,j)[0] for j in range(15)])
  assert z.shape==(15,18,2,32,394) and np.isfinite(z).all()
  r,p0=ctr(z[...,:384]).transpose(2,0,1,3,4)
  B0=float(starts[m,i,0,'Default']['B'])
  assert all(B0==float(starts[m,i,j,c]['B']) for j in range(15) for c in C)
  a=energies(r,p0)
  for new,old in [('R','R'),('L','loss'),('A0','sumA'),('E0','sumE')]:
   np.testing.assert_allclose(a[new],[[float(starts[m,i,j,c][old]) for c in C] for j in range(15)],rtol=1e-10,atol=1e-10)
  b={k:draw@x/32 for k,x in a.items()};u=ratios(b,B0);s=ratios({k:x/32 for k,x in a.items()},B0)
  for t in ['residual_U','residual_tracking']:assert np.nanmax(abs(u[t]))<1e-9
  for k,c in enumerate(C):
   h=key(m,i,k)
   for j in range(15):
    raw.append(dict(**h,start=j,n=32,B=B0,**{t+'_sum':x[j,k] for t,x in a.items()},**{t:x[j,k] for t,x in s.items()},near=int(min(a['R'][j,k],a['A0'][j,k],a['P'][j,0])<=1e-12*a['R'][j,0])))
   for t in ['U_D','tracking','response','A','E']:
    if k or t!='tracking':np.testing.assert_allclose(u[t][0,k],float(ref[m,i,c,t]['value']),atol=1e-10,rtol=1e-10)
   vals={t:x[0,k] for t,x in u.items()}
   metrics.append(dict(**h,n=480,B=B0,**{t+'_sum':x[:,k].sum() for t,x in a.items()},**{t:x[0,k] for t,x in b.items()},**vals,**{t+'_mean_start':np.nanmean(x[:,k]) if np.isfinite(x[:,k]).any() else np.nan for t,x in s.items()}))
   record=dict(**h,**{t:vals[t] for t in ['default_term','shift_term','cross_term','tracking','limit','gap','zero_difference_gap','zero_response_tracking','removal_gap','residual_U','residual_tracking']})
   for t in ['zero_difference_gap','removal_gap']:
    x=s[t][:,k];record.update({t+'_wins':int((x<0).sum()),t+'_losses':int((x>0).sum()),t+'_ties':int((x==0).sum()),t+'_valid':int(np.isfinite(x).sum())})
   terms.append(record)
   for t,x in {**b,**u}.items():
    if np.isfinite(x[0,k]):boot[m,c,t].append(x[:,k].copy())
  for label,z0 in [('observed',r),('predicted',p0)]:
   g=geom(z0)
   for k,c in enumerate(C):
    for j in range(15):gs.append(dict(**key(m,i,k),source=label,start=j,**{t:x[j,k] for t,x in g.items()}))
    means={}
    for t,x in g.items():
     if t in ('raw','oracle_sum','heldout_sum'):continue
     a=x[:,k];val=div(draw@np.nan_to_num(a),draw@np.isfinite(a))
     if t in ['oracle','heldout']:
      val=div(draw@g[t+'_sum'][:,k],draw@g['raw'][:,k])
     boot[m,c,label+'_'+t].append(val);means[t]=val[0]
    geometry.append(dict(**key(m,i,k),source=label,**means,degenerate=int(np.isnan(g['rank'][:,k]).sum())))
  print(m,i)
 for m,c,t,y in [('S7','13','response',3.123),('S7','13','response_mean_start',4.972),('S7','13','tracking',.557),('S7','13','rho',.107),('C7','12','response',.875),('C7','12','response_mean_start',1.089)]:
  x=np.mean([r[t] for r in metrics if r['model']==m and r['color']==c]);print(m,c,t,x);assert abs(x-y)<.001
 for r in rows(X/'color_paired.csv'):
  if r['seed']=='all' and r['color'].isdigit():
   k=r['color'];assert abs(np.mean(boot['S7',k,'U_D'],0)[0]-np.mean(boot['C7',k,'U_D'],0)[0]-float(r['delta']))<1e-10
 for m in models:
  for k in [12,13,14,10]:
   for t in ['rho','rho_hat','response','tracking','observed_rank','predicted_rank','observed_heldout','predicted_heldout']:
    boot[m,f'{k}-{k-8}',t]=[x-y for x,y in zip(boot[m,str(k),t],boot[m,str(k-8),t])]
 for f,a in [('metrics_by_seed',metrics),('tracking_terms',terms),('geometry',geometry),('geometry_starts',gs),('energy_starts',raw)]:write(out/(f+'.csv'),a)
 summarize(boot,'intervals.csv')
if __name__=='__main__':main()
