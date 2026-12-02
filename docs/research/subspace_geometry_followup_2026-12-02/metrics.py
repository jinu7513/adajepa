"""Analysis primitives: native visual coordinates, covariance PCA, tie-aware selection."""
import numpy as np

def wrap(x): return np.arctan2(np.sin(x),np.cos(x))
def energy(x): return float(np.mean(np.sum(np.asarray(x)**2,axis=-1)))
def ratio(a,b): return float(a/b) if b>1e-20 else np.nan
def basis(x,center=True):
 x=np.asarray(x,dtype=np.float64); mu=x.mean(0) if center else np.zeros(x.shape[-1]); xx=x-mu
 cov=xx.T@xx/len(xx);w,u=np.linalg.eigh(cov);w=np.maximum(w[::-1],0);u=u[:,::-1]
 tol=max(1e-20,w[0]*1e-10);rank=int((w>tol).sum());q=w[w>tol];q=q/q.sum() if len(q) else q
 return {'u':u,'w':w,'mean':mu,'rank':rank,'erank':float(np.exp(-sum(q*np.log(q)))) if len(q) else 0.,'variance':float(w.sum()),'tol':tol}
def project(x,u): return (x@u)@u.T
def overlap(a,b,k):
 if min(a['rank'],b['rank'])<k:return np.nan
 return float(np.sum((a['u'][:,:k].T@b['u'][:,:k])**2)/k)
def gap(b,k):
 w=b['w'];return ratio(w[k-1]-w[k],w[k-1]) if k<len(w) else np.nan
def fidelity(p,y):
 p=p-p.mean(0);y=y-y.mean(0);ep,ey=energy(p),energy(y);np_=np.linalg.norm(p,axis=1);ny=np.linalg.norm(y,axis=1)
 eps=max(1e-10,1e-8*np.sqrt(max(ep,ey)));ok=(np_>eps)&(ny>eps)
 return {'actual_energy':ey,'predicted_energy':ep,'response_nrmse2':ratio(energy(p-y),ey),'amplitude_ratio':np.sqrt(ratio(ep,ey)),'response_cosine':float(np.mean(np.sum(p[ok]*y[ok],1)/(np_[ok]*ny[ok]))) if ok.any() else np.nan,'valid_cosines':int(ok.sum()),'near_zero_cosines':int((~ok).sum()),'cosine_norm_threshold':eps}
def elite_weights(cost,n):
 """Uniform expected inclusion at a tied cutoff; no candidate-index tie breaking."""
 c=np.asarray(cost,float);n=min(n,len(c));threshold=np.sort(c)[n-1];tol=1e-10*max(1.,np.max(abs(c)))
 ties=abs(c-threshold)<=tol;below=(c<threshold)&~ties
 w=below.astype(float);w[ties]=(n-below.sum())/ties.sum()
 assert abs(w.sum()-n)<1e-9 and (w>=0).all() and (w<=1+1e-9).all()
 return w/n

def quality(cost,t,success,agent,block):
 r={'candidates':len(t),'feasible':float(np.any(success)),'physical_range':float(np.ptp(t))}
 for n in [1,5,10]:
  w=elite_weights(cost,n);oracle=np.sort(t)[:min(n,len(t))].mean()
  r.update({f'top{n}_regret':float(w@t-oracle),f'top{n}_success':float(w@success),f'top{n}_agent_cost':float(w@agent),f'top{n}_block_cost':float(w@block)})
 return r
