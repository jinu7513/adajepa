"""Cache-only endpoint metrics; float64 arithmetic and no fitted transformation."""
import numpy as np

def match(a,b):
 for key in ('episode','transition','physical_state','physical_delta','actions'):
  if not np.array_equal(a[key],b[key]):raise ValueError('Mismatched '+key)

def terms(d):
 z,y,delta=[np.asarray(d[k],dtype=np.float64) for k in ('z','next_z','predicted_delta')]
 pred=z+delta
 observed=y-z
 # Stored float32 differences may have one subtraction-rounding discrepancy.
 np.testing.assert_allclose(observed,d['observed_delta'],rtol=1e-5,atol=1e-6)
 err=np.sum((pred-y)**2,axis=1);copy=np.sum(observed**2,axis=1)
 olderr=np.sum((delta-np.asarray(d['observed_delta'],dtype=float))**2,axis=1)
 np.testing.assert_allclose(err,olderr,rtol=2e-5,atol=1e-6)
 return z,y,err,copy,float(np.max(abs(err-olderr)))

def summarize(z,y,err,copy):
 n,dim=y.shape;p=err.sum()/(n*dim);c=copy.sum()/(n*dim)
 vt=np.mean((y-y.mean(0))**2);vs=np.mean(np.sum((z-z.mean(0))**2,1))
 if min(c,vt)<=1e-12:raise ValueError('Unstable denominator; inspect rather than floor it')
 return dict(prediction_MSE=p,copy_MSE=c,Q=err.sum()/copy.sum(),target_variance=vt,
             target_normalized_error=p/vt,state_variance=vs,state_radius=np.sqrt(vs),
             temporal_transition_RMS=np.sqrt(c*dim),state_relative_variance=vs/np.mean(np.sum(z*z,1)) if np.any(z) else None)

def bootstats(y,err,copy,episodes,indices):
 ids=np.unique(episodes);ns=[];pe=[];ce=[];sy=[];sy2=[]
 for ep in ids:
  mask=episodes==ep;ns.append(mask.sum());pe.append(err[mask].sum());ce.append(copy[mask].sum());sy.append(y[mask].sum(0));sy2.append((y[mask]**2).sum())
 n=np.array(ns)[indices].sum(1);p=np.array(pe)[indices].sum(1)/(n*y.shape[1]);c=np.array(ce)[indices].sum(1)/(n*y.shape[1]);mean=np.array(sy)[indices].sum(1)/n[:,None]
 variance=np.array(sy2)[indices].sum(1)/(n*y.shape[1])-np.mean(mean**2,1)
 if np.any(c<=1e-12) or np.any(variance<=1e-12):raise ValueError("Unstable bootstrap denominator")
 return dict(prediction_MSE=p,copy_MSE=c,Q=p/c,target_normalized_error=p/variance)
