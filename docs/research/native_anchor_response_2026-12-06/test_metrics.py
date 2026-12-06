import importlib.util
from pathlib import Path
import numpy as np
s=importlib.util.spec_from_file_location('native_analysis',Path(__file__).with_name('analyze.py'));m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def test_perfect_response_can_invert_goal_order():
 y=np.array([[0.],[1.],[2.]]);p=y+10;g=np.ones_like(y)*2
 c,parts,_=m.factorial(p,y,g,0)
 assert np.argmin(c['A'])==0 and np.argmin(c['D'])==2
 np.testing.assert_allclose(c['B'],c['D']);np.testing.assert_allclose(c['C'],c['A'])
 assert m.ranking(c['A'],c['D'])['inversion']==1

def test_all_references_identity_and_signed_pair_decomposition():
 rng=np.random.default_rng(5);y=rng.normal(size=(32,20));p=y+rng.normal(size=y.shape);g=rng.normal(size=(1,20));a0=None
 for ref in [-1]+list(range(32)):
  c,parts,_=m.factorial(p,y,g,ref)
  if a0 is None:a0=c
  np.testing.assert_allclose(c['A'],a0['A']);np.testing.assert_allclose(c['D'],a0['D'])
  i,j=np.triu_indices(32,1);delta=c['A']-c['D'];total=sum(parts.values())
  np.testing.assert_allclose(delta[i]-delta[j],total[i]-total[j],atol=1e-12)

def test_tie_weights_and_oracle_native_vs_physical():
 native=np.array([0.,0.,2.]);physical=np.array([3.,1.,0.]);w=m.elite(native,1)
 np.testing.assert_allclose(w,[.5,.5,0]);assert w@native==0 and w@physical>physical.min()
 assert m.ranking(np.zeros(3),np.arange(3.))['disagreement']==.5

def test_partial_visual_oracle_retains_proprio_prediction_error():
 y=np.array([[0.,0.],[1.,0.]]);p=np.array([[3.,5.],[4.,0.]]);g=np.zeros_like(y)
 cs,_,_=m.factorial(p[:,:1],y[:,:1],g[:,:1],0)
 fixed=(p[:,1:]**2).sum(1);full_true=(y*y).sum(1)
 np.testing.assert_allclose(cs['A']+fixed,(p*p).sum(1))
 partial_D=cs['D']+fixed
 assert np.argmin(partial_D)==1 and np.argmin(full_true)==0
 assert m.elite(partial_D,1)@full_true-full_true.min()>0
