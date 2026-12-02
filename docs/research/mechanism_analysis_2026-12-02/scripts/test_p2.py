import numpy as np
from p2 import partition,probe

def test_balanced_partition_matches_known_color_and_state():
 color=np.array([-2.,2.])[:,None,None]*np.array([1.,0.])[None,None]
 state=np.arange(9)[None,:,None]*np.array([0.,1.])[None,None]
 out=partition(color+state)
 assert out['interaction_fraction']<1e-20
 assert np.isclose(out['color_mean_fraction']+out['state_mean_fraction'],1.)

def test_train_only_pca_and_cv_are_unchanged_by_red_inputs():
 rng=np.random.default_rng(88);x=rng.normal(size=(36,8));y=x[:,:2]+rng.normal(size=(36,2))*.2;episodes=np.repeat(np.arange(12),3)
 a,pa=probe(x,x,y,episodes,{'default':x[:3],'redBlock':x[:3]+1000})
 b,pb=probe(x,x,y,episodes,{'default':x[:3],'redBlock':x[:3]-1000})
 assert pa==pb
 for k in a:
  assert a[k][1]==b[k][1]
  assert np.array_equal(a[k][0]['default'],b[k][0]['default'])
