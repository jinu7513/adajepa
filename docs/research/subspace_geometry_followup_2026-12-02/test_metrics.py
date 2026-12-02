import numpy as np
from metrics import basis,project,overlap,elite_weights,quality,wrap

def test_projector_native_cost_and_error_parity():
 rng=np.random.default_rng(1);u=np.linalg.qr(rng.normal(size=(384,16)))[0];p,y,g=rng.normal(size=(3,32,384));prop=rng.normal(size=(32,10));pg=p-g
 for x in [p-y,pg]:assert np.allclose(np.sum(x*x,1),np.sum(project(x,u)**2,1)+np.sum((x-project(x,u))**2,1),rtol=1e-12)
 weighted=np.c_[pg/np.sqrt(384),prop/np.sqrt(10)]
 assert np.allclose((weighted**2).sum(1),(pg**2).mean(1)+(prop**2).mean(1))
 assert np.allclose(project(project(pg,u),u),project(pg,u))

def test_zero_rank_and_undefined_equal_dimension_overlap():
 b=basis(np.ones((20,384)));assert b['rank']==0 and b['erank']==0;assert np.isnan(overlap(b,b,4))

def test_tied_elites_expectation_and_permutation_invariance():
 t=np.arange(32,dtype=float);s=t==0;c=np.ones(32);r=quality(c,t,s,t,t)
 assert np.isclose(r['top1_success'],1/32) and np.isclose(r['top5_success'],1/32)
 assert np.isclose(r['top1_regret'],15.5)
 q=np.random.default_rng(2).permutation(32);assert r==quality(c[q],t[q],s[q],t[q],t[q])
 c=np.array([0.,1,1,1,2]);assert np.allclose(elite_weights(c,2),[.5,1/6,1/6,1/6,0])

def test_crossfit_heldout_and_red_cannot_change_basis():
 rng=np.random.default_rng(3);a=rng.normal(size=(15,32,20));folds=np.array_split(np.random.default_rng(20261220).permutation(15),3)
 for held in folds:
  fit=np.setdiff1d(np.arange(15),held);x=a[fit]-a[fit].mean(1,keepdims=True);u=basis(x.reshape(-1,20),False)
  modified=a.copy();modified[held]+=10000;v=basis((modified[fit]-modified[fit].mean(1,keepdims=True)).reshape(-1,20),False)
  assert np.array_equal(u['w'],v['w']) and not set(fit)&set(held)

def test_wrapped_angle_and_direct_increment():
 assert np.isclose(wrap(2*np.pi-.1),-.1)
 rng=np.random.default_rng(4);p,z=rng.normal(size=(2,32,384));assert np.allclose(z+(p-z),p)
