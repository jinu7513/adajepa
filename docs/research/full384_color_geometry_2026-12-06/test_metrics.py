import importlib.util,json
from pathlib import Path
import numpy as np
from scipy.spatial.distance import pdist
P=Path(__file__).resolve().parent
s=importlib.util.spec_from_file_location('geom',P/'analyze.py');g=importlib.util.module_from_spec(s);s.loader.exec_module(g)
def test_identical_dispersion_distances_and_covariance():
 x=np.random.default_rng(4).normal(size=(80,8));r=g.distance_stats(pdist(x),pdist(x))
 assert abs(r['distance_spearman']-1)<1e-12 and g.radius(x)/g.radius(x)==1
 cov,e,v=g.spectrum(x);np.testing.assert_allclose(e.sum(),g.radius(x)**2)

def test_uniform_expansion_translation_and_alpha():
 x=np.random.default_rng(1).normal(size=(80,8));y=2.4*x+np.arange(8)
 w,b,alpha=g.fit(x,y,'isotropic');assert abs(alpha-2.4)<1e-12
 np.testing.assert_allclose(x@w+b,y,atol=1e-12)
 assert abs(g.distance_stats(pdist(x),pdist(y))['distance_spearman']-1)<1e-12
 np.testing.assert_allclose(g.radius(y)/g.radius(x),2.4)

def test_shuffling_preserves_marginals_but_breaks_pair_geometry():
 rng=np.random.default_rng(12);x=rng.normal(size=(80,8));y=x[rng.permutation(80)]
 np.testing.assert_allclose(g.radius(x),g.radius(y));assert abs(g.distance_stats(pdist(x),pdist(y))['distance_spearman'])<.25
 assert g.errors(y,x)['residual_variance_ratio']>1

def test_translation_changes_displacement_not_relative_distances():
 x=np.random.default_rng(1).normal(size=(80,8));y=x+5
 np.testing.assert_allclose(pdist(x),pdist(y),atol=1e-12);np.testing.assert_allclose(g.radius(x),g.radius(y))
 assert np.mean((x-y)**2)>0

def test_orthogonal_scale_preserves_spectrum_and_recovers_map():
 rng=np.random.default_rng(9);x=rng.normal(size=(80,8));q,_=np.linalg.qr(rng.normal(size=(8,8)));y=1.5*x@q+3
 w,b,alpha=g.fit(x,y,'similarity');np.testing.assert_allclose(x@w+b,y,atol=1e-12)
 ex=g.spectrum(x)[1];ey=g.spectrum(y)[1];np.testing.assert_allclose(ey,ex*2.25,atol=1e-12)

def test_published_coordinate_and_metric_parity():
 d=json.loads((P/'validation.json').read_text());assert d['metric_rows_reproduced']==36
 assert d['max_coordinate_error']<1e-7 and d['max_metric_error']<1e-7 and d['checkpoint_hashes_verified']==3
