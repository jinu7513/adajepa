from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
read=lambda f:list(csv.DictReader((P/f).open()))
G=read('geometry_pairs.csv');S=read('dispersion.csv');E=read('spectra.csv');C=read('calibration.csv');F=read('calibration_folds.csv');T=read('train_transfer.csv');N=read('normalizers.csv');D=read('temporal_consistency.csv');K=read('performance_context.csv')
models=('D7','S7','C7');colors=('default','blue','green','redBlock');palette=['#777777','#2475dc','#1eaa61','#df3434']
def row(rows,**kwargs):return next(r for r in rows if all(r[k]==str(v) for k,v in kwargs.items()))
def geo(m,k):return row(G,model=m,dimension=k,color_a='default',color_b='redBlock')
def cal(m,k,method,evaluation):return row(C,model=m,dimension=k,color_a='default',color_b='redBlock',method=method,evaluation=evaluation)
def fmt(x):return f'{float(x):.4f}'
def ci(r,k):return f"{fmt(r[k])} [{fmt(r[k+'_low'])}, {fmt(r[k+'_high'])}]"
lines=['# Full384D audit: wider distribution or reordered geometry?','', 'Original joint seed0/epoch5 D7/S7/C7. Every state-geometry number below uses128 exactly paired validation windows from21 trajectories. Coordinates in both3D and384D use the **full384D TRAIN/default centered RMS radius** as denominator, fixed per model. PCA uses768 TRAIN rows:256 matched physical windows rendered in default/blue/green. Red never fits the PCA. No inference, training, simulation or deployment was performed.','', '## 1. Does Red have a larger radius?','', '|Model|Space|Default centered radius|Red centered radius|Red/default radius,95% trajectory interval|Centroid displacement|Paired displacement|','|---|---|---:|---:|---:|---:|---:|']
for m in models:
 for k in (3,384):
  g=geo(m,k);x=row(S,model=m,dimension=k,color='default');y=row(S,model=m,dimension=k,color='redBlock')
  lines.append(f'|{m}|{k}D|{fmt(x["centered_radius"])}|{fmt(y["centered_radius"])}|{ci(g,"radius_ratio")}|{fmt(g["centroid_shift"])}|{fmt(g["paired_rms"])}|')
s=geo('S7',384);s3=geo('S7',3);frac=float(row(N,model='S7')['pooled_train_top3_fraction'])*100
lines+=['',f'S7’s full384D Red/default centered-radius ratio is **{fmt(s["radius_ratio"])}**, versus **{fmt(s3["radius_ratio"])}** in the published3D projection. The first3 PCs explain only **{frac:.2f}%** of pooled TRAIN variance. A matched displacement of {fmt(s["paired_rms"])} TRAIN radii is not the Red cloud’s radius or its scale gain. Centroid shift and within-color dispersion must be kept separate.','','![Dispersion and covariance spectra](dispersion_shape.png)','','Full centroid coordinates and all384 covariance eigenvalues/proportions are exported in centroids.csv and spectra.csv. Covariance uses denominatorN, with trace=radius². Numerical ranks use a relative1e-10 threshold; estimates are sample-limited, not counts of useful physical dimensions.','','## 2. Is relative layout preserved in3D and384D?','','|Model|Space|Distance Spearman,95% interval|Pearson|Distance slope|Scale-only distance residual|Matched5-NN overlap|Shuffled Spearman|','|---|---|---:|---:|---:|---:|---:|---:|']
for m in models:
 for k in (3,384):
  g=geo(m,k);lines.append(f'|{m}|{k}D|{ci(g,"distance_spearman")}|'+ '|'.join(fmt(g[z]) for z in ('distance_pearson','distance_slope','distance_scale_residual','knn5_overlap','shuffled_distance_spearman'))+'|')
lines+=['', 'Distance correlations use8128 distinct state pairs descriptively; they are not8128 independent observations. The intervals resample21 physical trajectories500times, carrying all their states together. Repeated copies of the same original state are excluded from the bootstrap pair list. NN overlap is descriptive and excludes the query state. No color-specific standardization is applied.','','![Paired inter-state distances](paired_distances.png)','','The distance slope is fitted to scalar inter-state distances, whereas the isotropic coordinate map below must preserve coordinate directions. These slopes answer different questions; a rotation can preserve every distance while failing a translation-plus-scale coordinate fit.','','## 3. Can translation and a single positive scale explain Red?','','All maps in this section use paired Default/Red calibration and are **oracle diagnostics**. Same-sample explained fraction is descriptive. Crossvalidated predictions are evaluated on trajectories absent from calibration; five shared trajectory folds are fixed in advance. Values are1−SSE/target-centered-sum-of-squares, pooled over all out-of-fold states. Negative values are retained.','','|Model|Space|Map|Same-sample explained fraction|Held-out-trajectory explained fraction|Shuffled-calibration explained fraction|Same-sample scale|','|---|---|---|---:|---:|---:|---:|']
for m in models:
 for k in (3,384):
  for method in ('translation','isotropic','similarity','ridge_affine'):
   rr=[cal(m,k,method,e) for e in ('same_sample','oracle_cv','oracle_cv_shuffled')]
   lines.append(f'|{m}|{k}D|{method}|'+'|'.join(fmt(r['explained_fraction']) for r in rr)+'|'+(fmt(rr[0]['alpha']) if method in ('isotropic','similarity') else '—')+'|')
ss=cal('S7',384,'isotropic','same_sample');cv=cal('S7',384,'isotropic','oracle_cv');aff=cal('S7',384,'ridge_affine','oracle_cv')
lines+=['',f'S7 full384D translation+isotropic-scale explains **{100*float(ss["explained_fraction"]):.2f}% in sample**, and **{100*float(cv["explained_fraction"]):.2f}% out of fold**. The fixed ridge-affine map explains **{100*float(aff["explained_fraction"]):.2f}% out of fold**. These numerical fits quantify the residual deformation; none is zero-shot because Red calibration examples were used.', '', 'The affine penalty is fixedlambda1 in the shared normalized coordinates. No Red tuning or model selection occurred. Full384D Procrustes has unconstrained directions outside the at-most~100-state calibration span, so its fitted rotation must not be interpreted as a uniquely recovered global appearance transform. The map may include reflections. Fold-specific scores, counts and scales are retained separately in calibration_folds.csv; their spread is not independent-training-seed uncertainty.','','## 4. Does TRAIN-only canonicalization transfer to Red?','','A single map is fitted on TRAIN default/blue/green features, each targeting its paired default feature. It then maps held-out-state Red→default. This defines a testable unseen-color canonicalization problem; it does not assume that a known-color transform uniquely defines Default→Red. The384D table reports residual variance ratio (lower better;1 equals target centered variation).','','|Model|Input color|Identity|Translation|Isotropic|Ridge affine|','|---|---|---:|---:|---:|---:|']
for m in models:
 for color in colors:
  rr=[row(T,model=m,dimension=384,input_color=color,method=method) for method in ('identity','translation','isotropic','ridge_affine')]
  lines.append(f'|{m}|{color}|'+'|'.join(fmt(r['residual_variance_ratio']) for r in rr)+'|')
lines+=['', 'A contrary control is retained: C7 TRAIN-only ridge canonicalization worsens Red residual variance ratio0.03423→0.04633. Its Red-oracle held-out similarity and ridge maps also worsen error versus identity (0.07096/0.19142 versus0.03417). Flexible alignment is not universally beneficial, particularly when coordinates are already nearly aligned.', '', 'A lower Red canonicalization error establishes transfer only for this fixed estimator/cohort. Mapping toward256 centered default training targets can discard directions (target span rank≤255), so better canonicalization does not prove invertibility or information preservation. For D7, blue/green are available diagnostic colors but were not in the original encoder’s training support.','','![Oracle versus TRAIN-only transformation generalization](transform_generalization.png)','','## 5. Is covariance shape preserved after scale removal?','','|Model|Space|Trace-normalized covariance gap|Eigenvalue-proportion L1 gap|Dominant subspace overlap|','|---|---|---:|---:|---:|']
for m in models:
 for k in (3,384):
  g=geo(m,k);key='subspace_overlap_k1' if k==3 else 'subspace_overlap_k3'
  lines.append(f'|{m}|{k}D|{fmt(g["cov_shape_fro"])}|{fmt(g["spectrum_L1"])}|{fmt(g[key])} (k{1 if k==3 else 3})|')
lines+=['', 'The covariance gap is the Frobenius norm after dividing each covariance by its own trace. Pure positive scaling predicts zero gap; a rotation preserves the eigenvalue proportions but can change this coordinate-oriented gap. Subspace overlap is mean squared principal-angle cosine; orientation is unstable near repeated eigenvalues. Full384D empirical covariance rank is at most127 here. See all colors, k2/k16 overlaps, spectra and anisotropy in the CSVs.','','## 6. Cached temporal transitions: a separate question','','The same128-window cache includes the next visual latent and the same five-control action chunks. Translation cancels in temporal differences. This is observed temporal delta, not a multi-action fixed-history bank. Each oracle transform is fitted only to current-state calibration rows and applied to held-out trajectory deltas. TRAIN maps use no Red fitting. Full384D comparison:','','|Model|Procedure|Map|Temporal cosine|Relative delta error|Predicted/transformed-to-target RMS ratio|','|---|---|---|---:|---:|---:|']
for r in D:
 if r['dimension']=='384' and r['method'] in ('identity','isotropic','ridge_affine'):
  lines.append('|'+r['model']+'|'+r['procedure']+'|'+r['method']+'|'+'|'.join(fmt(r[k]) for k in ('cosine','relative_mse','rms_ratio'))+'|')
lines+=['', 'The earlier S7 temporal-delta cosine around0.718 came from270 transitions/15 trajectories. It must not be substituted for this128-window cohort, for the3D state-distance correlation, or for H3 candidate-response fidelity.','','## 7. Prediction and actual success: contextual evidence only','','|Model|384D state-distance Spearman|128-window red visual Q|H3 action-response cosine|H3 response NSE (mean over starts)|Red deployment success|','|---|---:|---:|---:|---:|---:|']
for r in K:lines.append('|'+r['model']+'|'+'|'.join(fmt(r[k]) for k in ('full384_distance_spearman','cached_temporal_Q_128windows','action_response_cosine','action_response_nse_mean_of_starts'))+'|'+f"{float(r['red_success_pct']):.1f}%"+'|')
lines+=['', 'Deployment outcomes were rechecked against50 terminal outcomes per cell:15 cells/750 tasks, five evaluation seeds per model, fixed original joint encoder-training seed0. The response bank has15 starts/32 candidates/H3 and is not the128-window state-geometry cohort. These three models do not support correlation significance or a causal claim linking geometry to success. No mapped representation was deployed. D0 remains the broader performance baseline but is outside this requested three-model geometry audit.','','## 8. What is and is not established?','','The three distinct claims are: marginal dispersion, preservation of matched-state geometry, and predictability/usefulness under actions and goals. Radius increase alone cannot establish uniform expansion; high distance correlation alone cannot establish coordinate invariance; successful oracle affine calibration cannot establish unseen-color transfer. Use the full-dimensional radius/shape, out-of-fold residual and TRAIN-only error together. A geometry-preserving transform may still distort the native goal metric or interact with proprioceptive cost.','','[Limitations and unavailable pixel checks](LIMITATIONS.md) · [Protocol](PROTOCOL.md) · [Validation](validation.json) · [Provenance](manifest.json) · [Geometry/intervals](geometry_pairs.csv) · [Fits](calibration.csv) · [TRAIN transfer](train_transfer.csv) · [GPT handoff](GPT_HANDOFF.md)']
lines[2:2]=['**Finding:** Reject the simple full-space uniform-widening interpretation for S7. Its Red radius grows only2.17% in384D, while pair-distance Spearman remains0.896. Translation+scale explains38.34% on held-out trajectories; oracle orthogonal+scale explains88.72%. Relative layout is substantially preserved despite a meaningful coordinate reorientation and residual deformation. TRAIN-only ridge canonicalization transfers partially to Red (residual variance ratio0.1321 versus identity0.9744), but is not an invertible transform or a deployed improvement.', '']
lines+=['', 'Oracle Default→Red CV and TRAIN-only Red→default canonicalization have different targets, target variances and calibration sample counts. Their explained fractions must not be compared as if they were the same test.']
(P/'RESULTS.md').write_text('\n'.join(lines)+'\n')
fig,axs=plt.subplots(2,3,figsize=(14,8))
for j,m in enumerate(models):
 ax=axs[0,j]
 for offset,dim in [(-.18,3),(.18,384)]:
  values=[float(row(S,model=m,dimension=dim,color=c)['centered_radius']) for c in colors];ax.bar(np.arange(4)+offset,values,.36,label=f'{dim}D',alpha=.85)
 ax.set_xticks(range(4),['Default','Blue','Green','Red']);ax.set_title(m);ax.set_ylabel('Radius / full TRAIN-default radius');ax.legend()
 for c,color in zip(colors,palette):
  rr=[r for r in E if r['model']==m and r['dimension']=='384' and r['color']==c];ev=np.array([float(r['fraction']) for r in rr]);axs[1,j].semilogy(np.arange(1,129),np.maximum(ev[:128],1e-12),label=c,color=color)
 axs[1,j].set_xlabel('Covariance eigenvalue index');axs[1,j].set_ylabel('Fraction of within-color variance');axs[1,j].set_ylim(1e-6,1);axs[1,j].legend(fontsize=8)
fig.suptitle('Matched128 validation states /21 trajectories; same scale across3D and384D\nBottom: normalized covariance shape, empirical rank≤127');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(P/f'dispersion_shape.{ext}',dpi=160)
plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(13,8))
for i,dim in enumerate((3,384)):
 for j,m in enumerate(models):
  data=read(f'distances_{m}_{dim}.csv');x=np.array([float(r['default']) for r in data]);y=np.array([float(r['red']) for r in data]);g=geo(m,dim);ax=axs[i,j];ax.hexbin(x,y,gridsize=35,mincnt=1,bins='log',cmap='viridis');xx=np.array([0,x.max()]);ax.plot(xx,xx*float(g['distance_slope']),color='orangered',lw=1);ax.set_title(f'{m} {dim}D: Spearman {float(g["distance_spearman"]):.3f}');ax.set_xlabel('Default inter-state distance');ax.set_ylabel('Red inter-state distance')
fig.suptitle('8128 paired distances per panel; descriptive pairs, uncertainty clusters21 trajectories\nDistances use full TRAIN/default radius; orange=best distance scale');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(P/f'paired_distances.{ext}',dpi=160)
plt.close(fig)
fig,axs=plt.subplots(2,3,figsize=(14,8));methods=['identity','translation','isotropic','similarity','ridge_affine']
for j,m in enumerate(models):
 for offset,e in [(-.25,'same_sample'),(0,'oracle_cv'),(.25,'oracle_cv_shuffled')]:
  values=[max(float(cal(m,384,k,e)['residual_variance_ratio']),1e-8) for k in methods];axs[0,j].bar(np.arange(5)+offset,values,.25,label=e)
 axs[0,j].set_yscale('log');axs[0,j].set_xticks(range(5),['identity','translate','isotropic','similarity','affine'],rotation=30);axs[0,j].set_title(m+' Default→Red oracle');axs[0,j].set_ylabel('Residual / target centered variance');axs[0,j].legend(fontsize=7)
 for k,c in enumerate(colors):
  values=[max(float(row(T,model=m,dimension=384,input_color=c,method=method)['residual_variance_ratio']),1e-8) for method in ['identity','translation','isotropic','ridge_affine']];axs[1,j].bar(np.arange(4)+(k-1.5)*.2,values,.2,label=c,color=palette[k])
 axs[1,j].set_yscale('log');axs[1,j].set_xticks(range(4),['identity','translate','isotropic','affine'],rotation=30);axs[1,j].set_ylabel('Residual / default centered variance');axs[1,j].set_title('TRAIN-only canonicalization to default');axs[1,j].legend(fontsize=7)
fig.suptitle('Full384D: oracle calibration is different from unseen-color transfer\nFixed ridge penalty1;5 trajectory folds; lower is better');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(P/f'transform_generalization.{ext}',dpi=160)
