"""Join published geometry with CEM-ON deployment by model/condition, not by task."""
from pathlib import Path
import csv,json,re,hashlib
import numpy as np
from scipy.stats import spearmanr,pearsonr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P.parent;sources=[]
def read(rel):
 p=D/rel;sources.append(p);return list(csv.DictReader(p.open()))
def write(name,rows):
 with (P/name).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
reg=read('paper_b_review_2026-12-03/deployment_registry.csv')
def success(m,c):
 rr=[r for r in reg if r['model']==m and r['condition']==c and r['planner']=='cem' and r['adaptive']=='True' and r['training_seed']=='0']
 assert len(rr)==1,(m,c,len(rr));r=rr[0];assert r['completion_marker_exists']=='True' and float(r['episodes'])==50
 return 100*float(r['successes'])/float(r['episodes'])
p=P/'deployment_verified.json';sources.append(p);deploy=json.loads(p.read_text())['cells']
def repeated(m,c):
 rr=[r for r in deploy if r['model']==m and r['color']==c]
 if not rr:return None
 assert len(rr)==5 and {r['evaluation_seed'] for r in rr}==set(range(100,105))
 return np.array([2*r['successes'] for r in rr])
w=read('color_wasserstein_2026-12-02/distances.csv');joined=[]
for r in w:
 if (r['representation'],r['color_a'],r['color_b'],r['k'])!=('state','default','redBlock','384'):continue
 m=r['model'];rep=repeated(m,'redBlock');base=repeated(m,'default')
 joined.append(dict(model=m,condition='redBlock',w2=float(r['w2_over_full_default_radius']),centered_w2=float(r['centered_w2'])/float(r['train_default_radius_full']),paired_rms=float(r['paired_rms'])/float(r['train_default_radius_full']),default_seed100_pct=success(m,'default'),success_seed100_pct=success(m,'redBlock'),shift_minus_default_pp=success(m,'redBlock')-success(m,'default'),success_5seed_pct='' if rep is None else float(rep.mean()),shift_5seed_pp='' if rep is None else float(rep.mean()-base.mean())))
assert len(joined)==8
write('geometry_deployment_red.csv',joined)
shape=read('default_shape_noise_pca_2026-12-04/metrics.csv');sr=[]
for r in shape:
 if r['dimensions']=='384':sr.append(dict(model=r['model'],condition=r['condition'],w2=float(r['w2_over_train_radius']),success_seed100_pct=success(r['model'],r['condition']),default_seed100_pct=success(r['model'],'default')))
assert len(sr)==6;write('geometry_deployment_shape_noise.csv',sr)
matched=read('subspace_geometry_followup_2026-12-02/matched_model_summary.csv');mr=[]
for r in matched:
 if r['horizon']=='3' and r['color']=='redBlock':mr.append(dict(model=r['model'],actual_in_state=float(r['actual_in_state']),overlap_actual_pred=float(r['overlap_actual_pred']),response_cosine=float(r['response_cosine']),success_seed100_pct=success(r['model'],'redBlock')))
assert len(mr)==9;write('geometry_deployment_action.csv',mr)
cr=[]
def corr(rows,x,y,label):
 a=np.array([r[x] for r in rows],float);b=np.array([r[y] for r in rows],float)
 cr.append(dict(comparison=label,x=x,y=y,n_models=len(rows),models=','.join(r['model'] for r in rows),spearman=float(spearmanr(a,b).statistic),pearson=float(pearsonr(a,b).statistic),interpretation='Descriptive model-level association; no causal or population inference'))
for x in ['w2','centered_w2','paired_rms']:
 corr(joined,x,'success_seed100_pct','red_seed100_all8');corr(joined,x,'shift_minus_default_pp','red_shift_seed100_all8')
 corr([r for r in joined if r['model']!='S0'],x,'success_seed100_pct','red_seed100_without_S0_sensitivity')
 corr([r for r in joined if r['success_5seed_pct']!=''],x,'success_5seed_pct','red_5seed_mean_four_models')
for x in ['actual_in_state','overlap_actual_pred','response_cosine']:corr(mr,x,'success_seed100_pct','red_H3_geometry_nine_models')
for c in ['snp5','L']:corr([r for r in sr if r['condition']==c],'w2','success_seed100_pct',c+'_three_models_only')
write('geometry_deployment_correlations.csv',cr)
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
colors={'S7':'#128779','C7':'#6259a5','D7':'#bc702a','D0':'#555555'}
fig,axs=plt.subplots(2,2,figsize=(13,10))
sets=[(joined,'Red: seed100, all eight models','success_seed100_pct'),([r for r in joined if r['success_5seed_pct']!=''],'Red: five-seed means, four models','success_5seed_pct'),([r for r in sr if r['condition']=='snp5'],'SNP5: seed100, three models','success_seed100_pct'),([r for r in sr if r['condition']=='L'],'Real L: seed100, three models','success_seed100_pct')]
for ax,(rows,title,y) in zip(axs.flat,sets):
 for r in rows:
  x=r['w2'];v=r[y];m=r['model'];ax.scatter(x,v,s=55,color=colors.get(m,'#888888'))
  ax.annotate(m,(x,v),xytext=(5,5),textcoords='offset points')
  if y=='success_5seed_pct':
   vals=repeated(m,'redBlock');ax.vlines(x,vals.min(),vals.max(),color=colors.get(m,'#888888'),alpha=.5)
 ax.set_title(title);ax.set_xlabel('Full-state W2 / TRAIN-default radius');ax.set_ylabel('Closed-loop CEM-ON success (%)');ax.set_ylim(0,105);ax.margins(x=.15);ax.grid(alpha=.2)
fig.suptitle('Geometry versus actual deployment: same model/condition, different task cohorts\nOne joint-training seed; vertical ranges in upper-right are evaluation-seed min/max, not CIs',fontsize=13);fig.tight_layout(rect=[0,0,1,.94])
for ext in ['png','pdf']:fig.savefig(P/'figures'/f'04_geometry_vs_deployment.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(16,5),sharey=True)
for ax,x,title in zip(axs,['actual_in_state','overlap_actual_pred','response_cosine'],['Response energy in top16 state PCs','Actual/predicted effect-span overlap','Per-action H3 response cosine']):
 for r in mr:
  ax.scatter(r[x],r['success_seed100_pct'],color=colors.get(r['model'],'#888888'));ax.annotate(r['model'],(r[x],r['success_seed100_pct']),xytext=(4,4),textcoords='offset points',fontsize=9)
 ax.set_xlabel(title);ax.grid(alpha=.2);ax.margins(x=.15);ax.set_ylim(0,105)
axs[0].set_ylabel('Red CEM-ON success (%, seed100)');fig.suptitle('Nine-model comparison: response geometry and deployed success\nDifferent cohorts; exploratory association, not causal mediation');fig.tight_layout(rect=[0,0,1,.91])
for ext in ['png','pdf']:fig.savefig(P/'figures'/f'05_response_geometry_vs_deployment.{ext}',dpi=180,bbox_inches='tight')
plt.close(fig)
# Upgrade the existing chapter in place, keeping the underlying geometry numbers.
f=P/'03_GEOMETRY_PCA_AND_DISTRIBUTIONS.md';s=f.read_text();start=s.index('| Model | Full');end=s.index('\n\n',start)
t=['| Model | Full W2 | Centered W2 | Paired RMS | Default success, seed100 | Red success, seed100 | Red success, 5-seed mean |','|---|---:|---:|---:|---:|---:|---:|']
for m in ['D0','D7','S0','S7','C0','C5','C6','C7']:
 r=next(r for r in joined if r['model']==m);rep='Unavailable' if r['success_5seed_pct']=='' else f"{r['success_5seed_pct']:.1f}%"
 t.append(f"|{m}|{r['w2']:.3f}|{r['centered_w2']:.3f}|{r['paired_rms']:.3f}|{r['default_seed100_pct']:.0f}%|{r['success_seed100_pct']:.0f}%|{rep}|")
s=s[:start]+'\n'.join(t)+s[end:]
# Add actual success to the existing rank/overlap table, without replacing rounded geometry values.
lines=s.splitlines();inside=False
for i,l in enumerate(lines):
 if l.startswith('| Model | State effective rank') and 'Red deployment' not in l:
  inside=True;lines[i]=l+' Red deployment, seed100 |'
 elif inside and l.startswith('|---'):lines[i]=l+'---:|'
 elif inside and l.startswith('| '):
  m=l.split('|')[1].strip();lines[i]=l+f' {success(m,"redBlock"):.0f}% |'
 elif inside:inside=False
s='\n'.join(lines)+'\n'
start=s.index('|Model|T–L W2,3D|');end=s.index('\n\n',start)
t=['|Model|T–L W2,3D|T–L W2,384D|L success, seed100|T–SNP5 W2,3D|T–SNP5 W2,384D|SNP5 success, seed100|','|---|---:|---:|---:|---:|---:|---:|']
for m in ['D7','S7','C7']:
 def w(c,k):return float(next(r['w2_over_train_radius'] for r in shape if r['model']==m and r['condition']==c and r['dimensions']==str(k)))
 t.append(f'|{m}|{w("L",3):.3f}|{w("L",384):.3f}|{success(m,"L"):.0f}%|{w("snp5",3):.3f}|{w("snp5",384):.3f}|{success(m,"snp5"):.0f}%|')
s=s[:start]+'\n'.join(t)+s[end:]
# Idempotently replace generated closing discussion.
s=s.split('\n## Geometry alongside the outcome we actually want')[0]
text='''
## Geometry alongside the outcome we actually want

The outcome of interest is **closed-loop task success**. Geometry should be evaluated as a possible explanatory measurement, not treated as the outcome. The tables above now pair each geometric measurement with actual CEM predictor-adaptive ON deployment success for the same model and condition. W2 includes all eight models available in the source, rather than selecting only favorable examples. The five-seed column is limited to D0/D7/S7/C7; missing repetitions for S0/C0/C5/C6 are not filled by seed100.

![W2 versus actual deployment](figures/04_geometry_vs_deployment.png)

Geometry uses frozen seed0/epoch5 encoders,128 windows/21 trajectories for red and270 windows/15 trajectories for SNP5/L. Deployment uses50 tasks per evaluation cell and online predictor adaptation. These are **model-level joins, not per-task correlations**: geometry windows are not matched to deployment trajectories. No conclusion that a particular task fails because its W2 is large follows. Different conditions are not pooled into one correlation, and default-versus-default W2=0 is not introduced as an artificial data point.

### Descriptive correlations, including sensitivities

Spearman measures rank association; Pearson measures linear association on these model-specific normalized distances. Negative W2/success correlation means smaller displacement accompanies higher success in this small model set. This is not a significance test, causal effect or validated predictor of a new encoder. Five evaluation seeds reduce one source of outcome variability but do not turn four geometry values into20 independent observations. No model/metric/threshold is selected by these red correlations.

|Comparison|Metric|Models|Spearman|Pearson|
|---|---|---:|---:|---:|
'''
for r in cr:
 if (r['comparison']=='red_seed100_all8' and r['y']=='success_seed100_pct') or (r['comparison']=='red_shift_seed100_all8' and r['x']=='w2') or (r['comparison']=='red_seed100_without_S0_sensitivity' and r['x']=='w2') or (r['comparison']=='red_5seed_mean_four_models' and r['x']=='w2') or r['comparison']=='red_H3_geometry_nine_models':
  text+=f"|{r['comparison']}|{r['x']}|{r['n_models']}|{r['spearman']:.3f}|{r['pearson']:.3f}|\n"
text+='''
Across eight models, full W2 versus red absolute success has Spearman−0.667, but versus red-minus-default success change it is−0.180. Baseline competence therefore matters: a model can preserve a low success rate and still be a poor planner. In the separate nine-model bank, H3 action-response cosine versus red success has Spearman+0.867. This makes action fidelity a candidate explanatory measurement, not an established superior predictor: the model subsets and diagnostic cohorts differ, so these coefficients cannot be compared as a controlled metric contest.

All computed coefficients, including red-minus-default success changes and three-model SNP5/L descriptions, are retained in geometry_deployment_correlations.csv. Three-model coefficients are especially unstable and are not used to rank hypotheses. S0 sensitivity is reported alongside the full set, not substituted to obtain a preferred result.

![Action-response geometry versus success](figures/05_response_geometry_vs_deployment.png)

### What the paired view actually shows

- **C7:** small red W2 and high red success are compatible with an invariance-based account for this model.
- **S7 versus D7:** red W2 is0.957 versus1.110, yet seed100 success is76% versus4% and five-seed means66.8% versus12.0%. W2 alone does not explain that large behavioral separation.
- **S0 versus S7:** centered W2 is almost identical (0.834/0.836), while seed100 red success is22%/76%. Centering is not a universal solution, and low-dimensional/low-rank summaries do not identify useful information.
- **SNP5:** S7 has the largest measured W2(0.245) and lowest success of the three(68%), whereas D7/C7 have0.176/0.138 and76%/74%. This supports checking a possible association, but the D7/C7 ordering is not monotonic and there are only three model points. The new OOD repetitions are still a separate ongoing study.
- **Real L:** normalized full-space W2 values are similar (1.111/1.077/1.128 for D7/S7/C7), with success78%/78%/74%. This combines geometry/dynamics and state-visitation shifts; it is not a clean visual-invariance test.

The useful next question is **which measurements explain success differences beyond baseline competence and training condition?** Candidate variables include task-relevant readout quality, action-response fidelity, goal-cost ranking, proprio contribution and adaptation. Across-model association cannot separate them. The new joint-training seeds can provide additional trained representations; future analysis should preserve pairing by seed/model and use prespecified metrics rather than select the best-looking correlation after red inspection. A task-level explanation additionally needs geometry and outcome measurements on matched deployment states/tasks.

### Data and validation

[Red joined table](geometry_deployment_red.csv), [shape/noise joined table](geometry_deployment_shape_noise.csv), [action-geometry joined table](geometry_deployment_action.csv), [all descriptive correlations](geometry_deployment_correlations.csv), [reproduction script](build_geometry_deployment.py). Sources are recorded with hashes in geometry_deployment_sources.json. Joins require unique model/condition/planner/adaptation keys and verified completion markers. Original geometry/deployment measurements remain unchanged; no new model inference, training or deployment was run for this addition.
'''
f.write_text(s+text)
(P/'geometry_deployment_sources.json').write_text(json.dumps([dict(path=str(p.relative_to(D)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],indent=2)+'\n')
print(json.dumps(cr,indent=2))
