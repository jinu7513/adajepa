from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
read=lambda f:list(csv.DictReader((P/f).open()))
S=read('summary.csv');M=read('modality_summary.csv');G=read('full_cost_gap_per_start.csv')
controls=['both_modalities','visual_repair_predicted_proprio','proprio_repair_predicted_visual']
def value(model,h,color,ref,control,method,metric):
 rows=S if control=='both_modalities' else M
 return next(r for r in rows if r['model']==model and r['horizon']==str(h) and r['color']==color and r['reference_group']==ref and r['method']==method and r['metric']==metric and (r['component']=='full' if control=='both_modalities' else r['control']==control))
lines=['# Full native-cost controls: repair one modality, hold the other prediction fixed','', 'This supplement addresses the remaining ambiguity in the attached mechanistic-validation request. The existing native report already covers score parity, A/B/C/D repair, pairwise inversion, all32 references, centroid sensitivity and D physical-regret checks. The new analysis holds one modality’s **original predicted endpoint** fixed while repairing the other. All results use existing original-joint caches; no inference, fresh training or deployment.','', '## Exact control definition','', '`J_i = mean_visual_squared_error + mean_proprio_squared_error`, alpha1, with action channels excluded.','', '- Both modalities: existing full factorial replaces visual and proprio together.','- Visual repair: compute visual A/B/C/D and add the same original predicted proprio cost to every arm.','- Proprio repair: compute proprio A/B/C/D and add the same original predicted visual cost to every arm.','', 'The unchanged modality is fixed **across repair arms**, not constant across candidate actions. All three versions of A must reproduce the original full native score. For comparisons across controls, native regret always uses the full actual visual+proprio endpoint score as the reference. Therefore **D in a partial repair is only a partial oracle** and may have nonzero native regret. Only both-modality D is the full latent oracle.','', '## Request reconciliation','', '|Requested check|Evidence|','|---|---|','|Native score reproduction|All180 cached A scores checked against native_P; original manifest records maximum deviation|','|Anchor/response repair gain|Original summary/paired_contrasts; added partial-modality tables below|','|Pairwise inversion and cost-gap error|Original inversion/term tables; new full_cost_gap_per_start.csv records total pairwise-cost NRMSE|','|Reference sensitivity|All32 candidate references and centroid; H3 reference-average excludes exact-goal0|','|D physical sanity check|Explicit full-oracle physical regrets below; no readout|','|S7/C7 comparison with D7 control|Both horizons and default/red, same15 starts per horizon|','', 'H1 remains primary. H3 is sensitivity: ranking excludes exact-goal candidate0, reference0 is separately displayed, and primary reference averaging excludes0. This does not create an independent candidate bank; a new non-goal-generating bank is still unmeasured. SNP5 and fresh predictors are outside this supplement.','', '## Full native top1 regret','', 'Regret is divided by the full actual candidate cost range; lower is better. The comparison target is identical across all three control rows. Partial D must not be mistaken for the full D.','']
for color in ('default','redBlock'):
 lines += [f'### {color}','','|Model|H|Reference|Repaired modalities|A|B|C|D (partial if one modality)|','|---|---:|---|---|---:|---:|---:|---:|']
 for model in ('D7','S7','C7'):
  for h in (1,3):
   for ref in ('reference0','reference_average','centroid'):
    for control in controls:
     vv=[float(value(model,h,color,ref,control,k,'native_regret1_normalized')['mean']) for k in 'ABCD']
     lines.append(f'|{model}|{h}|{ref}|{control}|'+'|'.join(f'{v:.5f}' for v in vv)+'|')
lines+=['','![H1 red partial-modality controls](modality_controls.png)','','## True latent endpoints versus physical decisions','','The full D row selects using actual encoded visual+proprio goal costs. Physical regret instead uses the explicit combined XY/angle proxy, not a learned readout. This distinguishes imperfect prediction from disagreement between the native metric and that physical proxy; it does not establish that the proxy is the task’s unique correct objective.','','|Model|H|Color|A pair-cost NRMSE|D physical top1 regret|D physical top5 regret|','|---|---:|---|---:|---:|---:|']
for model in ('D7','S7','C7'):
 for h in (1,3):
  for color in ('default','redBlock'):
   rr=[r for r in G if r['model']==model and r['horizon']==str(h) and r['color']==color]
   vv=[np.mean([float(r[k]) for r in rr]) for k in ('pairwise_cost_gap_nrmse','native_D_physical_regret1','native_D_physical_regret5')]
   lines.append(f'|{model}|{h}|{color}|'+'|'.join(f'{v:.5f}' for v in vv)+'|')
lines+=['','## Limits and interpretation','','These repairs are oracle rescoring of a fixed candidate bank, not deployed corrections or proof of an encoder-specific defect. Even the full native endpoint score is not an entire25-control closed-loop CEM experiment. Partial-modality results control the cost contribution of the other modality; they do not remove that modality from predictor inputs. The separately specified three-way input-retraining control is still a different experiment.','', 'Numerical improvements or adverse repairs must be read with reference sensitivity, interactions and start-level uncertainty. Original summary.csv and new modality_summary.csv contain10000-start-bootstrap intervals. References are averaged within each start before resampling; they are not independent repeats. The narrow conclusion remains that decoded block-position anchor dominance cannot be promoted to a universal native-latent bottleneck.','', '[Existing results](RESULTS.md) · [Partial-modality summaries](modality_summary.csv) · [All references](modality_per_reference.csv.gz) · [Full-cost gaps and D sanity checks](full_cost_gap_per_start.csv) · [Validation](modality_validation.json) · [Code](modality_control.py)']
lines+=['', '## Added result: S7 and C7 red H1', '', 'Holding proprio predictions fixed, S7 full native top1 regret is A0.10637, B0.10623, C0.00491, partialD0.00414 at reference0. C7 is A0.13657, B0.13401, C0.00456, partialD0.00000. Thus the weak anchor-repair effect is also present with the original predicted proprio contribution retained; it is not an artifact of removing proprio cost entirely. Reference-average and centroid controls are retained in the tables; this reference0 result is not a reference-independent causal attribution.']
(P/'MODALITY_CONTROLS.md').write_text('\n'.join(lines)+'\n')
fig,axs=plt.subplots(1,3,figsize=(13,4),sharey=True)
for ax,model in zip(axs,('D7','S7','C7')):
 for j,control in enumerate(controls):
  vv=[float(value(model,1,'redBlock','reference0',control,k,'native_regret1_normalized')['mean']) for k in 'ABCD']
  ax.bar(np.arange(4)+(j-1)*.23,vv,.23,label={'both_modalities':'both','visual_repair_predicted_proprio':'visual only','proprio_repair_predicted_visual':'proprio only'}[control])
 ax.set_xticks(range(4),['A','B anchor','C response','D*']);ax.set_title(model+' red H1')
axs[0].set_ylabel('Full native regret / actual cost range');axs[0].legend(fontsize=8);fig.suptitle('Reference0; unmodified modality retains its predicted cost\nD* is a partial oracle for single-modality repairs');fig.tight_layout()
for ext in ('png','pdf'):fig.savefig(P/f'modality_controls.{ext}',dpi=170)
