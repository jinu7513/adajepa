import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'contrasts.csv').open()));agg=list(csv.DictReader((P/'aggregate.csv').open()));lookup={(r['direct'],r['condition']):r for r in rows}
fig,ax=plt.subplots(figsize=(8.2,4.5));pairs=[('D4','D5'),('D6','D7'),('C4','C5'),('C6','C7')]
for c,offset,color,label in [('default',-.13,'#2878b5','Default'),('redBlock',.13,'#c44e52','Held-out Red')]:
 vals=np.array([float(lookup[a,c]['Q_ratio']) for a,b in pairs]);low=np.array([float(lookup[a,c]['Q_ratio_low']) for a,b in pairs]);high=np.array([float(lookup[a,c]['Q_ratio_high']) for a,b in pairs])
 ax.errorbar(vals,np.arange(4)+offset,xerr=np.array([vals-low,high-vals]),fmt='o',capsize=4,color=color,label=label)
ax.axvline(1,color='black',ls='--',lw=1);ax.set_xscale('log');ax.set_xlim(.08,2);ax.set_xticks([.1,.2,.5,1,2],[.1,.2,.5,1,2]);ax.set_yticks(range(4),[f'{a} → {b}  (Inverse '+('OFF)' if a[-1]=='4' else 'ON)') for a,b in pairs]);ax.invert_yaxis();ax.grid(axis='x',alpha=.2);ax.legend(loc='lower right');ax.set_xlabel('Q residual / Q direct   (<1 improves relative to own copy baseline)');ax.set_title('Residual effect with SIGReg fixed ON')
fig.text(.5,.01,'95% paired trajectory bootstrap; 15 trajectories, 2,000 resamples; fixed training seed0',ha='center',fontsize=9);fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(P/'conditional_Q.png',dpi=220);fig.savefig(P/'conditional_Q.pdf');plt.close(fig)
lines=['|Contrast|Condition|Q before→after|Prediction MSE before→after|Copy MSE before→after|Target-normalized error before→after|Existing success % before→after|','|---|---|---:|---:|---:|---:|---:|']
for r in rows:
 cells=[f"{r['direct']}→{r['residual']}",r['condition']]
 for key in ['Q','prediction_MSE','copy_MSE','target_normalized_error']:cells.append(f"{float(r[key+'_direct']):.4f}→{float(r[key+'_residual']):.4f}")
 cells.append(f"{float(r['success_direct']):.0f}→{float(r['success_residual']):.0f}");lines.append('|'+ '|'.join(cells)+'|')
prof='''With SIGReg fixed ON, residual prediction reduces raw visual endpoint MSE, target-variance-normalized error, and prediction/copy ratio in all four Default comparisons. On held-out Red, raw MSE also decreases in all four comparisons, but the D models have larger proportional reductions in their copy denominators, so their Q ratios worsen; target-variance normalization improves for D4→D5 and is inconclusive for D6→D7. The C comparisons improve both normalized temporal metrics on Red, although C4→C5 worsens H3 candidate-action response fidelity there. These fixed-seed joint-model comparisons support conditional predictive compatibility, not a universal residual benefit or proof that SIGReg causally makes residual prediction focus on meaningful actions.'''
(P/'README.md').write_text('''# Does residual improve prediction when SIGReg is present?

**Default: yes across all four comparisons, including raw and target-normalized error. Red: C improves Q, but the adverse D cases require a denominator-aware interpretation.** Raw Red prediction MSE decreases even in D; it is not correct to describe these D results as universally worse endpoint fitting.

All prior Q values were reproduced, maximum absolute difference1.10e-9. Frozen seed0 epoch5 PushT joint models; identical270 windows/15 trajectories; full384D visual endpoints. No new inference, training, simulation, deployment or queue changes. The older published tables are unchanged.

'''+ '\n'.join(lines)+'''

MSEs are per visual coordinate. Target-normalized error = prediction MSE / centered variance of the actual next latent, measured separately for each model/condition. Different models have different learned target scales; raw MSE is not a common physical-accuracy scale. Success is the existing CEM adaptation-ON seed100 outcome over50 tasks, not a result on these270 windows. D0 remains the main baseline outside these targeted contrasts.

![Four conditional residual contrasts](conditional_Q.png)

## Numerator versus denominator

Every comparison has a **smaller copy denominator** after residual, not a larger one. On Default, prediction MSE falls by80.6–92.9%, more than the copy-MSE reduction, so Q improves in every contrast. On Red:

- **D4→D5:** prediction MSE ×0.642; copy MSE ×0.546; Q ×1.175. Nevertheless target-normalized error improves0.654→0.531 (paired difference95% interval[-0.194,-0.069]).
- **D6→D7:** prediction MSE ×0.749; copy MSE ×0.525; Q ×1.429. Target-normalized error is0.633→0.640, with difference interval[-0.069,0.113].
- **C4→C5:** prediction MSE ×0.339; copy MSE ×0.643; Q ×0.527.
- **C6→C7:** prediction MSE ×0.073; copy MSE ×0.554; Q ×0.131.

Both adverse D Red ΔQ intervals exclude zero, conditional on this fixed cohort/models. This does not establish training-seed generalization. Q measures performance relative to **each encoder's own copy baseline**, not an intervention with identical targets and denominator.

## Action and planning are separate checks

C4→C5 improves Red temporal Q, yet its same-history H3 action-response NSE **worsens0.652→0.769** and cosine0.665→0.631. H1 improves slightly. C6→C7 improves Red H1/H3 response fidelity. D6→D7 improves Red response cosine but worsens NSE at both horizons. D4/D5 audited candidate banks are missing; no responses were inferred from temporal transitions. [Full separate action table](action_supplement.csv).

Existing success does not uniformly track Q: D4→D5 Red success is2→12% despite worse Q. C4→C5 Red success rises40→58% despite worse H3 action-response NSE. These are descriptive outcome contexts, not paired task-level causal analyses.

## Professor-facing interpretation

'''+prof+'''

## Deliverables

[Answers to the five interpretation questions](FINDINGS.md) · [Methods, numerical checks and limitations](METHODS.md) · [Provenance](provenance.json) · [Config audit](config_audit.json) · [Tests](test_metrics.py) · [Test result](test_results.txt).

[Aggregate model/condition metrics](aggregate.csv) · [All differences, ratios and cluster intervals](contrasts.csv) · [Per-trajectory sufficient errors](per_trajectory.csv) · [Paired per-trajectory comparison](paired_per_trajectory.csv) · [Reproduction checks](checks.json). Figures are available as [PNG](conditional_Q.png) and [PDF](conditional_Q.pdf).
''')
num='|Contrast|Condition|ΔQ [95% interval]|Q ratio|Prediction-MSE ratio|Copy-MSE ratio|\n|---|---|---:|---:|---:|---:|\n'
for r in rows:num+=f"|{r['direct']}→{r['residual']}|{r['condition']}|{float(r['Q_difference']):.3f} [{float(r['Q_diff_low']):.3f}, {float(r['Q_diff_high']):.3f}]|{float(r['Q_ratio']):.3f}|{float(r['prediction_MSE_ratio']):.3f}|{float(r['copy_MSE_ratio']):.3f}|\n"
(P/'FINDINGS.md').write_text('''# Five interpretation questions

## 1. Does residual consistently improve Default prediction with SIGReg ON?

Yes for all four observed contrasts: Q, raw endpoint MSE and target-variance-normalized error all decrease. Their paired trajectory intervals for error differences exclude zero. This is stronger than a Q-only observation, but remains conditional on these trained encoders and this physical replay distribution. The target coordinate system changes with the model.

## 2. Why do Red C and D comparisons differ?

The measured arithmetic is explicit: prediction MSE falls in all cases, but in D the copy error shrinks more proportionally. Consequently residual gains less relative to the easier persistence baseline. In C the prediction numerator shrinks more strongly than the copy denominator, improving Q and target-normalized error. The experiment does not identify the causal reason for this D/C difference: color exposure and cross-window pairing change together. No claim of coordinate invariance or physical information sufficiency follows solely from these metrics.

'''+num+'''

The exact multiplicative relation is Q_res/Q_dir = (P_res/P_dir)/(C_res/C_dir). The CSV includes an additive log decomposition log(Q ratio)=log(P ratio)−log(C ratio). It avoids an order-dependent assignment of percentages to numerator versus denominator. Target normalization provides an independent scale-aware diagnostic, not a universal physical accuracy metric.

## 3. Does inverse ON versus OFF change the residual effect?

Default Q ratios with inverse OFF/ON are0.208/0.146 in D and0.305/0.138 in C. On Red they are1.175/1.429 in D (larger relative deterioration with inverse ON) and0.527/0.131 in C (larger relative improvement with inverse ON). This is a conditional association. Different direct baselines and encoder geometry prevent attributing these patterns to a proven synergy mechanism. No independent-training-seed interaction test has been established.

## 4. How much is known about action-dependent changes?

Temporal endpoint fitting includes history, action and proprio inputs but cannot alone identify action use. Existing same-history32-candidate banks support a separate test for C4/C5/C6/C7/D6/D7 at H1/H3. C6→C7 improves Default/Red NSE at both horizons; C4→C5 has an adverse Red H3 case despite better temporal Q. D6→D7 improves Default fidelity but has worse Red NSE even while cosine improves. Directional alignment and amplitude/error calibration are not equivalent. D4/D5 banks are missing; no inference was launched.

## 5. Does this support “SIGReg lets residual focus on meaningful changes”?

Only a qualified hypothesis. (a) All eight SIGReg-ON models are noncollapsed by state variance/denominator checks. (b) Temporal delta prediction relative to copy improves on Default and in C on Red, with the D normalization caveats above. (c) Candidate-action correspondence has conditional improvements and explicit counterexamples. (d) Existing closed-loop success is a further, distinct outcome and can disagree. Holding SIGReg ON identifies conditional residual comparisons; it does not itself identify SIGReg's mechanism. These are original joint models, not a frozen common encoder with interchangeable predictors, and no fresh-predictor result is substituted.
''')
# Pin the exact analysis/test/report code without altering old experiment manifests.
import hashlib
prov=json.loads((P/'provenance.json').read_text())
for name in ('analyze.py','metrics.py','report.py','test_metrics.py','METHODS.md'):
 prov['files'][str(P/name)]=hashlib.sha256((P/name).read_bytes()).hexdigest()
(P/'provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
