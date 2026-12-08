import csv,os
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
rows=list(csv.DictReader((P/'state_temporal.csv').open()));lookup={(r['model'],r['color']):r for r in rows}
def v(n,c,k):return float(lookup[n,c][k])
def fmt(x):
 x=float(x);return f'{x:.2e}' if abs(x)<.001 or abs(x)>10000 else f'{x:.3f}'
def table(names,cols):
 lines=['|Model|Color|'+'|'.join(label for key,label in cols)+'|','|---|---|'+'|'.join('---:' for _ in cols)+'|']
 for n in names:
  for c in ['default','redBlock']:lines.append('|'+n+'|'+('Red' if c=='redBlock' else 'Default')+'|'+'|'.join(fmt(lookup[n,c][key]) for key,label in cols)+'|')
 return '\n'.join(lines)
names=['C1','C3','C5','C7'];x=np.arange(4)
fig,ax=plt.subplots(2,2,figsize=(11,7))
for a,(key,title,log) in zip(ax.ravel(),[('state_variance','State variance (centered trace)',True),('transition_energy','Observed temporal transition energy',True),('Q','Temporal prediction / copy error',True),('success_pct','CEM adaptation-ON success, seed100 (%)',False)]):
 for color,off,label in [('default',-.18,'Default'),('redBlock',.18,'Red')]:a.bar(x+off,[v(n,color,key) for n in names],width=.34,label=label)
 a.set_xticks(x,names);a.set_title(title);a.grid(axis='y',alpha=.2)
 if log:a.set_yscale('log')
 else:a.set_ylim(0,100)
 if key=='Q':a.axhline(1,color='black',ls='--',lw=1);a.text(.02,.94,'C1: denominator near precision floor',transform=a.transAxes,va='top',fontsize=9)
ax[0,0].legend();fig.suptitle('Residual collapse and recovery: fixed epoch5, matched validation windows')
fig.tight_layout();fig.savefig(P/'collapse_recovery.png',dpi=180);fig.savefig(P/'collapse_recovery.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,4))
for ax,c in zip(axes,['default','redBlock']):
 ns=[f'{g}{i}' for g in 'DC' for i in range(8)]
 sc=ax.scatter([v(n,c,'state_variance') for n in ns],[v(n,c,'state_rank') for n in ns],c=[v(n,c,'success_pct') for n in ns],cmap='viridis',vmin=0,vmax=100)
 for n in ns:ax.annotate(n,(v(n,c,'state_variance'),v(n,c,'state_rank')),xytext=(3,3),textcoords='offset points',fontsize=8)
 ax.set_xscale('log');ax.set_xlabel('State variance');ax.set_ylabel('Covariance entropy rank');ax.set_title(c);ax.grid(alpha=.2)
fig.colorbar(sc,ax=axes,label='Existing success (%)');fig.suptitle('A high entropy rank can describe tiny numerical variation')
fig.savefig(P/'rank_trap.png',dpi=180,bbox_inches='tight');fig.savefig(P/'rank_trap.pdf',bbox_inches='tight');plt.close(fig)
cols=[('state_rank','State rank†'),('state_variance','State variance'),('transition_rms','Transition RMS'),('Q','Temporal Q‡'),('success_pct','Success %')]
readme='''# Meeting brief: residual collapse and recovery

**Main finding:** C1 and D1 have nearly constant visual representations; SIGReg-containing residual models recover substantial state and transition variation. However, avoiding collapse does not by itself explain OOD prediction or success. No new training, inference or deployment was run.

'''+table(names,cols)+'''

† Rank uses centered covariance eigenvalue entropy on270 validation windows/15 trajectories. C1's apparently high rank normalizes variation of only~1e-11; it is not evidence of rich information. ‡ C1's enormous Q divides by near-zero transition energy and is ill-conditioned. Preserve the raw value for audit, but do not read it as a meaningful “million-fold” physical error comparison. Success is existing adaptive-ON CEM,50 tasks, evaluation seed100, one encoder-training seed.

![Matched collapse/recovery diagnostics](collapse_recovery.png)

The [precision audit](precision_and_gate_audit.json) finds C1 rank1.10 with float32 centering versus155.48 with float64 centering on the *same*270 windows; C5 remains17.30 either way. Thus the collapsed-arm rank is numerically unstable. Historical independent256-window gates also recorded near-zero variance for C1/D1; their rejected-gate records are preserved.

## What this supports

1. **C1→C5 supports recovery from a near-constant representation.** Default state variance rises from1.20e-11 to326.93; transition RMS rises from4.86e-6 to7.217. C5's Q is0.053 Default/0.256 Red, below copy=1, while success is64%/58% versus2%/2%. This is not simply a beneficial increase in rank: the raw entropy rank actually falls from155.48 to17.30.
2. **C3 disproves “large variance is necessary.”** Inverse-only regularization yields radius0.672 Default, far below C5's18.081, but Q0.201/0.543 and success56%/56%. Small-amplitude representations can retain usable information. Training and readout scale matter.
3. **C5→C7 needs an explanation beyond collapse prevention.** Their state variances are similar (~327–333), but Red Q improves0.256→0.066, full-feature physical readout RMSE24.40→13.93px, and success58%→84%. The cached same-history H3 response NSE improves0.769→0.444; cosine0.631→0.807. This contrast adds inverse learning, not SIGReg.
4. **D5/D7 are essential adverse controls.** Their default representations recover, but Red Q remains2.926/4.208 and Red success12%/4%. Preventing collapse does not guarantee appearance robustness. Cross-color training is a separate factor.

## Same-history action-response supplement

H3,15 histories×32 candidates; separate from the270-window temporal table.

|Model|Default response NSE|Red response NSE|
|---|---:|---:|
|C1|Not cached|Not cached|
|C3|Not cached|Not cached|
|C5|0.246|0.769|
|C7|0.383|0.444|

C7 improves Red but has worse Default H3 response NSE than C5, despite higher deployment success. H1/H3 full results are retained in the CSV.

## What remains unresolved

C1/C3 have no audited same-history candidate response bank. Their temporal transitions cannot substitute for action-relative responses. We therefore cannot establish how much SIGReg's C1→C5 benefit is specifically action-information recovery rather than broader state/temporal recovery. These fixed endpoint comparisons also do not show *when* collapse occurred or whether optimization instability caused it. No independent encoder-seed causal claim is made.

**Suggested meeting statement:** “Residual-only D1/C1 learn almost constant visual representations in this trained cohort. SIGReg restores substantial state and transition variation, while inverse learning can support useful prediction at a much smaller latent scale. Preventing collapse is therefore part of the explanation, but robust prediction and task success additionally depend on how the recovered dynamics remain usable under visual shifts.”

## Evidence and reproducibility

[Detailed metrics and definitions](DETAILS.md) · [Conditional residual effects](CONDITIONAL_EFFECTS.md) · [Pre-analysis protocol](PROTOCOL.md) · [Source hashes](manifest.json) · [Analysis](analyze.py) · [Figures/report generator](report.py).

All16 state/temporal measurements: [CSV](state_temporal.csv). [Trajectory-level terms](per_episode.csv), [paired conditional contrasts](paired_contrasts.csv), [verified deployment](deployment.csv), [separate candidate-response supplement](action_supplement.csv). Missing candidate values are not zeros.
'''
(P/'README.md').write_text(readme)
(P/'DETAILS.md').write_text('''# Detailed measurements and interpretation

## Matched D controls

'''+table(['D0','D1','D3','D5','D7'],cols)+'''

## Measurement definitions

All primary rows use frozen original joint epoch5 models, full384D visual latents, identical270 replay windows/15 trajectories per condition. TRAIN/default uses864 windows/48 trajectories and is separate. No feature standardization, PCA truncation, Red fitting or checkpoint selection occurs. Visual prediction retains the original proprioception/action inputs; it is not a visual-only-input ablation. Native planning also uses proprioception and online adaptation; success does not isolate encoder geometry.

State variance = mean squared distance to the condition's state mean; radius is its square root. Transition energy = mean squared norm of observed next-minus-current latent; transition RMS is its square root (vector RMS, not per-coordinate RMS). Per-coordinate RMS is also in the CSV. Raw prediction MSE is mean over samples and384 coordinates. Q is the ratio of summed prediction error to summed copy error, not the mean of window ratios. State rank is exp(entropy of normalized covariance eigenvalues), using float64 SVD of the stored features.

## Precision audit and historical gate corroboration

[Audit output](precision_and_gate_audit.json), [reproducible code](precision_audit.py). On identical270 Default windows, float32 versus float64 centering gives D1 rank1.109 versus154.047 and C1 rank1.101 versus155.478. C5 is stable at17.297494 under both. Numerical residuals dominate the collapsed cases; no single rank estimate is scientifically meaningful there. The old independent256-window selection diagnostics recorded per-coordinate variance2.94e-14 for D1 and3.23e-14 for C1, consistent with the new covariance traces divided by384. Their old ranks3.85/4.03 and gate rejection are retained, not overwritten.

## The collapse diagnostic

C1's Default raw state RMS norm is20.062 while its centered radius is3.467e-6; relative variance is~3e-14. D1 shows the same near-constant pattern. Their raw prediction MSEs are tiny (C1~7.29e-8,D1~1.85e-8), yet their actual temporal variation is smaller still. This illustrates why tiny raw prediction loss and high entropy rank can coexist with failed control. These scales are close to float32 relative resolution; we do not identify the residual numerical variation as task information. No universal rank threshold is imposed.

![Rank versus absolute variation](rank_trap.png)

C3 retains much smaller variance than C5 yet supports nontrivial prediction and physical readout. Do not conflate a small radius with strict collapse. Near-constant encoders can retain nonzero means or extremely small numerical differences; the report describes practical state-dependent collapse, not proof that every bit is identical.

## Action supplement: different experiment

Same15 histories×32 action candidates, H1/H3, candidate-centered endpoint responses. NSE=sum||predicted response-actual response||²/sum||actual response||². Cosine is averaged over valid per-action vectors. Input action correspondence is retained. The cache stores visual-MSE-scaled coordinates; supplemental response energy is not on the raw state-table scale. Ratios/cosines are invariant to that common scale.

C5/C7/C6/D7 candidate caches are matched against the earlier audited manifest and current epoch5 checkpoint hashes. C1/C3/D1/D3/D5 candidate banks are unavailable in this audit. Therefore candidate metrics supplement the noncollapsed models; they do not complete the primary C1→C5 causal test. H3 Default is an adverse case: C5 NSE0.246 is better than C7's0.383 despite lower deployment success. Better candidate fidelity is not a sufficient or universal predictor of full closed-loop success.

## Statistics and limits

Paired Q and transition-energy differences use2000 shared trajectory bootstrap resamples over15 validation trajectories. Rank and state variance remain descriptive. These intervals condition on each trained checkpoint; they do not estimate encoder-training-seed uncertainty. Ratios for collapsed arms have near-zero denominators and should not be promoted as strong inferential evidence even when a bootstrap interval excludes zero. No multiple-comparison corrected claim is made.

Full-feature physical block readouts reuse the864-window TRAIN/default fit. Their scale/regularization sensitivity, transfer error and linear accessibility limits remain; they do not equal predictor-native physical accuracy. Old C6/C7 state ranks93.47/27.75 came from a different cohort; this report's TRAIN ranks86.61/25.72 and validation ranks51.52/20.91 must not be spliced into that old table.
''')
lines=['# Conditional effect of adding residual prediction','','All differences are descriptive fixed-model comparisons; D0 remains the principal baseline. Both models in each pair use the same appearance regime and auxiliary-loss settings.','','|Pair|Color|State variance before→after|State rank before→after|Q before→after|Success before→after (%)|','|---|---|---:|---:|---:|---:|']
for g in 'DC':
 for i in (0,2,4,6):
  a,b=g+str(i),g+str(i+1)
  for c in ('default','redBlock'):
   vals=[f'{fmt(v(a,c,k))}→{fmt(v(b,c,k))}' for k in ('state_variance','state_rank','Q','success_pct')]
   lines.append('|'+f'{a}→{b}|{c}|'+'|'.join(vals)+'|')
lines+=['','Without auxiliaries, D0→D1 and C0→C1 collapse. With inverse, residual leaves much smaller but still useful variation. With SIGReg, residual preserves substantial variance and improves temporal Q in the matched C comparisons. C6→C7 reduces rank while improving Red fidelity and success, demonstrating why rank reduction itself is not collapse. D6→D7 Red remains an adverse conditional effect. These patterns support context-dependent residual behavior, not a universal residual benefit.']
(P/'CONDITIONAL_EFFECTS.md').write_text('\n'.join(lines)+'\n')
