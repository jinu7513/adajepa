from pathlib import Path
import csv,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
read=lambda n:list(csv.DictReader((P/n).open()))
e=read('medium_epochs.csv');a=read('medium_appearance.csv');mp=read('medium_probes.csv');r=read('pusht_state_action_rank.csv');pa=read('pusht_appearance.csv');pp=read('pusht_probes.csv');cc=read('medium_same_color_control.csv');contrasts=read('pusht_paired_contrasts.csv')
def table(headers,rows):return '\n'.join(['|'+'|'.join(headers)+'|','|'+'|'.join(['---']*len(headers))+'|']+['|'+'|'.join(map(str,row))+'|' for row in rows])
def one(rows,**kw):return next(r for r in rows if all(r[k]==str(v) for k,v in kw.items()))
def num(row,key,nd=3):return f'{float(row[key]):.{nd}f}'
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
fig,axs=plt.subplots(2,3,figsize=(14,8))
for col,family in enumerate(['D','S','C']):
 for bit in ['0','7']:
  rr=[x for x in e if x['model']==family+bit and x['color']=='default'];epochs=[int(x['epoch']) for x in rr]
  axs[0,col].plot(epochs,[float(x['state_rank']) for x in rr],'.-',label=family+bit)
  axs[1,col].plot(epochs,[float(x['prediction_over_copy']) for x in rr],'.-',label=family+bit)
 axs[0,col].set_title(f'{family}0 / {family}7: three objective changes');axs[0,col].legend();axs[1,col].set_yscale('log');axs[1,col].set_xlabel('Completed epoch')
 for ax in axs[:,col]:ax.grid(alpha=.2)
axs[0,0].set_ylabel('State covariance effective rank');axs[1,0].set_ylabel('Same-color prediction / copy MSE')
fig.suptitle('Medium: rank need not decrease as prediction improves\nFixed TRAIN/default cohort; missing early epochs remain missing')
fig.tight_layout(rect=[0,0,1,.94])
for ext in ['png','pdf']:fig.savefig(P/f'epoch_rank_loss.{ext}',dpi=160)
plt.close(fig)
fig,axs=plt.subplots(1,3,figsize=(15,4.5));models=['D6','D7','S7','C6','C7'];rr=[one(r,model=m,color='redBlock') for m in models]
for ax,key,title in zip(axs,['train_state_rank','actual_pooled_action_rank','actual_mean_local_action_rank'],['TRAIN/default state rank (256 states)','Red pooled within-history action rank','Red mean local action rank (32 candidates)']):
 ax.bar(models,[float(x[key]) for x in rr]);ax.set_title(title);ax.grid(axis='y',alpha=.2)
fig.suptitle('Different covariance questions; these are not a common sample-size benchmark')
fig.tight_layout(rect=[0,0,1,.9])
for ext in ['png','pdf']:fig.savefig(P/f'state_action_rank.{ext}',dpi=160)
plt.close(fig)
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for m in ['C0','C7','S7']:
 rr=[x for x in a if x['model']==m];axs[0].plot([int(x['epoch']) for x in rr],[100*float(x['appearance_fraction']) for x in rr],'.-',label=m)
 rr=[x for x in mp if x['model']==m and x['color']=='default' and x['subspace']=='full' and x['kind']=='current'];axs[1].plot([int(x['epoch']) for x in rr],[float(x['xy_rmse']) for x in rr],'.-',label=m)
axs[0].set_ylabel('Within-window TRAIN-color variance (%)');axs[1].set_ylabel('Out-of-fold XY readout RMSE (maze units)')
for ax in axs:ax.set_xlabel('Epoch');ax.legend();ax.grid(alpha=.2)
fig.suptitle('Appearance sensitivity and accessible position are different properties\nS7 has accurate within-default readout despite large color variation')
fig.tight_layout(rect=[0,0,1,.89])
for ext in ['png','pdf']:fig.savefig(P/f'appearance_and_readout.{ext}',dpi=160)
plt.close(fig)

rows=[]
for m in ['D0','D7','S0','S7','C0','C7']:
 rr=[x for x in e if x['model']==m and x['color']=='default'];first,last=rr[0],rr[-1]
 rows.append([m,first['epoch'],num(first,'state_rank'),num(last,'state_rank'),num(first,'prediction_over_copy',4),num(last,'prediction_over_copy',4)])
text='''# 01. Epoch trajectories: first test the premise

The new evidence contradicts a universal story that residual prediction progressively reduces state rank as loss falls. Medium C7 starts below C0 at epoch1, crosses above it at epoch3, and continues increasing its effective rank while same-color prediction error decreases. Medium D7 also increases over its available epochs; S7 increases from epoch3 onward.

These are six scratch-trained seed0 models, not the pretrained-initialized PushT models. Crucially, 0→7 changes residual prediction, inverse loss and SIGReg together. The trajectories establish what happened under those complete recipes, not which component caused it.

'''+table(['Model','First available epoch','First state rank','Epoch20 state rank','First prediction/copy','Epoch20 prediction/copy'],rows)+'''

![Epoch rank and prediction](epoch_rank_loss.png)

For C0/C7, both have all20 epochs. C0/C7 state ranks are14.79/7.99 at epoch1,14.35/12.01 at epoch2,13.93/14.26 at epoch3, and12.88/23.08 at epoch20. Thus the ordering reverses. There is no epoch0 cache and no sub-epoch measurement: a difference already present after epoch1 does not prove that it precedes learning or prediction-loss reduction.

D0 begins at epoch4; D7/S7 at epoch3; S0/C0/C7 at epoch1. Earlier missing snapshots are not interpolated.113 completed cache pairs contain the same256 TRAIN physical windows in all models, colors and epochs. The plots use default; CSVs preserve default/blue/green. Snapshot counts are observations along training, not independent training repetitions.

Prediction/copy uses the same fixed same-color diagnostic task at every epoch. C training itself uses cross-color targets; do not equate this curve with its optimization loss. Encoder targets evolve during training, so declining raw latent MSE is not a common physical accuracy scale. Even a ratio to copy-current cannot identify a causal event or a universal loss threshold for rank change.

Covariance-entropy rank is exp(−sum p log p), with p given by normalized covariance eigenvalues. It measures energy concentration rather than literal deletion of coordinates. The historical epoch metric uses centered sample covariance; new decompositions use population covariance. Scalar covariance normalization does not change effective rank.256 observations limit centered state rank to255.

The measured temporal-transition rank is also exported, but it mixes changing states, histories and actions. It is not the fixed-history action covariance requested in this study. That comparison uses the PushT candidate banks in Chapter02.

PushT D6/D7 and C6/C7 have epoch3/5 checkpoints, but this turn does not infer unmeasured early trajectories from them or run new checkpoint inference. Their matched final-epoch cached results are analyzed separately. The available evidence does not locate the onset of residual-only rank differences in PushT. Frozen-encoder fresh-predictor runs cannot explain encoder rank changes because the encoder is fixed.
'''
(P/'01_EPOCH_TRAJECTORIES.md').write_text(text)

rows=[]
for model in ['D6','D7','S0','S7','C0','C4','C5','C6','C7']:
 x=one(r,model=model,color='redBlock');rows.append([model,num(x,'train_state_rank'),num(x,'actual_state_endpoint_rank'),num(x,'actual_pooled_action_rank'),num(x,'actual_mean_local_action_rank'),num(x,'predicted_pooled_action_rank'),num(x,'response_cosine'),num(x,'response_nse'),num(x,'success_seed100_pct',0)+'%'])
(P/'02_STATE_AND_ACTION_COVARIANCE.md').write_text('''# 02. State covariance is not action covariance

For history s and candidate i, let y_si be the actual H3 visual endpoint. Center **within each history**: b_si=y_si−mean_i y_si. Then define Sigma_a=mean_s mean_i b_si b_si^T. Predicted endpoints are centered independently with the identical candidate identities. This is equivalent to centering any reference-action-relative response within the candidate set; the reference cancels.

There are two different action-rank summaries: (1) effective rank of the pooled within-history covariance, and (2) mean of each history's local effective rank. They need not agree. Two histories with one response axis each can have pooled rank2 if their axes differ. Local rank is at most31 with32 candidates. Across15 histories the pooled covariance can have rank up to384. Treating mean local rank as a universal latent dimensionality would be incorrect.

For the same480 endpoint samples, the population covariance satisfies exactly:

`Sigma_endpoint = Sigma_action_within_history + Sigma_between_history_means`.

Both terms are computed, and all36 actual/predicted model-color identities pass numerically. Between-history variation can concentrate energy and lower covariance-entropy rank, so adding it need not raise effective rank. This concerns effective rank, not ordinary matrix rank.

The historical TRAIN/default state rank uses a separate256-state cohort. It is retained for continuity, while endpoint state rank gives a matched-candidate-cohort comparison. Neither should be compared to local32-candidate rank without the sample and conditioning distinction.

'''+table(['Model','TRAIN state rank','Red endpoint state rank','Red pooled actual action rank','Red mean local actual rank','Red pooled predicted action rank','Response cosine','Response NSE','Red success seed100'],rows)+'''

![Three rank definitions](state_action_rank.png)

C6→C7 reduces both historical state rank (93.47→27.75) and pooled red action rank (56.77→21.61), while action fidelity improves (cosine0.512→0.807; NSE0.925→0.456). This is a measured relationship in this pair, not a mathematical guarantee from lower state rank. Actual response energy remains substantial rather than vanishing.

D6→D7 is an adverse contrast: state and pooled action ranks also decline, but red response NSE worsens3.603→4.438 and seed100 deployment falls10%→4%, despite cosine increasing0.164→0.295. Rank reduction and directional improvement are insufficient for calibrated action modeling or planning. The earlier amplitude analysis identifies inflated D7 response scale.

C6→C7 is the residual toggle with inverse/SIGReg weights retained; D6→D7 supplies the corresponding default-only contrast. Both are single joint-training seed0 at epoch5, conditional on common pretraining. Historical C7 Hydra metadata contains a10-epoch budget, while the compared checkpoint and fixed execution protocol are epoch5; this is preserved rather than silently rewritten. No independent training-seed causal estimate is available.

The success column is existing native visual+proprio CEM ON, seed100,50 tasks. It is not a new deployment, not a mean across five evaluation seeds, and not a result on these15 diagnostic starts. D0 remains the principal performance baseline but lacks an audited candidate bank here. Full default/red rows are in pusht_state_action_rank.csv; all nine audited models remain visible, including collapsed/weak cases.
''')

rows=[]
for model in ['C6','C7']:
 x=one(pa,model=model);rows.append([model,num(x,'pooled_rank'),num(x,'between_window_rank'),f"{100*float(x['appearance_fraction']):.5f}%",num(x,'appearance_variance',5)])
probe_rows=[]
for m in ['D6','D7','C6','C7']:
 for color in ['default','redBlock','snp1','snp5','L']:
  full=one(pp,model=m,color=color,subspace='full');top=one(pp,model=m,color=color,subspace='top16');tail=one(pp,model=m,color=color,subspace='tail_after16')
  probe_rows.append([m,color,num(full,'xy_rmse'),num(top,'xy_rmse'),num(tail,'xy_rmse'),num(full,'angle_rmse_rad')])
control_rows=[]
for m in ['D0','D7','S0','S7','C0','C7']:
 for color in ['default','blue','green']:
  transfer=one(mp,model=m,epoch=20,color=color,subspace='full',kind='current');same=one(cc,model=m,test_color=color)
  control_rows.append([m,color,num(transfer,'xy_rmse'),num(same,'xy_rmse'),num(same,'velocity_rmse')])
(P/'03_APPEARANCE_AND_PHYSICAL_INFORMATION.md').write_text('''# 03. What variation was reduced, and was physical information lost?

## Paired appearance decomposition

For the same physical window i rendered in default/blue/green, let z_ic be its state feature. Decompose it into its mean across colors and its residual from that mean. The pooled population covariance equals covariance of the color-averaged physical windows plus the mean within-window color covariance. This includes state-dependent color interactions; subtracting only a global color centroid would miss them.

The between-window term is **not automatically task-relevant information**: it can contain any varying visual property of the window. Conversely, small appearance variance does not prove that unseen red is aligned. This decomposition uses only three TRAIN colors and fixed paired states.

'''+table(['PushT model','Pooled state rank','Color-averaged state rank','Within-window appearance variance fraction','Appearance covariance trace'],rows)+'''

The large C6→C7 rank reduction remains after averaging out TRAIN-color variation:93.51→27.76. C6 already allocates only about0.242% of pooled variance to those color changes, versus about0.00293% for C7. Therefore the reduction cannot be explained solely as removing the measured within-window TRAIN-color component. Most of the rank difference is present in variation across color-averaged physical windows.

This does not identify particular removed semantic axes. Different encoders have different coordinates, effective rank is an entropy statistic, and a weak coordinate may remain decodable. At C7's tiny appearance energy, the appearance component's effective rank is especially unsafe to interpret as semantic complexity. D6 lacks the paired blue/green cache, so that appearance contrast is explicitly unavailable.

## Matched physical probes: PushT

Fit linear ridge on864 TRAIN/default windows from48 trajectories, with fixed alpha1 and a common full-feature RMS scale. PCA for top16 and its complement is fit only on TRAIN. Evaluate270 windows from15 disjoint validation trajectories per condition. Across D6/D7/C6/C7, episode/transition identities and physical labels match exactly. L has its own physical labels and is not treated as the same dynamics as T.

XY error below is sqrt(mean squared Euclidean block-position error), in pixels. Orientation is obtained from sin/cos readout, with wrapped angular RMSE in radians. These are state readouts from observed visual features, not predictor endpoint readouts or planning interventions. Full and restricted probes are independently fit in their allowed feature spaces. No red hyperparameter is selected.

'''+table(['Model','Condition','Full XY RMSE','Top16 XY RMSE','Tail-after16 XY RMSE','Full angle RMSE'],probe_rows)+'''

C7 retains better linear access to block position/orientation than C6 despite its lower state and action rank. Red full XY RMSE improves20.143→13.934px. The paired15-trajectory bootstrap difference (C7−C6) is−6.209px,95% interval[−8.184,−4.128]. Default, SNP1 and SNP5 also improve; the L difference's interval includes zero. These are conditional diagnostic intervals, not independent encoder-training uncertainty or multiplicity-adjusted claims.

D6→D7 red XY error instead changes33.316→36.155px, difference+2.839 with interval[−4.201,9.804], unresolved. Full angular error improves. Physical information has multiple components, so a single position number is not a complete information inventory.

Low rank does not imply top16 suffices: C7 red top16 XY error48.660px is much worse than full13.934px. Remaining directions jointly matter for this decoder. The tail-only decoder also performs poorly; the benefit is not that all useful information resides in either isolated subset. These within-model PCA subspaces do not identify axes removed by switching between encoders.

## Medium epoch probes and an explicit readout-transfer control

Use the same256 TRAIN diagnostic windows, with five episode-disjoint folds (all256 source episodes are distinct). At pre-specified available epochs1/3/5/10/15/20, fit a default-only full/top16 ridge within each fold. PCA and centering/scaling are fit only on that fold's training rows. Physical labels are at window offset10 for current state and15 for next state, matching the cached visual feature timestamps. This is cross-validation within TRAIN, not an untouched benchmark validation cohort.

C7 default current-position RMSE improves0.0749→0.0571 maze units from epoch1→20 while state rank increases7.99→23.08. C0 position RMSE worsens0.3014→0.4010 while its rank decreases14.79→12.88. Lower rank is not universally associated with better physical decoding.

![Appearance versus readout](appearance_and_readout.png)

S7 shows large default-to-blue/green transfer errors even though both colors appeared in training. To avoid mislabeling transfer failure as information loss, an explicitly **post-hoc** control fits the same-budget decoder separately within each TRAIN color, at epoch20 for all six models, on identical folds and with unchanged regularization. No red calibration is involved. The original transfer errors are retained:

'''+table(['Model','Test color','Default-fit XY RMSE','Same-color-fit XY RMSE','Same-color velocity RMSE'],control_rows)+'''

S7 blue/green position errors fall from3.159/2.599 to0.0594/0.0579 under within-color readout. Thus position remains linearly accessible on those TRAIN-color cohorts; the default decoder's coordinate transfer fails. C7 transfers the default decoder across TRAIN colors much more consistently. Neither observation establishes unseen-red performance or closed-loop navigation.

Velocity readouts deserve a negative conclusion: the matching fold-wise mean-target baseline has current-velocity RMSE2.471, while the reported epoch20 same-color probes are generally worse. Accurate position readout must not be described as preservation of full x/y/vx/vy state. A single-frame visual feature need not encode instantaneous velocity; the predictor also receives history/proprio. The mean-position baseline is2.666 maze units, making the position improvements substantial on this cohort.

The CSV additionally separates actual-next and predicted-next decoding, with the same current-state-trained readout. This distinguishes representational readout error from extra predictor-output mismatch, but neither alone identifies a physical mechanism. No physical readout intervention was deployed.

## Supported conclusion and remaining cause question

The evidence supports **redistribution of variance across physically varying states with retained, condition-dependent physical readout and action fidelity**, rather than a universal preference for small rank or a claim that only appearance directions disappear. It does not identify which objective term creates that redistribution or which directions are causally necessary for planning.

A cleaner causal test needs residual-only epoch trajectories under matched inverse/SIGReg objectives, repeated encoder-training seeds, and controlled subspace/score interventions evaluated on held-out decisions. The currently authorized PushT seed repetitions cover D0/D7/S7/C7 and do not automatically add matched D6/C6 training repetitions. No such extra training or intervention is launched here.
''')
(P/'README.md').write_text('''# Effective-rank origins: trajectories, action covariance and physical readouts

Completed December6 using existing cached features only. No training, model inference, simulator branch or queue modification.

**Main findings:** Medium C7 rank increases as prediction improves, reversing its early ordering relative to C0. In PushT C6→C7, rank decreases in both state and action responses, but the reduction persists after averaging out TRAIN-color variation. Physical position readout and action fidelity improve for C7, while D6→D7 supplies an adverse red counterexample. Lower effective rank is not a universal causal explanation.

- [01 — Epoch trajectories and missing early checkpoints](01_EPOCH_TRAJECTORIES.md)
- [02 — State versus local/pooled action covariance](02_STATE_AND_ACTION_COVARIANCE.md)
- [03 — Appearance decomposition, physical information and readout transfer](03_APPEARANCE_AND_PHYSICAL_INFORMATION.md)
- [Pre-analysis protocol](PROTOCOL.md) and [explicit post-hoc control](POSTHOC_CONTROL.md)

![Epoch trajectories](epoch_rank_loss.png)

## Reproducibility

[Analysis](analyze.py), [post-hoc control](color_readout_control.py), [plots/reports](report.py), [four synthetic checks](test_metrics.py), [primary provenance](manifest.json), [post-hoc provenance](posthoc_manifest.json), [epoch availability](epoch_inventory.json), [residual-contrast configuration audit](contrast_configs.json).

Run analyze.py, then color_readout_control.py, then report.py with the existing private caches and dataset labels. Analysis uses two CPU threads. Published CSVs include all conditions and metrics; per-episode squared errors are gzip-compressed. Private weights/features are not uploaded.

- [Medium epoch metrics](medium_epochs.csv), [appearance components](medium_appearance.csv), [probe summaries](medium_probes.csv), [per-episode probe errors](medium_probe_per_episode.csv.gz)
- [Within-color control](medium_same_color_control.csv), [mean-target baselines](medium_mean_baseline.csv)
- [PushT state/action ranks](pusht_state_action_rank.csv), [appearance components](pusht_appearance.csv), [physical probes](pusht_probes.csv), [per-episode errors](pusht_probe_per_episode.csv.gz), [paired contrasts](pusht_paired_contrasts.csv)

Validation:113 matched Medium snapshots,36 actual/predicted action-covariance decompositions, four matched PushT probe models, all candidate hashes verified against the previous audited manifest, four synthetic tests passed. No independent training-seed confidence claim; Medium0/7 objective confounding is explicit. D0 remains the main performance baseline, with its Medium analysis retained and its missing PushT candidate bank stated.
''')
print('Three chapters, overview and three figures written')
