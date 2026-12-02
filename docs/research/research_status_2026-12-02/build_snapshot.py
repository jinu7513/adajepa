"""Audited current-result consolidation. No training or deployment launches."""
from pathlib import Path
import json,hashlib,csv,datetime,collections
from zoneinfo import ZoneInfo
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;O=Path('/home/jinwoo/adajepa-two-track/two_track_outputs/seed0_a5500/factorial16');Q=R.parents[1]/'long_training_20261202';F=R/'figures';F.mkdir(exist_ok=True);HASHES={}
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024**2),b''):h.update(b)
 return h.hexdigest()
def read(p):
 p=Path(p);raw=p.read_bytes();HASHES[str(p)]=hashlib.sha256(raw).hexdigest();return json.loads(raw)
def save(p,a):Path(p).write_text(json.dumps(a,indent=2))
def plot(fig,name):fig.savefig(F/(name+'.png'),dpi=170);fig.savefig(F/(name+'.pdf'));plt.close(fig)
def main():
 cut=datetime.datetime.now(ZoneInfo('America/New_York')).isoformat();matrix=read(O/'planner_adaptive_multiseed_20261201/results.json');same=read(O/'same_window_controls/results.json');ood=read(O/'same_window_ood_20261202/results.json');rows=[];vectors={}
 for c in matrix['cells']:
  row=dict(model=c['id'],training_seed=c['training_seed'],condition=c['condition'],planner=c['planner'],adaptive=c['adaptive'],successes=c['successes'],episodes=c['episodes'],source=c['source'],origin=c['origin']);rows.append(row)
  if c['successes'] is not None:vectors[c['id'],c['training_seed'],c['condition'],c['planner'],c['adaptive']]=c['outcomes']
 for c in same['cells']:
  if c['id'] not in ['S0','S7']:continue
  rows.append(dict(model=c['id'],training_seed=0,condition=c['color'],planner=c['planner'],adaptive=True,successes=c['successes'],episodes=50,source=c['source'],origin='same_window'))
  if c['successes'] is not None:vectors[c['id'],0,c['color'],c['planner'],True]=c['outcomes']
 for c in ood['cells']:
  if c['model']!='S7':continue
  rows.append(dict(model='S7',training_seed=0,condition=c['condition'],planner='cem',adaptive=True,successes=c['successes'],episodes=50,source=c['path'],origin='same_window_ood'));vectors['S7',0,c['condition'],'cem',True]=c['outcomes']
 # OFF markers only, never partial per-iteration logs.
 from scripts.report_factorial16 import outcomes
 from scripts.eval_baseline_shape_noise import identity
 srow=next(r for r in read(O/'same_window_controls/manifest.json') if r['id']=='S7')
 for color in ['default','redBlock']:
  p=O/'transition_geometry_followup/20261201_v1/s7_off'/color;expected=dict(identity(srow,'clean'),protocol='s7-off-followup-v1',adaptive=False,adapt_steps=0,adapt_lr=0.,color=color,gate_exception='Fixed epoch5, preserve original gate');v=outcomes(p,expected=expected)
  rows.append(dict(model='S7',training_seed=0,condition=color,planner='cem',adaptive=False,successes=None if v is None else sum(v.values()),episodes=50,source=str(p),origin='s7_off'))
  if v is not None:vectors['S7',0,color,'cem',False]={str(k):val for k,val in v.items()}
 df=pd.DataFrame(rows);assert not df.duplicated(['model','training_seed','condition','planner','adaptive']).any();df['success_percent']=df.successes*2;df.to_csv(R/'deployment_cells.csv',index=False)
 # Every counted cell must have50 paired outcomes and a completion marker.
 markers={};tasks=[]
 for key,v in vectors.items():
  assert len(v)==50 and {int(x) for x in v}==set(range(50));r=df[(df.model==key[0])&(df.training_seed==key[1])&(df.condition==key[2])&(df.planner==key[3])&(df.adaptive==key[4])].iloc[0];assert sum(v.values())==r.successes;p=Path(r.source)/'complete.json';assert p.exists();markers[str(p)]=read(p)
  for i in range(50):tasks.append(dict(model=key[0],training_seed=key[1],condition=key[2],planner=key[3],adaptive=key[4],task=i,success=int(v[str(i)])))
 pd.DataFrame(tasks).to_csv(R/'deployment_task_outcomes.csv',index=False);save(R/'completion_identities.json',markers)
 # Matched-task uncertainty, additive probability-scale interaction, no multiplicity correction.
 rng=np.random.default_rng(20261232);boot=rng.integers(50,size=(10000,50));ints=[];contrasts=[]
 def arr(m,c,p='cem',a=True):return np.array([vectors[m,0,c,p,a][str(i)] for i in range(50)],float)
 def summary(delta):
  lo,hi=np.percentile(delta[boot].mean(1)*100,[2.5,97.5]);return dict(change_pp=float(delta.mean()*100),low_pp=float(lo),high_pp=float(hi))
 for family in ['C','D']:
  for sig in [0,4]:
   names=[family+str(i+sig) for i in range(4)]
   for planner,conds in [('cem',['default','redBlock','snp1','snp5','L']),('gd',['default','redBlock'])]:
    for c in conds:
     x=[arr(n,c,planner) for n in names];di=(x[3]-x[2])-(x[1]-x[0]);ints.append(dict(family=family,sigreg=bool(sig),condition=c,planner=planner,residual_gain_without_inverse_pp=float((x[1]-x[0]).mean()*100),residual_gain_with_inverse_pp=float((x[3]-x[2]).mean()*100),**summary(di)))
 for m in df.model.unique():
  for c in ['default','redBlock','snp1','snp5','L']:
   for p in ['cem','gd']:
    if (m,0,c,p,False) in vectors and (m,0,c,p,True) in vectors:contrasts.append(dict(comparison='adaptive ON−OFF',model=m,condition=c,planner=p,**summary(arr(m,c,p,True)-arr(m,c,p,False))))
 for a,b in [('D7','S7'),('S7','C7'),('D0','S0'),('S0','C0')]:
  for c in ['default','redBlock','snp1','snp5','L']:
   if (a,0,c,'cem',True) in vectors and (b,0,c,'cem',True) in vectors:contrasts.append(dict(comparison=b+'−'+a,model=b,condition=c,planner='cem',**summary(arr(b,c)-arr(a,c))))
 pd.DataFrame(ints).to_csv(R/'residual_inverse_interactions.csv',index=False);pd.DataFrame(contrasts).to_csv(R/'paired_deployment_contrasts.csv',index=False)
 # Frozen-study final vs interim explicitly marked, with checkpoint identity verification.
 frows=[];fcomplete={};froot=O/'frozen_predictor_2x2_20261202';cache=read(froot/'cache_manifest.json')
 for run in sorted((froot/'fits').glob('*')):
  if not (run/'metrics.json').exists():continue
  prot=read(run/'protocol.json');complete=read(run/'complete.json') if (run/'complete.json').exists() else None
  if complete:
   assert complete['state']=='complete' and complete['steps']==10000 and complete['frozen_cache_unchanged'];assert sha(run/'checkpoint_latest.pt')==complete['checkpoint_sha256'];assert prot['cache_manifest_sha256']==sha(froot/'cache_manifest.json');fcomplete[run.name]=complete
  for x in read(run/'metrics.json'):frows.append(dict(fit=run.name,encoder=prot['encoder'],predictor=prot['mode'],predictor_seed=prot['seed'],fit_complete=complete is not None,**x))
 ff=pd.DataFrame(frows);ff.to_csv(R/'frozen_predictor_learning_curves.csv',index=False);final=ff[(ff.step==10000)&ff.fit_complete];final.to_csv(R/'frozen_predictor_completed.csv',index=False)
 # Equal seed means identical fresh initialization and training batch/color schedule.
 for seed in final.predictor_seed.unique():
  names=final[final.predictor_seed==seed].fit.unique();assert len({fcomplete[n]['initial_predictor_hash'] for n in names})==1;assert len({fcomplete[n]['batch_schedule_digest'] for n in names})==1
 save(R/'frozen_fit_completion.json',fcomplete);(R/'readout_references.csv').write_bytes((Q/'readout_references.csv').read_bytes());HASHES[str(Q/'readout_references.csv')]=sha(Q/'readout_references.csv')
 for name in ['REPORT.md','dashboard.json','gpu0_status.json','gpu1_status.json','gpu2_status.json']:
  raw=(Q/name).read_bytes();(R/('queue_'+name)).write_bytes(raw);HASHES[str(Q/name)]=hashlib.sha256(raw).hexdigest()
 save(R/'s7_off_live_status.json',read(O/'transition_geometry_followup/20261201_v1/s7_off/status.json'))
 # Full16 overview plus same-window controls; missing remains visibly missing.
 order=[f'{f}{i}' for f in ['D','C'] for i in range(8)]+['S0','S7'];cols=['default','redBlock','snp1','snp5','L'];view=df.query('training_seed==0 & adaptive & planner=="cem"').pivot(index='model',columns='condition',values='success_percent').reindex(index=order,columns=cols);view.to_csv(R/'cem_on_overview.csv');fig,ax=plt.subplots(figsize=(8,10),layout='constrained');im=ax.imshow(view.to_numpy(),vmin=0,vmax=100,cmap='viridis');ax.set_xticks(range(5),cols);ax.set_yticks(range(18),order)
 for i in range(18):
  for j in range(5):v=view.iloc[i,j];ax.text(j,i,'pending' if pd.isna(v) else f'{v:.0f}%',ha='center',va='center',color='white' if pd.isna(v) or v<55 else 'black',fontsize=9)
 fig.colorbar(im,ax=ax,label='Success % (50 matched tasks per cell)');ax.set_title('CEM + predictor adaptation ON · epoch5 · training seed0\nL changes physical geometry; SNP1/5 are corruption settings');plot(fig,'deployment_overview')
 fig,axs=plt.subplots(1,2,figsize=(11,4.5),layout='constrained')
 for ax,c in zip(axs,['default','redBlock']):
  for fit,x in ff[(ff.color==c)&(ff.predictor_seed==0)&(ff.step>0)].groupby('fit'):
   x=x.sort_values('step');ax.plot(x.step,x.block_xy_rmse_px,'o-',label=fit.replace('_seed0',''),ms=4)
  ax.set_xscale('log');ax.set_xlabel('Predictor optimizer updates');ax.set_ylabel('Predicted latent → block XY RMSE (px)');ax.set_title(c);ax.grid(alpha=.2);ax.legend(fontsize=8)
 fig.suptitle('Frozen encoder × fresh predictor; initialization seed0\nSame8192 train/1024 val windows; per-encoder default-trained readout');plot(fig,'frozen_predictor_learning')
 inter=pd.DataFrame(ints).query('planner=="cem" & condition=="redBlock"');fig,ax=plt.subplots(figsize=(8,4),layout='constrained');v=inter.change_pp.to_numpy();ax.errorbar(v,range(4),xerr=np.array([v-inter.low_pp.to_numpy(),inter.high_pp.to_numpy()-v]),fmt='o');ax.set_yticks(range(4),[f'{x.family}: SIGReg {x.sigreg}' for x in inter.itertuples()]);ax.axvline(0,color='gray');ax.set_xlabel('Residual × inverse interaction (percentage points)');ax.set_title('Red CEM ON: additive success-scale interaction\nPaired50-task bootstrap; one encoder training seed');ax.grid(alpha=.2);plot(fig,'residual_inverse_interaction')
 save(R/'snapshot_manifest.json',dict(captured_at=cut,sources=HASHES,matrix_complete=matrix['completed'],matrix_registered=matrix['total'],seed0_matrix_complete=int(df.query('training_seed==0 & model.str[0] in ["C","D"]',engine='python').successes.notna().sum()),seed0_matrix_registered=320,deferred_seed1_cells=80,completed_deployment_cells_including_S=len(vectors),frozen_completed_fits=len(fcomplete),frozen_registered_fits=12,script_sha256=sha(__file__),validation='Counted deployment cells have50 paired outcomes and completion identities; native resolver refreshed before capture. Frozen completed checkpoints rehashed; equal initializations and schedules verified within predictor seed.'))
 print('Snapshot',cut,'unique completed',len(vectors),'frozen complete',len(fcomplete));print(pd.DataFrame(ints).query('planner=="cem" & condition=="redBlock"').to_string(index=False));print(final.query('color=="redBlock"')[['fit','visual_over_copy','shuffled_visual_over_copy','block_xy_rmse_px']].to_string(index=False))
if __name__=='__main__':main()
