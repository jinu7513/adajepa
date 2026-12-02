"""Re-use separately labelled historical protocols, without silently pooling samples."""
import json
from pathlib import Path
import numpy as np
from p1 import ROOT,OUT,save,csvwrite,sha256

def cka(x,y):
 x=x.astype(float)-x.mean(0);y=y.astype(float)-y.mean(0);return float(np.square(x.T@y).sum()/np.sqrt(np.square(x.T@x).sum()*np.square(y.T@y).sum()))
def main():
 rows=[];provenance={};f={};spectra={};contacts=[]
 for m in ['C4','C5','C6','C7','D6','D7']:
  folder=OUT/f'robustness_suite_20261201/analysis/{m}';p=folder/'results.json';a=json.loads(p.read_text());d=a['analysis'];provenance[m]=dict(path=str(p),sha256=sha256(p),features_sha256=sha256(folder/'features.npz'),checkpoint_sha256=a['checkpoint_sha256']);f[m]=dict(np.load(folder/'features.npz'))
  for color in ['default','redBlock','snp5','L']:
   v=d['colors'][color];ranks=v['ranks'];curve=next(x for x in v['curves'] if x['k']==16);full=next(x for x in v['curves'] if x['k']==384);pred=v['latent_prediction_mse'];observed=f[m][color+'_observed_delta'];copy=float(np.mean(observed**2));tv=float(np.var(f[m][color+'_next_z'],axis=0).mean())
   row=dict(model=m,color=color,n=v['n'],trajectories=v['episodes'],R16=curve['R_observed'],prediction_over_copy=pred/copy,prediction_over_target_variance=pred/tv,probe_protocol='fixed alpha1/common RMS, train864 default-only,48train/15val trajectories; not new P2 CV protocol')
   for key,r in ranks.items():
    r=r['centered']
    row[key+'_erank']=r['erank_covariance'];row[key+'_absolute_centered_energy']=r['energy_per_sample'];spectra[m+'_'+color+'_'+key]=r
   for label in ['state_readout','observed_delta_readout','predicted_delta_readout','observed_action_readout']:
    for key,value in full[label].items():row[label+'_'+key]=value
   rows.append(row)
   for group,metrics in full['predicted_physical_by_group'].items():contacts.append(dict(model=m,color=color,group=group,**metrics))
 pairs=[]
 for a,b in [('C4','C5'),('C6','C7'),('D6','D7')]:
  for color in ['default','redBlock']:
   for key in ['episode','transition','physical_state','physical_delta']:assert np.array_equal(f[a][color+'_'+key],f[b][color+'_'+key])
   pairs.append(dict(pair=a+' -> '+b,color=color,paired_state_linear_CKA=cka(f[a][color+'_z'],f[b][color+'_z']),paired_delta_linear_CKA=cka(f[a][color+'_observed_delta'],f[b][color+'_observed_delta']),note='Descriptive paired-example CKA, NOT principal angles across unrelated encoder coordinates'))
 csvwrite(ROOT/'P3a_matched_pair_metrics.csv',rows);csvwrite(ROOT/'P3a_CKA.csv',pairs);csvwrite(ROOT/'P2_reused_contact_probes.csv',contacts);save(ROOT/'P3a_spectra.json',spectra)
 old=ROOT.parent/'training_geometry_20261202';p=old/'summary.json';a=json.loads(p.read_text());training=[]
 for key,r in a['records'].items():
  for color in ['default','redBlock']:
   c=r['colors'][color];row=dict(checkpoint=key,color=color,train_state_erank=r['train_state_rank']['erank_covariance'],train_state_energy=r['train_state_rank']['energy_per_sample'],train_delta_erank=r['train_transition_rank']['erank_covariance'],train_delta_energy=r['train_transition_rank']['energy_per_sample'],R16=c['R16_observed'],prediction_over_copy=c['groups']['all']['strategies']['predictor']['over_copy_error'],prediction_over_target_variance=c['groups']['all']['strategies']['predictor']['over_target_variance'],action_r2=c['linear_action']['r2'],predicted_block_displacement_rmse_px=c['physical_predicted']['block_displacement_rmse_px'],predicted_block_rotation_mae_deg=c['physical_predicted']['block_rotation_mae_deg'])
   for kind in ['state_rank','observed_transition_rank','predicted_transition_rank']:row[kind]=c[kind]['erank_covariance'];row[kind+'_energy']=c[kind]['energy_per_sample']
   training.append(row)
 csvwrite(ROOT/'P5_training_snapshot_metrics.csv',training);save(ROOT/'P5_subspace_drift.json',a['subspace_drift']);save(ROOT/'reused_manifest.json',dict(P3a_sources=provenance,P5=dict(source=str(p),sha256=sha256(p),checkpoints=list(a['records']),protocol_sha256=sha256(old/'protocol.json'),limitations='Existing train-trajectory holdout selects ridge; not new3-foldCV. Shared pretrained initial_reference is NOT branch epoch0. Sparse e3/e5 cannot locate transition or imply monotonic learning.'),script_sha256=sha256(Path(__file__))))
 print('Joined P3a',len(rows),'P5',len(training))
if __name__=='__main__':main()
