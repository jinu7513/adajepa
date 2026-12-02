"""Postprocess fixed banks without re-encoding. Cluster uncertainty, effect spectra."""
import argparse,json
from pathlib import Path
import numpy as np
from scripts.adaptation_gain import save
from scripts.factorial16 import OUT
from scripts.transition_geometry.analyse import csvwrite

def effect_spectrum(x, clusters):
    x=np.asarray(x,dtype=np.float64)
    _,s,vh=np.linalg.svd(x,full_matrices=False)
    power=s*s/clusters
    total=float(power.sum())
    supported=int((s>s[0]*1e-6).sum()) if len(s) and s[0]>1e-10 else 0
    prob=power/total if total>1e-20 else np.zeros_like(power)
    rank=float(np.exp(-(prob[prob>0]*np.log(prob[prob>0])).sum())) if total>1e-20 else 0.
    return power,vh[:supported].T,rank

def main(dest,feature_root=OUT/'transition_subspaces'):
    files=sorted((dest/'raw').glob('*.npz'));models=sorted(set(p.name.split('_start_')[0] for p in files));records=[];spectra={};pairrows=[];projections=[];angles=[];ranks=[]
    for name in models:
        bases=dict(np.load(feature_root/name/'pca.npz'));colorbasis={}
        for color in ['default','redBlock']:
            stacks=[]
            for p in sorted((dest/'raw').glob(name+'_start_*_'+color+'.npz')):
                start=p.name.split(name+'_')[1].split('_'+color)[0];a=dict(np.load(p));bank=dict(np.load(dest/'bank'/(start+'.npz')))
                y=a['observed'].astype(float);h=a['predicted'].astype(float);u=y-y.mean(0);v=h-h.mean(0);stacks.append(u/np.sqrt(len(u)))
                oe=np.square(u).sum();pe=np.square(v).sum();norm=np.linalg.norm(u,axis=1)*np.linalg.norm(v,axis=1);valid=norm>1e-10
                i,j=np.triu_indices(len(u),1);pu=bank['end'][:,:2]-bank['start'][:,:2];du=pu[i]-pu[j];similar=np.linalg.norm(du,axis=1)<5
                block=a['physical_delta'][:,:2];pred=a['decoded_predicted'][:,:2];actual=block[i]-block[j];estimated=pred[i]-pred[j]
                mask=similar & (np.linalg.norm(actual,axis=1)>=2)
                pairrows.append(dict(id=name,start=start,color=color,total_pairs=len(i),similar_pusher_distinct_block_pairs=int(mask.sum()),block_pair_rmse=None if not mask.any() else float(np.sqrt(np.square(estimated[mask]-actual[mask]).sum(1).mean()))))
                records.append(dict(id=name,start=start,color=color,observed_energy=float(oe),predicted_energy=float(pe),amplitude_ratio=None if oe<1e-10 else float(np.sqrt(pe/oe)),cosine=None if not valid.any() else float(((u*v).sum(1)[valid]/norm[valid]).mean()),valid_cosines=int(valid.sum())))
            x=np.concatenate(stacks);power,supported_basis,rank=effect_spectrum(x,len(stacks));spectra[name+'_'+color]=power;colorbasis[color]=supported_basis
            ranks.append(dict(id=name,color=color,erank=rank,energy=float(power.sum())))
            for k in [1,4,8,16,32,64,128]:
                if k>min(x.shape):continue
                for basis in ['state_pca_basis','observed_transition_pca_basis']:
                    energy=None if np.square(x).sum()<1e-20 else float(np.square(x@bases[basis][:,:k]).sum()/np.square(x).sum())
                    projections.append(dict(id=name,color=color,basis=basis,k=k,energy_fraction=energy))
        # Separate color fitting here is explicitly descriptive, never used by readouts/planning.
        for k in [1,4,8,16,32,64]:
            if k>min(colorbasis['default'].shape[1],colorbasis['redBlock'].shape[1]):continue
            sv=np.linalg.svd(colorbasis['default'][:,:k].T@colorbasis['redBlock'][:,:k],compute_uv=False)
            angles.append(dict(id=name,k=k,mean_angle_deg=float(np.arccos(np.clip(sv,0,1)).mean()*180/np.pi)))
    csvwrite(dest/'effect_projection.csv',projections);csvwrite(dest/'effect_angles.csv',angles);csvwrite(dest/'effect_rank.csv',ranks)
    csvwrite(dest/'effect_diagnostics.csv',records);csvwrite(dest/'pusher_matched_pairs.csv',pairrows);np.savez_compressed(dest/'effect_covariance_spectra.npz',**spectra)
    metrics=json.loads((dest/'metrics.json').read_text());rows=metrics['records'];clusters=sorted(set(r['start'] for r in rows));ix=np.random.default_rng(20261201).integers(0,len(clusters),(20000,len(clusters)));contrasts=[]
    for color in ['default','redBlock']:
        for other in ['C5','C6','D7']:
            a=sorted([r for r in rows if r['id']=='C7' and r['color']==color],key=lambda r:r['start']);b=sorted([r for r in rows if r['id']==other and r['color']==color],key=lambda r:r['start'])
            if len(a)!=len(clusters) or len(b)!=len(a):continue
            delta=np.array([x['predicted_block_rmse']-y['predicted_block_rmse'] for x,y in zip(a,b)]);bs=delta[ix].mean(1)
            contrasts.append(dict(a='C7',b=other,color=color,metric='mean per-start block RMSE difference,px',estimate=float(delta.mean()),low=float(np.quantile(bs,.025)),high=float(np.quantile(bs,.975)),clusters=len(a)))
    save(dest/'paired_cluster_contrasts.json',dict(seed=20261201,resamples=20000,contrasts=contrasts))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,4))
    for ci,color in enumerate(['default','redBlock']):
        for name in models:
            p=spectra[name+'_'+color];axes[ci].semilogy(np.arange(1,len(p)+1),p/max(p.sum(),1e-20),label=name)
        axes[ci].set_title(color+' action-effect covariance');axes[ci].legend()
    fig.tight_layout();fig.savefig(dest/'effect_spectra.png');plt.close(fig)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dest',type=Path,required=True);a=p.parse_args();main(a.dest)
