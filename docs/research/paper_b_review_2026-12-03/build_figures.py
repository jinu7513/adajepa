"""Rebuild review figures from public tables only; never launches experiments."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.dpi':150})
COLORS=['#3264a8','#d77932','#329369']
def rows(path):
    return list(csv.DictReader(open(ROOT/path)))
def save(fig,name):
    fig.savefig(HERE/'figures'/f'{name}.png',bbox_inches='tight')
    fig.savefig(HERE/'figures'/f'{name}.svg',bbox_inches='tight')
    svg=HERE/'figures'/f'{name}.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)

def main():
    d=rows('research_status_2026-12-02/cem_on_overview.csv')
    a=np.array([[float(r[k]) if r[k] else np.nan for k in ['default','redBlock','snp1','snp5','L']] for r in d])
    fig,ax=plt.subplots(figsize=(8,8));cmap=plt.get_cmap('YlGnBu').copy();cmap.set_bad('#dddddd')
    im=ax.imshow(a,vmin=0,vmax=100,cmap=cmap,aspect='auto')
    for i in range(len(d)):
        for j in range(5):
            v=a[i,j];ax.text(j,i,'—' if np.isnan(v) else f'{v:.0f}',ha='center',va='center',color='white' if v>=65 else 'black')
    ax.set_xticks(range(5),['Default','Red','SNP1','SNP5','Real L']);ax.set_yticks(range(len(d)),[r['model'] for r in d]);ax.set_title('PushT: CEM adaptive ON success (%)\n50 tasks per cell; one joint training seed; gray = unavailable')
    fig.colorbar(im,ax=ax,label='Success (%)');save(fig,'01_deployment')

    d=rows('s7_top_axes_ood_2026-12-02/readout_curves.csv')
    fig,axes=plt.subplots(1,2,figsize=(11,4));conditions=['default','redBlock','snp1','snp5','L']
    actual=sorted({r['condition'] for r in d});conditions=[('red' if 'red' in actual else 'redBlock') if c=='redBlock' else c for c in conditions]
    for ax,target,metric,title in [(axes[0],'block_xy','euclidean_rmse','Block position RMSE (px)'),(axes[1],'action','mse_vs_train_constant','Action MSE / constant')]:
        for j,k in enumerate([16,384]):
            vals=[]
            for c in conditions:
                found=[r for r in d if r['condition']==c and r['mode']=='observed' and r['target']==target and int(r['k'])==k and r['band']==('head' if k==16 else 'full')]
                assert len(found)==1,(c,target,k,found)
                vals.append(float(found[0][metric]))
            ax.bar(np.arange(5)+(j-.5)*.36,vals,.36,label='Top16' if k==16 else 'Full384',color=COLORS[j])
        ax.set_xticks(range(5),['Default','Red','SNP1','SNP5','Real L']);ax.set_title(title);ax.legend()
    fig.suptitle('S7 readout transfer: 270 windows / 15 trajectories per condition');fig.tight_layout();save(fig,'02_s7_readouts')

    d=rows('paper_b_predictor_compatible/pooled_readout/metrics.csv');fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,color in zip(axes,['default','redBlock']):
        available={r['color'] for r in d};color='red' if color=='redBlock' and 'red' in available else color
        for j,regime in enumerate(['default','mixed','pooled']):
            vals=[]
            for m in ['D0','D7','S7','C7']:
                found=[r for r in d if r['model']==m and r['color']==color and r['target']=='block_xy' and r['band']=='full' and r['regime']==regime];assert len(found)==1
                vals.append(float(found[0]['euclidean_rmse']))
            ax.bar(np.arange(4)+(j-1)*.25,vals,.25,label=regime,color=COLORS[j])
        ax.set_xticks(range(4),['D0','D7','S7','C7']);ax.set_title(f'{color}: block-position RMSE (px)');ax.legend()
    fig.suptitle('Readout fitting support: default 256 / mixed 256 / pooled 768 rows');fig.tight_layout();save(fig,'03_pooled_readout')

    d=[r for r in rows('paper_b_frozen_predictor_mechanism_2026-12-02/results.csv') if r['color']=='redBlock' and r['stratum']=='all']
    fig,axes=plt.subplots(1,3,figsize=(12,4))
    for ax,key,title in zip(axes,['prediction_over_copy','weighted_mse','physical_rmse'],['Latent MSE / copy','Readout-weighted error (px²)','Decoded physical RMSE (px)']):
        for j,enc in enumerate(['C6','C7']):
            for seed in range(3):
                v=[float(next(r for r in d if r['encoder']==enc and r['mode']==mode and int(r['seed'])==seed)[key]) for mode in ['direct','residual']]
                ax.plot([j*3,j*3+1],v,'o-',color=COLORS[j],alpha=.65)
        ax.set_xticks([0,1,3,4],['C6 D','C6 R','C7 D','C7 R']);ax.set_title(title)
    fig.suptitle('Frozen predictor red results: lines pair predictor initialization seeds');fig.tight_layout();save(fig,'04_frozen_contradiction')

    d=json.loads((ROOT/'paper_b_predictor_compatible/medium_red_validation/results.json').read_text())['records']
    fig,ax=plt.subplots(figsize=(8,4))
    for j,c in enumerate(['default','red']):
        vals=[r['colors'][c]['prediction_over_copy'] for r in d]
        cis=np.array([r['colors'][c]['prediction_over_copy_bootstrap_95pct'] for r in d])
        ax.bar(np.arange(3)+(j-.5)*.35,vals,.35,label=c,color=COLORS[j],yerr=[np.array(vals)-cis[:,0],cis[:,1]-vals],capsize=3)
    ax.set_yscale('log');ax.axhline(1,color='black',ls='--',lw=1,label='Copy-current baseline');ax.set_xticks(range(3),[r['model'] for r in d]);ax.set_ylabel('Prediction MSE / copy MSE (log scale)');ax.set_title('Medium epoch20: 256 paired validation episodes\nConditional 95% episode-bootstrap intervals');ax.legend();save(fig,'05_medium_red')

    d=list(csv.DictReader(open(HERE/'medium_epoch_metrics.csv')));fig,axes=plt.subplots(1,2,figsize=(11,4))
    for i,m in enumerate(['D0','D7','S7']):
        for c,style in [('default','-'),('blue','--'),('green',':')]:
            rr=sorted([r for r in d if r['model']==m and r['color']==c],key=lambda r:int(r['epoch']))
            for ax,key in zip(axes,['prediction_over_copy','state_effective_rank']):
                ax.plot([int(r['epoch']) for r in rr],[float(r[key]) for r in rr],style,marker='.',color=COLORS[i],label=f'{m} {c}')
    axes[0].set_yscale('log');axes[0].axhline(1,color='gray',ls='--');axes[0].set_title('Prediction MSE / copy');axes[1].set_title('State covariance effective rank')
    for ax in axes:ax.set_xlabel('Captured completed epoch')
    axes[1].legend(fontsize=7,ncol=3);fig.suptitle('Medium fixed TRAIN cohort (256 windows); available captures only');fig.tight_layout();save(fig,'06_medium_training')

if __name__=='__main__':main()
