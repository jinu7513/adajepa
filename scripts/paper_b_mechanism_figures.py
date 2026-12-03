"""Standalone publication figures from lightweight mechanism CSVs."""
import argparse,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def read(r,name):return list(csv.DictReader((r/(name+'.csv')).open()))
def select(rows,**kw):return [x for x in rows if all(str(x[k])==str(v) for k,v in kw.items())]
def mean(rows,key):return np.mean([float(x[key]) for x in rows])
def save(fig,r,name):
    for ext in ['png','pdf']:fig.savefig(r/'figures'/(name+'.'+ext),dpi=170,bbox_inches='tight')
    plt.close(fig)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output-root',type=Path,required=True);a=p.parse_args();r=a.output_root;(r/'figures').mkdir(exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    modes=['direct','residual'];colors=['#2563eb','#dc2626'];pc=read(r,'per_pc');summary=read(r,'results');bands=read(r,'head_tail')
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,enc in enumerate(['C6','C7']):
        for j,c in enumerate(['default','redBlock']):
            ax=axs[i,j]
            for mode,col in zip(modes,colors):
                for seed in range(3):
                    z=select(pc,encoder=enc,color=c,mode=mode,seed=seed);ax.plot([int(x['pc']) for x in z],[float(x['error_energy']) for x in z],color=col,alpha=.35,lw=.8,label=mode if seed==0 else None)
            z=select(pc,encoder=enc,color=c,mode='direct',seed=0);ax.plot([int(x['pc']) for x in z],[float(x['transition_energy']) for x in z],color='black',ls='--',lw=1,label='actual change energy')
            ax.set(xscale='log',yscale='log',xlabel='TRAIN/default state PC',ylabel='Mean squared projection (latent units)',title=f'{enc} · {c}');ax.legend(fontsize=8)
    fig.suptitle('Frozen predictors: each of 3 initialization seeds; H1, 1024 windows / 21 trajectories\nSeparate encoder scales; leading state variance is not task relevance')
    save(fig,r,'per_pc_error')
    fig,axs=plt.subplots(2,2,figsize=(12,8),layout='constrained')
    for i,enc in enumerate(['C6','C7']):
        for j,c in enumerate(['default','redBlock']):
            ax=axs[i,j]
            for mode,col in zip(modes,colors):
                z=select(bands,encoder=enc,color=c,mode=mode,band='head');ks=sorted({int(x['k']) for x in z});ax.plot(ks,[mean(select(z,k=k),'error_fraction') for k in ks],'o-',color=col,label=mode+' error in head')
            z=select(bands,encoder=enc,color=c,mode='direct',seed=0,band='head');ax.plot(ks,[mean(select(z,k=k),'transition_fraction') for k in ks],'s--',color='black',label='actual change in head')
            ax.plot(ks,[mean(select(z,k=k),'state_variance_fraction') for k in ks],':',color='gray',label='TRAIN state variance');ax.set(xscale='log',ylim=(0,1.02),xlabel='Fixed k (tail = complement)',ylabel='Energy fraction',title=f'{enc} · {c}');ax.legend(fontsize=8)
    fig.suptitle('Error, transition energy and state variance are different quantities\nMeans over 3 predictor initializations; no projected rollout')
    save(fig,r,'head_tail_energy')
    fig,axs=plt.subplots(2,3,figsize=(14,8),layout='constrained')
    for i,enc in enumerate(['C6','C7']):
        z=select(summary,encoder=enc,color='redBlock',stratum='all')
        for j,(metric,title) in enumerate([('latent_squared_norm','Latent squared norm'),('weighted_mse','Readout-weighted error (px²)'),('physical_rmse','Predicted block XY RMSE (px)')]):
            ax=axs[i,j]
            for seed in range(3):
                values=[float(select(z,mode=m,seed=seed)[0][metric]) for m in modes];ax.plot([0,1],values,'o-',label=f'init {seed}')
            ax.set(xticks=[0,1],xticklabels=['Direct','Residual'],title=f'{enc} · red: {title}');ax.legend(fontsize=8)
    fig.suptitle('H1 error-allocation hypothesis fails for this decoder: weighted error also falls\nFrozen encoders; CPU float32 re-evaluation, not deployment')
    save(fig,r,'latent_weighted_physical')
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    contrast=read(r,'paired_contrasts')
    for ax,enc in zip(axs,['C6','C7']):
        z=select(contrast,encoder=enc,color='redBlock');keys=['weighted_sq','cross','physical_sq'];x=np.arange(3)
        for seed in range(3):
            zz=[select(z,metric=k,seed=seed)[0] for k in keys];v=np.array([float(q['difference']) for q in zz]);lo=np.array([float(q['ci_low']) for q in zz]);hi=np.array([float(q['ci_high']) for q in zz]);ax.errorbar(x+(seed-1)*.17,v,yerr=[v-lo,hi-v],fmt='o',capsize=3,label=f'init {seed}')
        ax.axhline(0,color='gray',lw=1);ax.set(xticks=x,xticklabels=['Δ weighted MSE','Δ cross term','Δ physical MSE'],ylabel='Residual − Direct (px²)',title=enc+' · red');ax.legend(fontsize=8)
    fig.suptitle('Less decoder-error cancellation outweighs improved weighted accuracy\nExact MSE identity; 95% conditional paired-trajectory bootstrap intervals')
    save(fig,r,'cross_term_decomposition')
    response=read(r,'original_action_response');bridge=read(r,'bridge_summary')
    fig,axs=plt.subplots(1,3,figsize=(15,5),layout='constrained')
    models=['D7','S7','C7','S0']
    for i,(metric,title) in enumerate([('response_cosine','Action-relative cosine ↑'),('response_nse','Response error / actual energy ↓')]):
        ax=axs[i];x=np.arange(4)
        for j,label in enumerate(['all','contact','no_contact']):
            v=[mean(select(response,model=m,horizon=3,color='redBlock',stratum=label),metric) for m in models];ax.plot(x,v,'o-',label=label)
        ax.set(xticks=x,xticklabels=models,title=title);ax.legend(fontsize=8)
        if metric=='response_nse':ax.set_yscale('log')
    ax=axs[2];x=np.arange(4)
    for kind,col in [('predicted_regret','#dc2626'),('realized_regret','#2563eb')]:
        zz=[select(bridge,model=m,horizon=3,color='redBlock',pathway='native',metric=kind)[0] for m in models];v=np.array([float(q['mean']) for q in zz]);lo=np.array([float(q['ci_low']) for q in zz]);hi=np.array([float(q['ci_high']) for q in zz]);ax.errorbar(x,v,yerr=[v-lo,hi-v],fmt='o-',color=col,capsize=3,label=kind)
    ax.set(xticks=x,xticklabels=models,title='Native top5 physical-proxy regret ↓');ax.legend(fontsize=8)
    fig.suptitle('Original joint predictors ONLY: red H3, 15 starts\nResponses: 32 candidates, globally centered; decisions: 31 goal-excluded; contact strata descriptive')
    save(fig,r,'action_and_planning_bridge')
    oracle=read(r,'oracle_results');fig,axs=plt.subplots(1,2,figsize=(12,5),layout='constrained')
    protocols=['default_to_default','default_to_redBlock','redBlock_to_redBlock']
    for ax,enc in zip(axs,['C6','C7']):
        for mode,col in zip(modes,colors):
            for seed in range(3):ax.plot(range(3),[float(select(oracle,encoder=enc,mode=mode,seed=seed,protocol=pr)[0]['physical_rmse']) for pr in protocols],'o-',color=col,alpha=.6,label=mode if seed==0 else None)
        ax.set(xticks=range(3),xticklabels=['cal default→default','cal default→red','cal red→red\nORACLE'],ylabel='Predicted block XY RMSE (px)',title=enc);ax.legend()
    fig.suptitle('Decoder dependence: matched calibration identities and sizes\n3 outer trajectory folds; 14 fit / 7 test trajectories, fixed alpha1; oracle is NOT zero-shot')
    save(fig,r,'oracle_sensitivity')
    cross=read(r,'cross_color_response');fig,axs=plt.subplots(1,3,figsize=(14,4.5),layout='constrained')
    models=['D7','S7','C7']
    for ax,metric,title in zip(axs,['translation_energy','paired_response_cosine','paired_response_nse'],['Default/red centroid shift','Same-action cross-color cosine','Cross-color response error ratio']):
        for kind,col,label in [('y','#2563eb','realized'),('p','#dc2626','predicted')]:
            ax.plot(range(3),[mean(select(cross,model=m,horizon=3,kind=kind),metric) for m in models],'o-',color=col,label=label)
        ax.set(xticks=range(3),xticklabels=models,title=title);ax.legend(fontsize=8)
        if metric=='translation_energy':ax.set(ylabel='Squared norm in native visual coordinates',yscale='log')
    fig.suptitle('Original joint predictors: paired physical starts/actions across colors, H3\n15 starts ×32 candidates; centered response correspondence differs from centroid invariance')
    save(fig,r,'cross_color_geometry')
if __name__=='__main__':main()
