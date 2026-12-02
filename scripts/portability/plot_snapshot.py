"""Rebuild the public figure from committed, dated evidence only."""
import json,math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]
def main():
    source=ROOT/'evidence/snapshot_2026-12-01'
    main=json.loads((source/'main_deployments.json').read_text())['cells']
    ood=json.loads((source/'ood_deployments.json').read_text())['cells']
    values={(c['id'],c['color']):c['successes'] for c in main if c['planner']=='cem'}
    values.update({(c['id'],c['condition']):c['successes'] for c in ood})
    fig,ax=plt.subplots(figsize=(11,5.8),layout='constrained')
    fig.patch.set_facecolor('#fafbfc');ax.set_facecolor('#fafbfc')
    conditions=['default','redBlock','snp5','L'];x=np.arange(4);width=.18
    for i,(name,color) in enumerate([('D0','#9aa6b2'),('D7','#dd9955'),('C0','#84b8d4'),('C7','#215a8d')]):
        k=np.array([values[name,c] for c in conditions]);p=k/50;z=1.96
        center=(p+z*z/100)/(1+z*z/50);half=z*np.sqrt(p*(1-p)/50+z*z/10000)/(1+z*z/50)
        loc=x+(i-1.5)*width
        ax.bar(loc,p*100,width,color=color,label=name,zorder=3)
        ax.errorbar(loc,p*100,yerr=np.array([p-(center-half),(center+half)-p])*100,fmt='none',ecolor='#334155',elinewidth=.7,capsize=2,zorder=4)
        for a,b in zip(loc,p):ax.text(a,b*100+15,f'{b:.0%}',ha='center',fontsize=9,color='#243247')
    ax.set_xticks(x,['Default T','Held-out red T','Salt & pepper SNP5','Real L shape'])
    ax.set_ylim(0,118);ax.set_yticks([0,20,40,60,80,100]);ax.set_ylabel('Success rate (%)')
    ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.18,zorder=0)
    ax.legend(ncol=4,loc='upper right',frameon=False)
    fig.suptitle('Planning under appearance and shape shifts',fontsize=18,fontweight='bold',color='#182d43')
    ax.set_title('CEM + predictor-only adaptation | epoch5 | one training seed | 50 paired tasks per condition',fontsize=10,pad=14)
    fig.supxlabel('Whiskers: Wilson95% task intervals, not training-seed uncertainty. L also changes physics. Snapshot: Dec1,2026.',fontsize=9)
    out=ROOT/'evidence/figures';out.mkdir(exist_ok=True)
    fig.savefig(out/'deployment_comparison.png',dpi=180);plt.close(fig)
if __name__=='__main__':main()
