"""Rebuild December5 synthesis figures from audited public data; no model inference."""
from pathlib import Path
import json,csv,hashlib
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent;D=P.parent
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
sources=[]
def rows(path):
 sources.append(path);return list(csv.DictReader(path.open()))
def one(rs,**kw):
 r=[x for x in rs if all(x.get(k)==v for k,v in kw.items())];assert len(r)==1,(kw,len(r));return float(r[0]['mean'])
def save(fig,name):
 for ext in ['png','pdf']:fig.savefig(P/'figures'/f'{name}.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
r=json.loads((P/'deployment_verified.json').read_text())['cells'];sources.append(P/'deployment_verified.json')
fig,axs=plt.subplots(1,2,figsize=(12,4.5),sharey=True);colors=['#666666','#b66a31','#168b80','#5768b5']
for ax,c,title in zip(axs,['default','redBlock'],['Default','Held-out red']):
 for i,m in enumerate(['D0','D7','S7','C7']):
  values=[next(x['successes']*2 for x in r if x['model']==m and x['color']==c and x['evaluation_seed']==s) for s in range(100,105)]
  ax.scatter(i+np.linspace(-.12,.12,5),values,color=colors[i],s=40)
  mean=np.mean(values);ax.plot([i-.23,i+.23],[mean,mean],color=colors[i],lw=3);ax.text(i,mean+5,f'{mean:.1f}%',ha='center')
 ax.set_xticks(range(4),['D0','D7','S7','C7']);ax.set_title(title);ax.set_ylim(0,105);ax.grid(axis='y',alpha=.2)
axs[0].set_ylabel('Closed-loop success (%)');fig.suptitle('Five evaluation seeds, one joint-training seed\nDots: 50-task evaluation cells; bars: descriptive means, not confidence intervals');fig.tight_layout();save(fig,'01_five_seed_deployment')
a=rows(D/'action_relative_response_2026-12-04/summary.csv');b=rows(D/'snp5_L_action_analysis_2026-12-05/action_response_summary.csv')
# Metric names validated from the source schemas.
metric=next(x['metric'] for x in a if x['metric'] in ['nse','normalized_error','response_nse'])
metricb=next(x['metric'] for x in b if x['metric'] in ['nse','normalized_error','response_nse'])
fig,axs=plt.subplots(1,2,figsize=(12,4.5))
for i,m in enumerate(['D7','S7','C7']):
 for ax,ma,mb in [(axs[0],'cosine','cosine'),(axs[1],metric,metricb)]:
  vals=[one(a,model=m,color=c,method='reference0',metric=ma) for c in ['default','redBlock']]+[one(b,model=m,condition=c,method='reference0',metric=mb) for c in ['snp5','L']]
  ax.plot(range(4),vals,'o-',label=m,color=colors[i+1])
for ax in axs:ax.set_xticks(range(4),['Default','Red','SNP5','Real L']);ax.grid(alpha=.2);ax.legend()
axs[0].set_ylabel('Response cosine (higher better)');axs[1].set_ylabel('Response NSE (lower better)');axs[1].axhline(1,color='gray',ls='--');fig.suptitle('Action-relative visual prediction at fixed history — H1\n15 starts per condition; L has its own physical histories/goals');fig.tight_layout();save(fig,'02_action_response')
a=rows(D/'anchor_response_factorial_2026-12-04/factorial_summary.csv');b=rows(D/'snp5_L_action_analysis_2026-12-05/factorial_summary.csv')
fig,ax=plt.subplots(figsize=(11,5));names=['A: predicted','B: oracle anchor','C: oracle response']
for j,cell in enumerate(['A','B','C']):
 vals=[one(a,model='S7',color=c,horizon='1',readout='default256',pool='all32',objective='block_xy',metric='top5',cell=cell) for c in ['default','redBlock']]
 vals += [one(b,model='S7',condition=c,readout='default256',objective='block_xy',metric='top5',cell=cell) for c in ['snp5','L']]
 ax.bar(np.arange(4)+(j-1)*.25,vals,.24,label=names[j])
 for i,v in enumerate(vals):ax.text(i+(j-1)*.25,v+.04,f'{v:.2f}',ha='center',fontsize=9)
ax.set_xticks(range(4),['Default','Red','SNP5','Real L']);ax.set_ylabel('Block-position top5 regret (lower better)');ax.legend(loc='upper left');ax.set_ylim(0,3.4);ax.grid(axis='y',alpha=.2)
ax.set_title('S7: oracle repair patterns vary by condition\nDefault-only readout, H1; descriptive means, D=0; not deployment')
fig.tight_layout();save(fig,'03_s7_oracle_repairs')
(P/'figure_sources.json').write_text(json.dumps([dict(path=str(p.relative_to(D)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources],indent=2)+'\n')
print('Three figures generated in PNG/PDF')
