from analysis36 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
colors=['#656974','#0076AE','#C34B21']
def publish(y,s,o,offline):
 def lookup(g,m,t):return next((r for r in s+o if (r['group'],r['model'],r['term'])==(g,m,t)),None)
 def fmt(m,t):
  v=lookup('pooled',m,t)
  return '—' if not v else f"{v['estimate']:.1f} ± {v['seed_sd']:.1f}"
 lines=['# PushT · 50 matched tasks per cell','','Success in percent, mean ± sample SD across three training seeds. Dashes indicate incomplete coverage. Default and Red are historical references.','','|Model|Default|Red|ID 0|ID 4|ID 8|ID 12|Four-color mean|','|---|---|---|---|---|---|---|---|']
 for m in models:lines.append('|'+m+'|'+'|'.join(fmt(m,t) for t in labels+['four'])+'|')
 lines+=['','## Matched changes in percentage points','','|Group|Model|Orange|Cyan|Mean|Cyan − orange|ID 12 − 8|','|---|---|---|---|---|---|---|']
 for g in groups:
  for m in models+['S7-C7']:
   def interval(t):
    v=lookup(g,m,t)
    return '—' if v is None else f"{v['estimate']:+.1f} [{v['lo']:+.1f}, {v['hi']:+.1f}]"
   lines.append('|'+g+'|'+m+'|'+'|'.join(interval(t) for t in ['O','C','V','I','12-8'])+'|')
 lines+=['','## ID 12 and control','']
 for m in models:
  v=lookup('pooled',m,'C');a=lookup('pooled',m,'12-8')
  energy=np.mean([float(u['relative_energy']) for u in offline if u['model']==m and u['color']=='12'])
  msg='Deployment comparison pending.'
  if v and a:
   msg=f"ID 12 minus 4 and 8 gave {v['estimate']:+.1f} and {a['estimate']:+.1f} pp. "
   msg+=('Both observed contrasts were negative.' if max(v['estimate'],a['estimate'])<0 else 'The data do not show a decline against both comparators.')
   if any(x['lo']<=0<=x['hi'] for x in [a,v]):msg+=' At least one interval includes zero.'
  lines.append(f'{m} retained {100*energy:.1f}% of Default action energy at ID 12. {msg}\n')
 lines+=['Only the S7 and C7 replication interactions are primary. Compare simple changes before interpreting a negative interaction. Intervals condition on the trained checkpoints and the four selected colors.','','![Diagnostics](aligned.png)','','![Individual seeds](interaction.png)']
 put(home/'TABLE.md','\n'.join(lines)+'\n')
 fig,axes=plt.subplots(5,1,figsize=(8,10),sharex=True,layout='constrained')
 for ax,t,title in zip(axes,['success_pct','U_D','tracking','response','relative_energy'],['Success (%)','Relative variation U_D','Tracking NSE','Response NSE','Action energy / Default']):
  for l,m in enumerate(models):
   def ave(k):
    a=[v[t] for v in offline if v['color']==k and v['model']==m]
    return np.mean(list(map(float,a))) if all(x not in [None,''] for x in a) else np.nan
   ax.plot(np.arange(6)+.10*(l-1),[ave(k) for k in labels],marker='os^'[l],ls='',c=colors[l],label=m,ms=7)
  ax.set_ylabel(title);ax.grid(axis='y',alpha=.22);ax.set_ylim(bottom=0)
  if t in ['tracking','response','relative_energy']:ax.axhline(1,ls=':',c='gray')
 axes[0].set_ylim(0,105);axes[0].legend(ncol=3,loc='upper right')
 axes[-1].set_xticks(range(6),labels[:2]+['ID '+k for k in labels[2:]])
 fig.suptitle('PushT   /   Three-seed means · incomplete or undefined values omitted')
 fig.savefig(home/'aligned.png',dpi=145);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(9,4.3),sharey=True,layout='constrained')
 for ax,k in zip(axs,[0,4]):
  for n,m in enumerate(models):
   for i in range(3):
    ax.plot([.6,.9],[100*y[m,i,str(b)].mean() if (m,i,str(b)) in y else np.nan for b in [k,k+8]],marker='os^'[n],color=colors[n],ls=[':','-','--'][i],alpha=.82,label=m if not i else None)
  ax.set(title=f'{hue(k)}°   /   IDs {k} and {k+8}',xticks=[.6,.9],xlim=(.57,.93),ylim=(-2,102),xlabel='HSV Value')
  ax.grid(alpha=.22)
  if not any((m,i,str(b)) in y for m in models for i in range(3) for b in [k,k+8]):ax.text(.75,50,'Awaiting deployment',ha='center')
 axs[0].set_ylabel('Success (%)');axs[1].legend(loc='lower right')
 fig.suptitle('Training seed   0 dotted    1 solid    2 dashed')
 fig.savefig(home/'interaction.png',dpi=145);plt.close(fig)
