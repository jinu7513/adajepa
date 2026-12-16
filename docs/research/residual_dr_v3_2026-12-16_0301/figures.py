from v3 import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.2,'font.size':9})
colors={'C':'#008274','S':'#2359a7','D':'#ad4d25'}
def fig(title,n=2):
 f,a=plt.subplots(1,n,figsize=(4.25*n,3.4),layout='constrained');f.suptitle(title,fontweight='bold')
 return a
def done(name):
 t=U/(name+'.tmp');plt.savefig(t,format='png',dpi=155);t.replace(U/(name+'.png'));plt.close()
a=fig('CPU pilot   /   before update, fixed TRAIN windows')
for m in ['C4','C5','C6','C7','S4','S5','S6','S7']:
 r=[x for x in rows(Y/'gradient.csv') if x['model']==m]
 for ax,k,label in zip(a,['app','physical'],['Appearance variance','State variance']):
  ax.scatter([int(x['step'])+.25*(int(m[1])-5.5) for x in r],[float(x[k]) for x in r],color=colors[m[0]],marker=['s','o','^','D'][int(m[1])-4],label=m)
  ax.set(xticks=[0,10],xlabel='Updates completed (points offset for clarity)',ylabel=label)
a[0].legend(ncol=2,fontsize=7);done('early')
a=fig('Visual skip contrast   /   FP32, joint seed 0',3)
for ax,k in zip(a,['alignment','rho']):
 for i,m in enumerate(['source','C7pilot','S7pilot','C7','S7']):
  s=[float(r[k]) for r in rows('gradient_contrasts.csv') if r['model']==m and r['mode']=='eval' and r['layer']=='all']
  ax.scatter([i]*len(s),s,color=colors.get(m[0],'#433982'))
 ax.set(xticks=range(5),xticklabels=['Init','C+11','S+11','C e5','S e5'],ylabel=k)
for i,r in enumerate([r for r in rows('adam.csv') if r['condition']=='D' and r['kind']=='native_pairs' and r['optimizer']=='Adam']):
 for k,c in [('app','#3563a0'),('state','#dc8233')]:a[2].scatter(i,100*float(r['probe_'+k+'_relative']),label=k if i==0 else None,color=c)
a[2].set(xticks=[0,1,2],xlabel='Batch at initialization',ylabel='Adam contrast on probe (%)');a[2].legend()
done('gradients')
a=fig('Red   /   joint training seed 0',3)
for ax,k,title in zip(a,['R2','NSE','success'],['Visual delta to action R²','Action-response NSE','Adaptive success (%)']):
 for g,c in colors.items():
  r=sorted([r for r in rows('factorial.csv') if r['color']=='redBlock' and r['model'][0]==g and r['model'][1] in '4567'],key=lambda r:r['model'])
  ax.scatter([int(x['model'][1]) for x in r],[float(x[k]) for x in r],label=g,color=c)
 ax.set(xticks=[4,5,6,7],xlabel='Objective bits',ylabel=title)
a[0].legend();done('inverse')
a=fig('Adaptive CEM   /   evaluation seed 100, epoch 5')
for ax,c in zip(a,['default','redBlock']):
 for i,m in enumerate(['D0','D7','C0','C7']):
  for j in range(3):
   r=[x for x in rows('deployment_summary.csv') if x['model']==m and x['color']==c and int(x['training_seed'])==j]
   if r:ax.scatter(i+.12*(j-1),float(r[0]['percent']),color=['#71388e','#1566a3','#139681'][j],label=f'seed {j}' if i==0 else None)
   else:ax.text(i,14+8*j,'pending '+str(j),ha='center',fontsize=8)
 ax.set(xticks=range(4),xticklabels=['D0','D7','C0','C7'],ylim=(-3,105),ylabel='Success (%)',title=c)
a[1].legend(fontsize=8);done('deployment')
a=fig('Random pairing sweep   /   measured checkpoints only, seed 0',3)
for ax,k in zip(a,['H1_A','H1_NSE','Red']):
 for r in rows(N/'sweep.csv'):
  if r[k] not in ['','NA']:ax.scatter(float(r['p']),float(r[k]),color=colors.get(r['model'][0],'gray'))
 ax.set(xticks=[0,.25,.5,2/3,.75,1],xticklabels=['0','.25','.5','⅔','.75','1'],ylabel={'H1_A':'Offset energy','H1_NSE':'Tracking NSE','Red':'Red success (%)'}[k],xlabel='Mismatch probability')
done('sweep')
